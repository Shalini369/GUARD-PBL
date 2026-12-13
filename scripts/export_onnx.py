# ==============================================================================
# File: scripts/export_onnx.py
# Description: Exports the trained GUARD PyTorch model to ONNX (opset 17+) with
#              dynamic batch axes and verifies numerical parity against PyTorch
#              for both FP32 and FP16 ONNX Runtime inference.
#
# Usage:
#   python scripts/export_onnx.py
#   python scripts/export_onnx.py --checkpoint checkpoints/guard_best.pth --output checkpoints/guard_model.onnx
# ==============================================================================

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

# Ensure project root is importable when invoked as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import default_config
from src.models.guard_model import GUARDModel, load_guard_checkpoint
from src.utils.logger import app_logger


class GUARDOnnxWrapper(nn.Module):
    """
    ONNX-exportable end-to-end wrapper around GUARDModel.
    Exposes fused predictions, gating weights, individual stream logits,
    2D FFT/DCT magnitude spectrum, and spatial activation heatmap in a single pass.
    """

    def __init__(self, model: GUARDModel):
        super().__init__()
        self.model = model
        self.model.eval()

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        # 1. Spatial Stream (compute 2D feature maps once, then pool + project)
        x_norm = self.model.spatial_stream.normalize(x)
        spatial_fmaps = self.model.spatial_stream.backbone.forward_features(x_norm)
        spatial_heatmap = torch.mean(spatial_fmaps, dim=1, keepdim=True)
        raw_spatial = self.model.spatial_stream.backbone.forward_head(
            spatial_fmaps, pre_logits=True
        )
        f_spatial = self.model.spatial_stream.proj(raw_spatial)

        # 2. Frequency Stream (2D FFT + 2D DCT spectrum -> Residual CNN)
        spectrum = self.model.frequency_stream.fft_module(x)
        f_frequency = self.model.frequency_stream.cnn(spectrum)

        # 3. Dynamic Gated Fusion & Classification Head
        f_fused, gate_weights = self.model.fusion(f_spatial, f_frequency)
        alpha_weight = torch.mean(gate_weights, dim=1, keepdim=True)
        alpha_centered = gate_weights - alpha_weight
        alpha_gate_std = torch.sqrt(
            torch.mean(alpha_centered * alpha_centered, dim=1, keepdim=True) + 1e-12
        )
        spatial_dominant_ratio = torch.mean(
            torch.where(
                gate_weights > 0.5,
                torch.ones_like(gate_weights),
                torch.zeros_like(gate_weights),
            ),
            dim=1,
            keepdim=True,
        )

        logits = self.model.head(f_fused)
        probabilities = torch.sigmoid(logits)

        # 4. Individual Stream Breakdown Logits
        spatial_proj = self.model.fusion.forward_spatial_stream(f_spatial)
        spatial_logit = self.model.head(spatial_proj)

        frequency_proj = self.model.fusion.forward_frequency_stream(f_frequency)
        frequency_logit = self.model.head(frequency_proj)

        return (
            logits,
            probabilities,
            alpha_weight,
            alpha_gate_std,
            spatial_dominant_ratio,
            spatial_logit,
            frequency_logit,
            spectrum,
            spatial_heatmap,
        )


OUTPUT_NAMES: List[str] = [
    "logits",
    "probabilities",
    "alpha_weight",
    "alpha_gate_std",
    "spatial_dominant_ratio",
    "spatial_logit",
    "frequency_logit",
    "spectrum",
    "spatial_heatmap",
]


def _collect_fft_node_block_list(onnx_model: onnx.ModelProto) -> List[str]:
    """
    Identify nodes inside the FourierTransform2D spectral module so FP16
    conversion keeps high-dynamic-range DCT/FFT arithmetic in FP32
    (preventing float16 > 65504 overflow on 380x380 unnormalized DCT DC terms).
    """
    blocked: List[str] = []
    for node in onnx_model.graph.node:
        node_name = node.name or ""
        if "fft_module" in node_name or "FourierTransform" in node_name:
            blocked.append(node_name)
    return blocked


def convert_onnx_to_fp16(fp32_path: Path, fp16_path: Path) -> Path:
    """
    Convert an FP32 ONNX model to mixed-precision FP16 while keeping spectral
    transform nodes in FP32 to avoid float16 (> 65504) overflow on DCT DC terms.
    """
    from onnxconverter_common import float16

    model_fp32 = onnx.load(str(fp32_path))
    node_block_list = _collect_fft_node_block_list(model_fp32)
    model_fp16 = float16.convert_float_to_float16(
        model_fp32,
        keep_io_types=False,
        node_block_list=node_block_list,
        disable_shape_infer=True,
    )
    onnx.save(model_fp16, str(fp16_path))
    return fp16_path


def verify_onnx_parity(
    pt_wrapper: GUARDOnnxWrapper,
    onnx_path: Path,
    sample_inputs: List[np.ndarray],
    tolerance: float = 1e-4,
    label: str = "FP32",
    strict_all_outputs: bool = True,
) -> Dict[str, float]:
    """
    Run PyTorch (torch.no_grad) and ONNX Runtime on identical inputs and verify
    numerical parity across outputs.
    """
    providers = ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    expects_fp16 = "float16" in (input_meta.type or "")

    max_diffs: Dict[str, float] = {name: 0.0 for name in OUTPUT_NAMES}

    pt_wrapper.eval()
    with torch.no_grad():
        for np_input in sample_inputs:
            pt_tensor = torch.from_numpy(np_input)
            pt_outputs = pt_wrapper(pt_tensor)
            ort_input = np_input.astype(np.float16) if expects_fp16 else np_input
            ort_outputs = session.run(OUTPUT_NAMES, {input_name: ort_input})

            for idx, name in enumerate(OUTPUT_NAMES):
                pt_arr = pt_outputs[idx].cpu().numpy()
                ort_arr = ort_outputs[idx].astype(np.float32)
                if not np.all(np.isfinite(ort_arr)):
                    raise AssertionError(f"[{label}] Non-finite values detected in output '{name}'.")
                diff = float(np.max(np.abs(pt_arr - ort_arr)))
                if diff > max_diffs[name]:
                    max_diffs[name] = diff

    overall_max = max(max_diffs.values())
    app_logger.info(f"[{label}] Parity max abs diff per output: {max_diffs}")

    if strict_all_outputs:
        if overall_max > tolerance:
            raise AssertionError(
                f"[{label}] Numerical parity check failed: max abs diff {overall_max:.6e} > {tolerance:.6e}. "
                f"Per-output diffs: {max_diffs}"
            )
        app_logger.info(
            f"[{label}] Numerical parity PASSED (overall max diff = {overall_max:.6e} <= {tolerance:.6e})."
        )
    else:
        # For FP16, validate probability & gating predictions within FP16 precision bounds
        prob_diff = max_diffs["probabilities"]
        alpha_diff = max_diffs["alpha_weight"]
        if prob_diff > tolerance or alpha_diff > tolerance:
            raise AssertionError(
                f"[{label}] FP16 prediction parity exceeded tolerance {tolerance:.6e}: "
                f"probabilities={prob_diff:.6e}, alpha_weight={alpha_diff:.6e}."
            )
        app_logger.info(
            f"[{label}] Prediction parity PASSED (probabilities={prob_diff:.6e}, "
            f"alpha_weight={alpha_diff:.6e} <= {tolerance:.6e})."
        )
    return max_diffs


def export_guard_to_onnx(
    checkpoint_path: Path,
    output_path: Path,
    opset_version: int = 17,
    tolerance: float = 1e-4,
    export_fp16: bool = True,
) -> Tuple[Path, Dict[str, Dict[str, float]]]:
    """
    Load trained GUARD weights, export end-to-end model to ONNX with dynamic batch size,
    validate the ONNX graph, and run FP32 + FP16 numerical parity checks.
    """
    if opset_version < 17:
        raise ValueError(f"opset_version must be >= 17, got {opset_version}")

    device = torch.device("cpu")
    model, is_trained, status_info = load_guard_checkpoint(
        checkpoint_path=checkpoint_path,
        device=device,
        config=default_config,
    )
    if not is_trained:
        app_logger.warning(
            f"Exporting with untrained/fallback weights ({status_info.get('message')})."
        )
    else:
        app_logger.info(f"Loaded checkpoint for ONNX export: {status_info['checkpoint_path']}")

    model.eval()
    wrapper = GUARDOnnxWrapper(model).to(device)
    wrapper.eval()

    img_h, img_w = default_config.spatial.image_size
    dummy_input = torch.rand(1, 3, img_h, img_w, dtype=torch.float32, device=device)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dynamic_axes = {
        "input": {0: "batch_size"},
        **{name: {0: "batch_size"} for name in OUTPUT_NAMES},
    }

    app_logger.info(
        f"Exporting GUARD model to {output_path} (opset={opset_version}, dynamic batch_size)..."
    )
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy_input,
            str(output_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["input"],
            output_names=OUTPUT_NAMES,
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )

    # Validate ONNX model structure
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    app_logger.info(f"ONNX graph check passed: {output_path}")

    # Test dynamic batch sizes (B=1 and B=2) for parity
    rng = np.random.default_rng(42)
    test_inputs = [
        rng.uniform(0.0, 1.0, size=(1, 3, img_h, img_w)).astype(np.float32),
        rng.uniform(0.0, 1.0, size=(2, 3, img_h, img_w)).astype(np.float32),
    ]

    parity_results: Dict[str, Dict[str, float]] = {}
    parity_results["fp32"] = verify_onnx_parity(
        wrapper, output_path, test_inputs, tolerance=tolerance, label="FP32"
    )

    if export_fp16:
        fp16_path = output_path.with_name(f"{output_path.stem}_fp16{output_path.suffix}")
        convert_onnx_to_fp16(output_path, fp16_path)
        parity_results["fp16"] = verify_onnx_parity(
            wrapper,
            fp16_path,
            test_inputs,
            tolerance=max(tolerance, 1e-3),
            label="FP16",
            strict_all_outputs=False,
        )

    return output_path, parity_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export GUARD PyTorch model to ONNX (opset 17+) and verify FP32/FP16 parity."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "guard_best.pth",
        help="Path to PyTorch checkpoint (.pth).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "guard_model.onnx",
        help="Destination path for exported ONNX model.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (>= 17).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-4,
        help="Maximum allowed absolute difference between PyTorch and ONNX Runtime.",
    )
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Skip FP16 conversion and verification.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_guard_to_onnx(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        opset_version=args.opset,
        tolerance=args.tolerance,
        export_fp16=not args.no_fp16,
    )


if __name__ == "__main__":
    main()
