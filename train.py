# ==============================================================================
# File: train.py
# Description: Root-level entry point delegating to scripts/train.py.
# ==============================================================================

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train import main

if __name__ == "__main__":
    main()
