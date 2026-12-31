#!/usr/bin/env python3
"""Run the full experiment from the repository root or anywhere else."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peripheral_neuropathy.cli import main

if __name__ == "__main__":
    main()
