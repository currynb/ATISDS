"""Compatibility entry point. Use defense/atisds.py for ATISDS."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from defense.atisds import *  # Re-export legacy helper and class imports.
from defense.atisds import main


if __name__ == '__main__':
    main()
