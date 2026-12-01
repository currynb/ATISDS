"""Public entry point for ATISDS; the research implementation is preserved."""
from pathlib import Path
import runpy
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == '__main__':
    runpy.run_module('defense.htell_tsid_robust_target', run_name='__main__')
