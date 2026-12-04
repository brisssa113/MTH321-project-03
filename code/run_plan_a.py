"""Run the baseline scoring, inverse-grid and crossed-depth experiments."""
import os
from pathlib import Path
import sys

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

from output import setup
from provenance import run as check_inputs
from plan_a import run

if __name__ == '__main__':
    setup()
    check_inputs()
    run()
