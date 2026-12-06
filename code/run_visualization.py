"""Reproduce visualization additions without rerunning event inversions."""
from pathlib import Path
import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from output import setup
from extension_verification import matched_cost
from visualization_checks import run
if __name__=='__main__':
    setup()
    matched_cost()
    run()
