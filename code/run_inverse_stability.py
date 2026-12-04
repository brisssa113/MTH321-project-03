"""Reproduce the complete inverse-stability audit without online inputs."""
import os
from pathlib import Path
import sys
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from output import setup
from provenance import run as check_inputs
from inverse_stability import run

if __name__=='__main__':
    setup()
    check_inputs()
    run()
