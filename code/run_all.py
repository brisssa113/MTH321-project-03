"""Rebuild the full evidence set from the single archived observation file."""
from pathlib import Path
import sys
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from output import setup
from benchmarks import run
from experiments import scenarios, physical
from provenance import run as check_inputs
from extension_verification import run as verify_extension
from goal_error import run as goal_error
from event_extension import run as event_extension
from report_export import run as export_report
from padding_check import run as padding_check
from plan_a import run as plan_a
from source_sensitivity import run as source_sensitivity
from inverse_stability import run as inverse_stability
from source_structure import run as source_structure
from visualization_checks import run as visualization_checks

if __name__ == "__main__":
    setup()
    check_inputs()
    run()
    source, threshold = scenarios()
    physical(source,threshold)
    verify_extension()
    goal_error()
    event_extension()
    padding_check()
    export_report()
    plan_a()
    source_sensitivity()
    inverse_stability()
    source_structure()
    visualization_checks()
    print("Complete. See results/data, results/generated and results/figures.")
