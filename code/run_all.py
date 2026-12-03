"""Rebuild the full evidence set from the single archived observation file."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from output import setup
from benchmarks import run
from experiments import scenarios, physical

if __name__ == "__main__":
    setup()
    run()
    source, threshold = scenarios()
    physical(source,threshold)
    print("Complete. See results/data, results/generated and results/figures.")
