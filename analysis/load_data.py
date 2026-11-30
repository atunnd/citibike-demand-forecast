"""Step 1: load train, val and test and check them (nothing is saved).

    python analysis/load_data.py
In a notebook started in the project folder:
    from main.data import load_all;  train, val, test = load_all()
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets the script find main/

from main.data import load_all

if __name__ == "__main__":
    train, val, test = load_all()
