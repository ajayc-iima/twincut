"""Locations of data, trained models and outputs. Set TWOEXPERT_DATA to keep the (large) data elsewhere."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def data():
    return Path(os.environ.get("TWOEXPERT_DATA", ROOT / "data"))


MODELS = ROOT / "models"
RESULTS = ROOT / "results"
REFERENCE = ROOT / "reference"
FIGURES = ROOT / "paper" / "figures"
