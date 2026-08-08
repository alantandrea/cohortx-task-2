"""Loading the competition data (Task_2.xlsx).

Sheets:
  - Train: 100 rows, columns [eligibility_criteria, structured]  (labeled)
  - Test : 50 rows,  columns [eligibility_criteria, structured]  (structured is empty
           -> the hidden 25 public + 25 private trials to predict)
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

# Self-contained: the package ships the 100-row Train sheet in ./data/Task_2.xlsx
# (cohortx/data.py -> parents[1] is the package root, which contains data/).
DEFAULT_XLSX = Path(__file__).resolve().parents[1] / "data" / "Task_2.xlsx"


def load_train(path: Path | str = DEFAULT_XLSX) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name="Train")


def load_test(path: Path | str = DEFAULT_XLSX) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name="Test")


def train_val_split(
    df: pd.DataFrame, n_val: int = 20, seed: int = 13
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic hold-out split of the labeled train sheet.

    There is no separately-labeled validation set in the data, so we carve our
    own out of the 100 labeled trials for local FM3S scoring.
    """
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val = shuffled.iloc[:n_val].reset_index(drop=True)
    train = shuffled.iloc[n_val:].reset_index(drop=True)
    return train, val
