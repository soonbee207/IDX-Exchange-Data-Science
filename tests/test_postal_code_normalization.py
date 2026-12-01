import numpy as np
import pandas as pd

from src.unified.unified_preprocessing import normalize_postal_code


def test_normalize_postal_code_unifies_csv_and_raw_representations():
    values = pd.Series([93536.0, "93536.0", 93536, "93536", np.nan, "bad"])

    result = normalize_postal_code(values)

    assert result.iloc[:4].tolist() == ["93536"] * 4
    assert result.iloc[4:].isna().all()


def test_normalize_postal_code_preserves_leading_zeroes():
    result = normalize_postal_code(pd.Series(["01234", "01234-5678"]))

    assert result.tolist() == ["01234", "01234"]
