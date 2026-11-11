import pathlib
import sys

import pytest

SCRIPTS = pathlib.Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
from model_divergence import COLUMNS, parse_models, table  # noqa: E402


def test_parse_models_needs_a_file_or_released(tmp_path):
    f = tmp_path / "model_ema_bf16.pt"
    f.write_bytes(b"x")
    assert parse_models(["released=released", f"base={f}"]) == [("released", "released"), ("base", str(f))]
    with pytest.raises(SystemExit):
        parse_models(["base"])
    with pytest.raises(SystemExit):
        parse_models([f"base={tmp_path / 'missing.pt'}"])


def test_table_lists_every_model_with_betas():
    rows = [
        dict(model="released", main=0.1, **{k: None for k in COLUMNS[2:]}),
        {
            "model": "alpha03",
            "main": 0.3,
            "out": 0.02,
            "block": 0.5,
            "beta out": 5.0,
            "beta block": 0.2,
            "out raw": 1e-3,
            "block raw": 2.0,
        },
    ]
    text = table(rows, 8, 32, 4)
    assert "| released | 0.1000 |  |  |  |  |  |  |" in text
    assert "| alpha03 | 0.3000 | 0.02000 | 0.50000 | 5 | 0.2 | 1.000e-03 | 2.000e+00 |" in text
    assert "block 8" in text and "32 training clips, 4 noise draws" in text
