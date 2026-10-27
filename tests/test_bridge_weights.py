import math
import os
import sys

import pytest
import torch
import torch.distributed.checkpoint as dcp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import bridge_weights as bw  # noqa: E402

SHAPES = {
    "blocks.0.cross_attn.q_proj.weight": (64, 64),  # no gradient in the Bridge recipe: decay only
    "blocks.1.cross_attn.q_proj.weight": (64, 64),
    "blocks.0.self_attn.q_proj.weight": (64, 64),  # trained
    "x_embedder.proj.weight": (64, 32),  # trained
    "t_embedding_norm.weight": (64,),  # too small for a clock
}


def test_recipe_decay_follows_the_schedule():
    # 16,000 steps at lr 32e-5 x weight decay 0.1 x a multiplier just under 0.99
    assert bw.recipe_decay(16000) == pytest.approx(0.4993, abs=2e-3)
    assert bw.recipe_decay(8000) == pytest.approx(0.2504, abs=2e-3)
    assert bw.recipe_decay(0) == 0.0


def checkpoints(tmp_path, scale_released=0.95, released_from_start=True):
    """A start checkpoint (distributed, in model/, with EMA weights) and three fine-tuned models (.pt, EMA weights)."""
    g = torch.Generator().manual_seed(0)
    reg = {n: torch.randn(s, generator=g) for n, s in SHAPES.items()}
    ema = {n: v + 1e-3 * torch.randn(v.shape, generator=g) for n, v in reg.items()}
    dcp.save(
        {**{f"net.{n}": v for n, v in reg.items()}, **{f"net_ema.{n}": v for n, v in ema.items()}},
        checkpoint_id=str(tmp_path / "start" / "model"),
        no_dist=True,
    )
    other = {n: torch.randn(s, generator=g) for n, s in SHAPES.items()}  # a different start checkpoint
    paths = {}
    for name, scale in (("ours_16k", math.exp(-0.5)), ("ours_8k", math.exp(-0.25)), ("released", scale_released)):
        base = ema if name != "released" or released_from_start else other
        sd = {}
        for n, v in base.items():
            x = scale * v
            if "cross_attn" not in n:  # trained tensors move away from the scaled start
                x = x + 0.3 * v.std() * torch.randn(v.shape, generator=g)
            sd[f"net.{n}"] = x.bfloat16()
        sd["net.action_embedder_B_D.fc1.weight"] = torch.randn(64, 28, generator=g).bfloat16()  # new in fine-tuning
        torch.save(sd, tmp_path / f"{name}.pt")
        paths[name] = str(tmp_path / f"{name}.pt")
    return paths


def stats(tmp_path, **kw):
    paths = checkpoints(tmp_path, **kw)
    reg, ema = bw.network(bw.load(str(tmp_path / "start")))  # the folder that holds model/
    assert set(reg) == set(SHAPES) and set(ema) == set(SHAPES)
    models = {k: bw.network(bw.load(p))[0] for k, p in paths.items()}
    rows, total = bw.tensor_stats(ema, models)
    return rows, total, list(models)


def test_clock_tensors_measure_the_decay(tmp_path):
    rows, total, keys = stats(tmp_path)
    assert {r["name"] for r in rows} == set(SHAPES)  # the action embedder is left out
    clock = bw.clocks(rows, ["ours_16k", "ours_8k"])
    assert {r["name"] for r in clock} == {n for n in SHAPES if "cross_attn" in n}
    for r in clock:
        assert -math.log(bw.fit(r, "ours_16k")["a"]) == pytest.approx(0.5, abs=0.01)
        assert -math.log(bw.fit(r, "ours_8k")["a"]) == pytest.approx(0.25, abs=0.01)
        assert -math.log(bw.fit(r, "released")["a"]) == pytest.approx(-math.log(0.95), abs=0.01)
        assert bw.fit(r, "released")["resid"] < 0.005  # a scaled copy of the start: it started there
    trained = [r for r in rows if r["name"] == "blocks.0.self_attn.q_proj.weight"][0]
    assert bw.fit(trained, "ours_16k")["resid"] > 0.1


def test_a_different_start_shows_in_the_clock_tensors(tmp_path):
    rows, _, _ = stats(tmp_path, released_from_start=False)
    for r in bw.clocks(rows, ["ours_16k", "ours_8k"]):
        assert bw.fit(r, "released")["resid"] > 0.9  # unrelated to the start checkpoint


def test_report_end_to_end(tmp_path, monkeypatch, capsys):
    paths = checkpoints(tmp_path)
    out = tmp_path / "weights.md"
    args = ["--start", str(tmp_path / "start"), "--out", str(out)] + [f"{k}={p}" for k, p in paths.items()]
    monkeypatch.setattr(sys, "argv", ["bridge_weights.py", *args])
    bw.main()
    text = out.read_text()
    assert "| ours_16k | 0.50" in text and "| ours_8k | 0.25" in text and "| released | 0.05" in text
    assert "Clock tensors (at least 1024 values" in text and ": 2, 8,192 values" in text
    assert "blocks.*.cross_attn.q_proj.weight (2)" in text
