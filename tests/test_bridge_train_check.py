import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from bridge_train_check import MISSING, arithmetic, differences, flatten, report  # noqa: E402


def config(**trainer):
    return {
        "job": {"name": "run"},
        "checkpoint": {"load_path": "s3://bucket/start/model"},
        "dataloader_train": {"batch_size": "8"},  # config.yaml stores numbers as strings
        "model_parallel": {"context_parallel_size": "1"},
        "optimizer": {"lr": "0.00032"},
        "trainer": {"max_iter": "16000", "grad_accum_iter": "1", "callbacks": [], **trainer},
    }


def test_flatten_keeps_empty_containers():
    assert flatten({"a": {"b": [1, {"c": 2}], "d": {}}}) == {"a.b.0": 1, "a.b.1.c": 2, "a.d": {}}


def test_differences_list_changed_and_missing_settings():
    ours, released = config(), config(max_iter="150000", seed="0")
    assert differences(released, ours) == [("trainer.max_iter", "150000", "16000"), ("trainer.seed", "0", MISSING)]
    assert differences(ours, ours) == []


def test_batch_arithmetic():
    assert arithmetic(config(), 4).startswith("4 GPUs x 8 clips = 32 clips per optimizer step, 16000 steps")
    assert arithmetic(config(grad_accum_iter="2"), 4).startswith("4 GPUs x 8 clips x 2 accumulated batches = 64 clips")


def test_report_without_the_released_config():
    lines = report(config(), None, 4)
    assert lines[0] == "# Training run `run`" and "no comparison" in lines[-1]
