import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from bridge_train_check import MISSING, arithmetic, differences, flatten, report, wrap_flat  # noqa: E402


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


def test_function_addresses_do_not_count_as_differences():
    a, b = {"f": "<function get_sampler at 0x149e98079120>"}, {"f": "<function get_sampler at 0x14735e22a0e0>"}
    assert differences(a, b) == []


def test_differences_list_changed_and_missing_settings():
    ours, released = config(), config(max_iter="150000", seed="0")
    assert differences(released, ours) == [("trainer.max_iter", "150000", "16000"), ("trainer.seed", "0", MISSING)]
    assert differences(ours, ours) == []


def test_batch_arithmetic():
    assert arithmetic(config(), 4).startswith("4 GPUs x 8 clips = 32 clips per optimizer step, 16000 steps")
    assert arithmetic(config(grad_accum_iter="2"), 4).startswith("4 GPUs x 8 clips x 2 accumulated batches = 64 clips")


def test_flat_checkpoint_folders_get_a_model_folder(tmp_path):
    flat, nested = tmp_path / "flat", tmp_path / "nested"
    flat.mkdir()
    (flat / ".metadata").write_text("")
    (nested / "model").mkdir(parents=True)
    assert wrap_flat(str(nested), str(tmp_path / "w1")) is None  # already as the loader expects
    assert wrap_flat(str(tmp_path), str(tmp_path / "w2")) is None  # not a checkpoint folder
    assert wrap_flat(str(flat), str(tmp_path / "w3")) == str(tmp_path / "w3")
    assert os.path.realpath(tmp_path / "w3" / "model") == os.path.realpath(flat)


def test_report_without_the_released_config():
    lines = report(config(), None, 4)
    assert lines[0] == "# Training run `run`" and "no comparison" in lines[-1]
