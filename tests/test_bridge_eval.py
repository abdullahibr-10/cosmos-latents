import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import bridge_eval  # noqa: E402


def annotations(root, split, frames):
    d = root / "bridge" / "annotation" / split
    d.mkdir(parents=True)
    for i, t in enumerate(frames):
        (d / f"{i}.json").write_text(json.dumps({"state": [[0.0] * 7] * t, "videos": [f"videos/{split}/{i}/rgb.mp4"]}))


def test_episodes_come_from_the_split(tmp_path):
    annotations(tmp_path, "test", [20, 5, 13])  # episode 1 is too short for one chunk
    annotations(tmp_path, "train", [30, 40, 12, 25])
    assert bridge_eval.draw_episodes(str(tmp_path), 0, 0) == [("0", 20), ("2", 13)]
    assert bridge_eval.draw_episodes(str(tmp_path), 0, 0, "train") == [("0", 30), ("1", 40), ("3", 25)]
    assert bridge_eval.annotation_path("/d", "7", "train") == "/d/bridge/annotation/train/7.json"
    assert bridge_eval.annotation_path("/d", "7") == "/d/bridge/annotation/test/7.json"  # the default is unchanged


def test_episode_list_is_drawn_once(tmp_path):
    annotations(tmp_path, "train", [30, 40, 12, 25, 50])
    path = str(tmp_path / "train_episodes_2.csv")
    first = bridge_eval.episode_list(path, str(tmp_path), 2, 0, "train")
    assert len(first) == 2 and set(first) <= {"0", "1", "3", "4"}
    (tmp_path / "bridge" / "annotation" / "train" / "4.json").unlink()  # the list on disk is kept as it is
    assert bridge_eval.episode_list(path, str(tmp_path), 2, 0, "train") == first


def test_a_damaged_rollout_is_rolled_out_again(tmp_path):
    path = str(tmp_path / "7.npz")
    bridge_eval.save(path, chunks=np.zeros(2), checkpoint="released", seed=0)
    assert bridge_eval.done(path, dict(checkpoint="released", seed=0))
    assert not bridge_eval.done(path, dict(checkpoint="released", seed=1))
    assert os.listdir(tmp_path) == ["7.npz"]  # no temporary file left
    with open(path, "r+b") as fh:  # cut, as a job stopped while writing would leave it
        fh.truncate(20)
    assert not bridge_eval.done(path, dict(checkpoint="released", seed=0))


def test_torch_seed_is_the_place_in_the_whole_list():
    episodes = ["12", "3", "40", "7"]
    assert [bridge_eval.torch_seed(episodes, e, 0) for e in episodes] == [1, 2, 3, 4]  # as before for a whole list
    assert bridge_eval.torch_seed(episodes, "40", 2) == 2003  # also when "12" and "3" are done already
