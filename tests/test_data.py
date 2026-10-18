import os

import numpy as np
import pytest
import torch

from cosmos_latents.data import Sample, is_current, load_samples, select_maze


@pytest.fixture
def maze(tmp_path):
    n, t_max = 6, 40
    lengths = torch.tensor([40, 40, 20, 40, 35, 40])
    states = torch.zeros(n, t_max, 4)
    for e in range(n):
        states[e, :, 0] = torch.linspace(0, 1 + e, t_max)
    os.makedirs(tmp_path / "obses")
    for e in range(n):
        torch.save(
            torch.full((int(lengths[e]), 16, 16, 3), e, dtype=torch.uint8), tmp_path / "obses" / f"episode_{e:03d}.pth"
        )
    torch.save(states, tmp_path / "states.pth")
    torch.save(lengths, tmp_path / "seq_lengths.pth")
    return str(tmp_path)


def test_select_maze_picks_the_longest_travel(maze):
    samples = select_maze(maze, k=2, n_frames=13)
    assert [s.source for s in samples] == ["episode_005", "episode_003"]
    assert samples[0].stride == 3 and samples[0].frames.shape == (13, 16, 16, 3)
    assert samples[0].fit == "pad"


def test_select_maze_rejects_impossible_requests(maze):
    with pytest.raises(ValueError):
        select_maze(maze, k=2, n_frames=41)


def test_sample_round_trip(tmp_path):
    s = Sample(
        "bridge_1",
        "bridge",
        "123",
        "clip 123",
        np.zeros((5, 4, 4, 3), np.uint8),
        np.zeros((5, 3)),
        "prompt",
        "crop",
        1,
        state=np.ones((5, 6)),
        gripper=np.ones(5),
    )
    s.save(str(tmp_path / "bridge_1.npz"))
    (loaded,) = load_samples(str(tmp_path))
    assert loaded.id == "bridge_1" and loaded.stride == 1 and loaded.prompt == "prompt"
    np.testing.assert_array_equal(loaded.state, s.state)


def test_is_current_compares_the_stored_settings(tmp_path):
    f = str(tmp_path / "out.npz")
    assert not is_current(f, guidance=0.0)
    np.savez(f, z=np.zeros(2), guidance=np.array(7.0))
    assert is_current(f, guidance=7.0)
    assert not is_current(f, guidance=0.0)
    assert not is_current(f, guidance=7.0, seed=0)  # a setting the file does not record
