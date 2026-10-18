"""Sampling helpers against a minimal stand-in for the repo's pipeline."""

from types import SimpleNamespace

import numpy as np
import torch

from cosmos_latents.cosmos import X0Recorder, generate_action_chain, planar_actions


class FakeModel:
    """13-frame model: the latent is the input video's frame means; decoding repeats latent frames."""

    def __init__(self):
        self.config = SimpleNamespace(state_t=4)
        self.tokenizer = SimpleNamespace(get_pixel_num_frames=lambda t: 1 + 4 * (t - 1))
        self.text_encoder = None
        self.calls = []

    def generate_samples_from_batch(self, batch, n_sample, guidance, seed, is_negative_prompt, num_steps):
        video = batch["video"]
        self.calls.append(
            dict(seed=seed, guidance=guidance, first=video[0, :, 0].clone(), action=batch["action"].clone())
        )
        z = torch.full((1, 16, 4, 2, 2), float(seed))
        z[:, :, 0] = video[0, :, 0].float().mean()
        return z

    def decode(self, z):
        frames = z[:, :3].repeat_interleave(4, dim=2)[:, :, 3:]  # 13 frames
        return frames / 100.0


class FakePipe:
    def __init__(self):
        self.model = FakeModel()

    def _get_data_batch_input(self, video, prompt, action, num_conditional_frames, negative_prompt, use_neg_prompt):
        return {"video": video, "action": action}


def test_action_chain_conditions_each_call_on_the_previous_last_frame():
    pipe = FakePipe()
    first = torch.full((3, 2, 2), 7, dtype=torch.uint8)
    actions = np.arange(48 * 7, dtype=np.float32).reshape(48, 7)
    z, video = generate_action_chain(pipe, first, actions, seed=0, negative_prompt="")
    calls = pipe.model.calls
    assert [c["seed"] for c in calls] == [0, 12, 24, 36]
    assert [c["guidance"] for c in calls] == [0.0] * 4
    assert torch.equal(calls[0]["first"], first)
    for prev, call in zip(calls, calls[1:]):
        assert torch.equal(
            call["first"],
            (torch.clamp((torch.full((3, 2, 2), prev["seed"] / 100.0) + 1) / 2, 0, 1) * 255).to(torch.uint8),
        )
    np.testing.assert_array_equal(torch.cat([c["action"] for c in calls]).numpy(), actions)
    assert z.shape == (16, 13, 2, 2) and video.shape == (3, 49, 2, 2)
    assert torch.equal(z[:, 4:7], torch.full((16, 3, 2, 2), 12.0))  # later calls contribute latent frames 1..3


def test_action_chain_pads_a_short_last_call():
    pipe = FakePipe()
    z, video = generate_action_chain(
        pipe, torch.zeros(3, 2, 2, dtype=torch.uint8), np.ones((20, 7), np.float32), negative_prompt=""
    )
    assert len(pipe.model.calls) == 2
    assert torch.equal(pipe.model.calls[1]["action"][8:], torch.zeros(4, 7))
    assert z.shape[1] == 6 and video.shape[1] == 21


def test_x0_recorder_recovers_the_clean_latent():
    x0 = torch.randn(1, 16, 4, 2, 2)

    class Model:
        sample_scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000))

        def get_velocity_fn_from_batch(self, batch, guidance, is_negative_prompt=False):
            return lambda noise, x_t, timestep: noise - x0  # exact rectified-flow velocity

    model, noise = Model(), torch.randn_like(x0)
    recorder = X0Recorder(every=2).attach(model)
    velocity = model.get_velocity_fn_from_batch({}, 3.0)
    for sigma in (1.0, 0.75, 0.5, 0.25):
        x_t = sigma * noise + (1 - sigma) * x0
        velocity(noise, x_t, torch.tensor([[sigma * 1000]]))
    recorder.detach(model)
    assert recorder.sigmas == [1.0, 0.5]
    for x in recorder.x0s:
        torch.testing.assert_close(x.float(), x0, atol=1e-2, rtol=0)
    assert "wrapped" not in model.get_velocity_fn_from_batch.__qualname__


def test_planar_actions():
    act = planar_actions(np.array([[0.0, 0.0], [1.0, 2.0]]), scale=0.5, gripper=1.0)
    np.testing.assert_allclose(act, [[0.5, 1.0, 0, 0, 0, 0, 1.0]])
