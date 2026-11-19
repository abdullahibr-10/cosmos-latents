"""Sampling helpers against a minimal stand-in for the repo's pipeline."""

from types import SimpleNamespace

import numpy as np
import pytest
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


class SamplerModel:
    """A stand-in with the pieces `imagine_batch` touches: the latent of a video is its frame means per latent
    frame; `denoise` returns a velocity that depends on the actions of the row, so rows differ by their actions
    only; the scheduler integrates the velocity in equal steps."""

    input_data_key = "video"
    input_image_key = "images"

    def __init__(self):
        self.config = SimpleNamespace(
            state_ch=16,
            state_t=4,
            min_num_conditional_frames=1,
            max_num_conditional_frames=1,
            conditional_frames_probs=None,
            use_kerras_sigma_at_inference=False,
        )
        self.tokenizer = SimpleNamespace(
            get_pixel_num_frames=lambda t: 1 + 4 * (t - 1),
            get_latent_num_frames=lambda n: 1 + (n - 1) // 4,
            spatial_compression_factor=8,
        )
        self.tensor_kwargs = {"device": "cpu", "dtype": torch.float32}
        self.text_encoder = None
        self.encoded, self.denoised = [], []
        self.conditioner = SimpleNamespace(
            get_condition_with_negative_prompt=lambda b: (
                SimpleNamespace(**self._cond(b, True)),
                SimpleNamespace(**self._cond(b, False)),
            ),
        )
        self.sample_scheduler = SimpleNamespace(set_timesteps=self._set_timesteps, timesteps=None, step=self._step)

    def _cond(self, batch, conditional):
        return dict(
            action=batch["action"],
            conditional=conditional,
            edit_data_type=lambda kind: self._wrap(batch, conditional),
        )

    def _wrap(self, batch, conditional):
        c = SimpleNamespace(action=batch["action"], conditional=conditional, gt_frames=None)
        c.set_video_condition = lambda gt_frames, **kw: setattr(c, "gt_frames", gt_frames) or c
        c.edit_for_inference = lambda is_cfg_conditional, num_conditional_frames: c
        return c

    def _set_timesteps(self, num_steps, device, shift, use_kerras_sigma):
        self.sample_scheduler.timesteps = torch.linspace(1000, 1000 / num_steps, num_steps)

    def _step(self, velocity, t, latents, return_dict, generator):
        n = len(self.sample_scheduler.timesteps)
        return (latents - velocity / n,)

    def is_image_batch(self, batch):
        return "images" in batch

    def _normalize_video_databatch_inplace(self, batch):
        if batch["video"].dtype == torch.uint8:
            batch["video"] = batch["video"].float() / 127.5 - 1.0

    def _augment_image_dim_inplace(self, batch):
        pass

    def encode(self, x):
        self.encoded.append(x.shape[0])
        b, _, t, h, w = x.shape
        z = x.float().mean(dim=(1, 3, 4))  # [b, t]
        return z[:, None, ::4, None, None].expand(b, 16, 1 + (t - 1) // 4, h // 8, w // 8).contiguous()

    def get_data_and_condition(self, batch):
        z = self.encode(batch["video"])
        return batch["video"], z, SimpleNamespace()

    def denoise(self, noise, xt, timestep, condition):
        self.denoised.append(condition.conditional)
        # the velocity moves every row towards the sum of its actions, broadcast over the latent
        target = condition.action.float().sum(dim=(1, 2)).view(-1, 1, 1, 1, 1)
        return xt - target - condition.gt_frames.float()

    def broadcast_split_for_model_parallelsim(self, x0, condition, eps, sigma):
        return x0, condition, eps, sigma


class SamplerPipe:
    def __init__(self):
        self.model = SamplerModel()

    def _get_data_batch_input(self, video, prompt, action, num_conditional_frames, negative_prompt, use_neg_prompt):
        return {
            "dataset_name": "video_data",
            "video": video,
            "action": action.unsqueeze(0),
            "fps": torch.ones(1),
            "padding_mask": torch.zeros(1, 1, 16, 16),
            "num_conditional_frames": num_conditional_frames,
            "ai_caption": [prompt],
            "t5_text_embeddings": torch.zeros(1, 4, 8),
            "neg_t5_text_embeddings": torch.ones(1, 4, 8),
        }


def _stub_nvidia_modules(monkeypatch):
    import sys
    import types

    misc = types.ModuleType("cosmos_predict2._src.imaginaire.utils.misc")

    def arch_invariant_rand(shape, dtype, device, seed=None):
        return torch.from_numpy(np.random.RandomState(seed).standard_normal(shape).astype(np.float32)).to(dtype)

    misc.arch_invariant_rand = arch_invariant_rand
    conditioner = types.ModuleType("cosmos_predict2._src.predict2.conditioner")
    conditioner.DataType = SimpleNamespace(IMAGE="image", VIDEO="video")
    config = types.ModuleType("cosmos_predict2.config")
    config.DEFAULT_NEGATIVE_PROMPT = "neg"
    for name, module in {
        "cosmos_predict2": types.ModuleType("cosmos_predict2"),
        "cosmos_predict2.config": config,
        "cosmos_predict2._src": types.ModuleType("cosmos_predict2._src"),
        "cosmos_predict2._src.imaginaire": types.ModuleType("cosmos_predict2._src.imaginaire"),
        "cosmos_predict2._src.imaginaire.utils": types.ModuleType("cosmos_predict2._src.imaginaire.utils"),
        "cosmos_predict2._src.imaginaire.utils.misc": misc,
        "cosmos_predict2._src.predict2": types.ModuleType("cosmos_predict2._src.predict2"),
        "cosmos_predict2._src.predict2.conditioner": conditioner,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_repeat_batch_and_shared_encode():
    from cosmos_latents.cosmos import repeat_batch, shared_encode

    pipe = SamplerPipe()
    video = torch.randint(0, 255, (1, 3, 13, 16, 16), dtype=torch.uint8)
    batch = pipe._get_data_batch_input(video, "", torch.zeros(12, 7), 1, "neg", True)
    actions = torch.arange(3 * 12 * 7, dtype=torch.float32).view(3, 12, 7)
    rep = repeat_batch(batch, actions)
    assert rep["video"].shape == (3, 3, 13, 16, 16) and torch.equal(rep["video"][2], video[0])
    assert rep["fps"].shape == (3,) and rep["t5_text_embeddings"].shape == (3, 4, 8)
    assert rep["ai_caption"] == ["", "", ""] and rep["num_conditional_frames"] == 1
    assert torch.equal(rep["action"], actions) and rep["action"].dtype == batch["action"].dtype
    assert batch["video"].shape[0] == 1  # the original is untouched
    model = pipe.model
    with shared_encode(model):
        z = model.encode(rep["video"])
    assert model.encoded == [1] and z.shape[0] == 3 and torch.equal(z[0], z[2])
    model.encode(rep["video"])
    assert model.encoded == [1, 3]  # the original method is back


def test_imagine_batch_rows_differ_by_their_actions_only(monkeypatch):
    from cosmos_latents.cosmos import imagine_batch, make_batch

    _stub_nvidia_modules(monkeypatch)
    pipe = SamplerPipe()
    model = pipe.model
    video = torch.randint(0, 255, (1, 3, 13, 16, 16), dtype=torch.uint8)
    batch = make_batch(pipe, video)
    assert batch["action"].shape == (1, 12, 7)
    actions = np.zeros((3, 12, 7), np.float32)
    actions[1, :, 0] = 1.0  # row 1 moves, row 2 equals row 0
    z = imagine_batch(pipe, batch, actions, guidance=0.0, seed=3, num_steps=5)
    assert z.shape == (3, 16, 4, 2, 2) and z.dtype == torch.float32
    assert torch.equal(z[0], z[2]) and not torch.equal(z[0], z[1])
    assert model.encoded == [1]  # the start frame encoded once for the three rows
    assert model.denoised == [True] * 5  # guidance 0: the conditional pass only
    # one row alone gives the same latent as that row in the batch (the same noise and steps)
    z1 = imagine_batch(pipe, batch, actions[1:2], guidance=0.0, seed=3, num_steps=5)
    assert torch.allclose(z1[0], z[1])
    # with guidance the unconditional pass runs as well
    model.denoised.clear()
    imagine_batch(pipe, batch, actions[:1], guidance=1.0, seed=3, num_steps=2)
    assert model.denoised == [True, False, True, False]
    # the same seed draws the same noise for one row and for many; another seed another latent
    other = imagine_batch(pipe, batch, actions[1:2], guidance=0.0, seed=4, num_steps=5)
    assert not torch.allclose(other[0], z[1])
    with pytest.raises(AssertionError):
        imagine_batch(pipe, batch, actions[0], guidance=0.0)


def test_with_action_rebuilds_the_condition():
    import dataclasses

    from cosmos_latents.cosmos import with_action

    @dataclasses.dataclass
    class Cond:
        action: torch.Tensor
        gt_frames: torch.Tensor
        _hidden: int = 3

        def to_dict(self, skip_underscore=True):
            d = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
            return {k: v for k, v in d.items() if not (skip_underscore and k.startswith("_"))}

    c = Cond(torch.zeros(2, 12, 7), torch.ones(1), _hidden=5)
    a = torch.ones(2, 12, 7, requires_grad=True) * 2  # a tensor inside a graph
    c2 = with_action(c, a)
    assert c2.action is a and c2._hidden == 5 and torch.equal(c2.gt_frames, c.gt_frames)
    assert torch.equal(c.action, torch.zeros(2, 12, 7))  # the original is untouched
    c2.action.sum().backward()  # the gradient still flows
