"""Access to Cosmos-Predict2.5 through the repo's own inference class, without modifying the repo.

Latents are returned exactly as the model holds them (normalised by the VAE's per-channel mean and std):
    pixel clip [3, T, H, W]  ->  latent [16, 1 + (T - 1) // 4, H / 8, W / 8]
"""

from __future__ import annotations

import contextlib
import dataclasses

import numpy as np
import torch

from .video import latent_length

ACTION_CONFIG = "cosmos_predict2/_src/predict2/action/configs/action_conditioned/config.py"
TRAIN_EXPERIMENT = "ac_reason_embeddings_rectified_flow_2b_256_320"  # the Bridge post-training recipe, as bridge_eval

# robot/action-cond is sampled without classifier-free guidance, as in NVIDIA's benchmark of this checkpoint
# (cosmos_predict2/_src/predict2/action/inference/inference.py). With the public example's default of 7 the frames
# over-saturate within the first call.
ACTION_GUIDANCE = 0.0


def load_pipeline(model_name: str, checkpoint: str | None = None, experiment: str | None = None):
    """`model_name` as on the repo's CLI ("2B/post-trained", "2B/robot/action-cond"); the "2B/" prefix is optional.
    With `checkpoint`, a .pt file of EMA weights from one of our Bridge training runs (jobs/jupiter_eval.sbatch converts
    them) is loaded instead of the released weights, with the config of `experiment` (default: the training recipe),
    through the same loader as scripts/bridge_eval.py; `model_name` then only says that it is an action model.

    Sampling goes through `generate`, not the repo's `generate_vid2world`, so the DiT and the tokenizer stay on the GPU;
    `generate` moves the text encoder to the CPU once the embeddings exist."""
    import os

    from cosmos_predict2._src.predict2.inference.video2world import Video2WorldInference
    from cosmos_predict2.config import MODEL_CHECKPOINTS, MODEL_KEYS

    if checkpoint:
        kwargs = dict(experiment_name=experiment or TRAIN_EXPERIMENT, ckpt_path=os.path.abspath(checkpoint))
    else:
        key = MODEL_KEYS[model_name] if model_name in MODEL_KEYS else MODEL_KEYS["2B/" + model_name]
        ckpt = MODEL_CHECKPOINTS[key]
        kwargs = dict(experiment_name=ckpt.experiment, ckpt_path=ckpt.s3.uri)
    kwargs.update(s3_credential_path="", context_parallel_size=1)
    if "action" in model_name:
        kwargs["config_file"] = ACTION_CONFIG
    return Video2WorldInference(**kwargs)


def pixel_frames(model) -> int:
    """Frames the model generates per call (93 for the base model, 13 for robot/action-cond)."""
    return model.tokenizer.get_pixel_num_frames(model.config.state_t)


def release_text_encoder(model) -> None:
    """Move the text encoder to the CPU once the embeddings exist, as `generate_vid2world` does."""
    te = getattr(model, "text_encoder", None)
    if te is not None and getattr(te, "model", None) is not None:
        te.model = te.model.to("cpu")
        torch.cuda.empty_cache()


def flatten(z: torch.Tensor) -> torch.Tensor:
    """[16, Tl, h, w] -> [Tl, 16 * h * w]: one point per latent frame."""
    return z.permute(1, 0, 2, 3).reshape(z.shape[1], -1)


@torch.no_grad()
def encode(model, video: torch.Tensor) -> torch.Tensor:
    """[1, 3, T, H, W] uint8 -> latent [1, 16, Tl, h, w] (float32, CPU)."""
    x = video.cuda().to(torch.bfloat16) / 127.5 - 1.0
    return model.encode(x).float().cpu()


@torch.no_grad()
def encode_frames(model, video: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """Each frame encoded as a one-frame clip: [1, 3, T, H, W] uint8 -> [T, 16, h, w]."""
    out = []
    for s in range(0, video.shape[2], chunk):
        frames = video[0, :, s : s + chunk].permute(1, 0, 2, 3).unsqueeze(2)  # [b, 3, 1, H, W]
        x = frames.cuda().to(torch.bfloat16) / 127.5 - 1.0
        out.append(model.encode(x)[:, :, 0].float().cpu())
    return torch.cat(out)


@torch.no_grad()
def decode(model, z: torch.Tensor) -> torch.Tensor:
    """Latent [1, 16, Tl, h, w] -> uint8 video [3, T, H, W], converted as `examples/action_conditioned.py` does."""
    video = model.decode(z)[0].float()
    return (torch.clamp((video + 1) / 2, 0, 1) * 255).to(torch.uint8)


def condition_video(cond: torch.Tensor, n_frames: int) -> torch.Tensor:
    """Conditioning frames [1, 3, n, H, W] padded to `n_frames` by repeating the last one (the repo's padding)."""
    pad = cond[:, :, -1:].expand(-1, -1, n_frames - cond.shape[2], -1, -1)
    return torch.cat([cond, pad], dim=2).contiguous()


def action_video(first: torch.Tensor, n_frames: int) -> torch.Tensor:
    """First frame [3, H, W] followed by zeros, the input format of the action-conditioned model."""
    video = torch.zeros(1, 3, n_frames, *first.shape[-2:], dtype=torch.uint8)
    video[0, :, 0] = first
    return video


def generate(
    pipe,
    video: torch.Tensor,
    prompt: str,
    action: torch.Tensor | None = None,
    n_cond_latent: int = 1,
    guidance: float = 7.0,
    seed: int = 0,
    num_steps: int = 35,
    negative_prompt: str | None = None,
    offload_text_encoder: bool = True,
) -> torch.Tensor:
    """One sampling run of `generate_samples_from_batch`; returns the denoised latent [1, 16, Tl, h, w] on the GPU."""
    if negative_prompt is None:
        from cosmos_predict2.config import DEFAULT_NEGATIVE_PROMPT

        negative_prompt = DEFAULT_NEGATIVE_PROMPT
    batch = pipe._get_data_batch_input(
        video=video,
        prompt=prompt,
        action=action,
        num_conditional_frames=n_cond_latent,
        negative_prompt=negative_prompt,
        use_neg_prompt=True,
    )
    if offload_text_encoder:
        release_text_encoder(pipe.model)
    with torch.no_grad():
        return pipe.model.generate_samples_from_batch(
            batch, n_sample=1, guidance=guidance, seed=seed, is_negative_prompt=True, num_steps=num_steps
        )


def make_batch(pipe, video: torch.Tensor, n_actions: int = 12, action_dim: int = 7, negative_prompt: str | None = None):
    """The model's input batch for one start video [1, 3, T, H, W] (the format of `action_video`), built once per
    clip with the text embeddings of the empty prompt; the actions in it are placeholders that `imagine_batch`
    replaces. The text encoder is released afterwards."""
    if negative_prompt is None:
        from cosmos_predict2.config import DEFAULT_NEGATIVE_PROMPT

        negative_prompt = DEFAULT_NEGATIVE_PROMPT
    batch = pipe._get_data_batch_input(
        video=video,
        prompt="",
        action=torch.zeros(n_actions, action_dim),
        num_conditional_frames=1,
        negative_prompt=negative_prompt,
        use_neg_prompt=True,
    )
    release_text_encoder(pipe.model)
    return batch


def repeat_batch(batch: dict, actions: torch.Tensor) -> dict:
    """The batch of `make_batch` with one row per action sequence of `actions` [B, T, 7]: every tensor with a leading
    1 is repeated B times, every one-item list too, the rest is shared; the actions replace the placeholders."""
    n = actions.shape[0]
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == 1:
            out[k] = v.repeat(n, *([1] * (v.dim() - 1)))
        elif isinstance(v, list) and len(v) == 1:
            out[k] = v * n
        else:
            out[k] = v
    out["action"] = actions.to(batch["action"].device, batch["action"].dtype)
    return out


@contextlib.contextmanager
def shared_encode(model):
    """While active, `model.encode` encodes the first row of its input only and repeats the latent: the rows of a
    repeated batch are the same video, so one encoding serves all of them."""
    original = model.encode
    own = model.__dict__.get("encode")  # an instance attribute, if the model had one (its class defines encode)

    def once(x: torch.Tensor) -> torch.Tensor:
        z = original(x[:1])
        return z.expand(x.shape[0], *z.shape[1:])

    model.__dict__["encode"] = once
    try:
        yield
    finally:
        if own is None:
            del model.__dict__["encode"]
        else:
            model.__dict__["encode"] = own


def inference_conditions(model, data_batch: dict):
    """The conditional and unconditional conditions of a batch for sampling, built as NVIDIA's
    `get_velocity_fn_from_batch` builds them (the conditioner, the start frames encoded as `gt_frames`, the
    inference edit), with the start frame encoded once for all rows."""
    from cosmos_predict2._src.predict2.conditioner import DataType

    num_conditional_frames = data_batch.get("num_conditional_frames", 1)
    if "neg_t5_text_embeddings" in data_batch:
        condition, uncondition = model.conditioner.get_condition_with_negative_prompt(data_batch)
    else:
        condition, uncondition = model.conditioner.get_condition_uncondition(data_batch)
    kind = DataType.IMAGE if model.is_image_batch(data_batch) else DataType.VIDEO
    condition, uncondition = condition.edit_data_type(kind), uncondition.edit_data_type(kind)
    with shared_encode(model):
        _, x0, _ = model.get_data_and_condition(data_batch)
    kw = dict(
        random_min_num_conditional_frames=model.config.min_num_conditional_frames,
        random_max_num_conditional_frames=model.config.max_num_conditional_frames,
        num_conditional_frames=num_conditional_frames,
        conditional_frames_probs=model.config.conditional_frames_probs,
    )
    condition = condition.set_video_condition(gt_frames=x0, **kw)
    uncondition = uncondition.set_video_condition(gt_frames=x0, **kw)
    condition = condition.edit_for_inference(is_cfg_conditional=True, num_conditional_frames=num_conditional_frames)
    uncondition = uncondition.edit_for_inference(
        is_cfg_conditional=False, num_conditional_frames=num_conditional_frames
    )
    _, condition, _, _ = model.broadcast_split_for_model_parallelsim(x0, condition, None, None)
    _, uncondition, _, _ = model.broadcast_split_for_model_parallelsim(x0, uncondition, None, None)
    return condition, uncondition


def imagine_batch(
    pipe,
    batch: dict,
    actions,
    guidance: float = ACTION_GUIDANCE,
    seed: int = 0,
    num_steps: int = 35,
    shift: float = 5.0,
    grad: bool = False,
) -> torch.Tensor:
    """The latents [B, 16, Tl, h, w] (float32, GPU) the model imagines from the start frame of `batch` (`make_batch`)
    under B action sequences `actions` [B, T, 7], in one sampling run: NVIDIA's sampler step for step (the same
    scheduler, timesteps and shift as `generate_samples_from_batch`), with the same noise for every sequence (the one
    their seed draws for a single sample, so sequences differ in their actions only), the start frame encoded once,
    and at guidance 0 the conditional pass only (their sampler also runs the unconditional pass and multiplies it by
    the guidance, 0). A batch of 1 reproduces `generate`. With `grad`, `actions` may be a tensor that requires
    gradients and the latents carry them (each net call is recomputed in the backward pass instead of keeping its
    activations; the scheduler, which keeps state, is not)."""
    from cosmos_predict2._src.imaginaire.utils import misc

    model = pipe.model
    as_array = torch.as_tensor(np.asarray(actions, np.float32)) if not torch.is_tensor(actions) else None
    actions_t = actions.float() if as_array is None else as_array
    assert actions_t.dim() == 3, f"actions must be [B, T, 7], got {tuple(actions_t.shape)}"
    with torch.set_grad_enabled(grad):
        data_batch = repeat_batch(batch, actions_t)
        n = actions_t.shape[0]
        model._normalize_video_databatch_inplace(data_batch)
        model._augment_image_dim_inplace(data_batch)
        input_key = model.input_image_key if model.is_image_batch(data_batch) else model.input_data_key
        t_pix, h_pix, w_pix = data_batch[input_key].shape[-3:]
        state_shape = (
            model.config.state_ch,
            model.tokenizer.get_latent_num_frames(t_pix),
            h_pix // model.tokenizer.spatial_compression_factor,
            w_pix // model.tokenizer.spatial_compression_factor,
        )
        device = model.tensor_kwargs["device"]
        noise = misc.arch_invariant_rand((1, *state_shape), torch.float32, device, seed)
        noise = noise.expand(n, *state_shape).contiguous()
        seed_g = torch.Generator(device=device)
        seed_g.manual_seed(seed)
        model.sample_scheduler.set_timesteps(
            num_steps, device=device, shift=shift, use_kerras_sigma=model.config.use_kerras_sigma_at_inference
        )
        action = data_batch["action"]
        if grad and action.requires_grad:
            # NVIDIA's conditioner deep-copies the batch, which a tensor inside a graph does not allow: the
            # conditions are built from a detached copy and the actions that carry the gradient put back after
            data_batch["action"] = action.detach()
            condition, uncondition = inference_conditions(model, data_batch)
            condition, uncondition = with_action(condition, action), with_action(uncondition, action)
        else:
            condition, uncondition = inference_conditions(model, data_batch)
        latents = noise
        for t in model.sample_scheduler.timesteps:
            timestep = torch.stack([t]).unsqueeze(0)
            velocity = _denoise(model, noise, latents, timestep, condition, grad)
            if guidance != 0:
                v_uncond = _denoise(model, noise, latents, timestep, uncondition, grad)
                velocity = velocity + guidance * (velocity - v_uncond)
            latents = model.sample_scheduler.step(
                velocity.unsqueeze(0), t, latents.unsqueeze(0), return_dict=False, generator=seed_g
            )[0].squeeze(0)
        return latents.float()


def with_action(condition, action: torch.Tensor):
    """The condition with its `action` field replaced, rebuilt as NVIDIA's conditions rebuild themselves
    (`type(self)(**self.to_dict(skip_underscore=False))`)."""
    kwargs = condition.to_dict(skip_underscore=False)
    kwargs["action"] = action
    return type(condition)(**kwargs)


def _denoise(model, noise, latents, timestep, condition, grad: bool) -> torch.Tensor:
    if not grad:
        return model.denoise(noise, latents, timestep, condition)
    from torch.utils.checkpoint import checkpoint

    return checkpoint(model.denoise, noise, latents, timestep, condition, use_reentrant=False)


def zero_action_condition(pipe, batch: dict, n: int, n_actions: int = 12, action_dim: int = 7):
    """The conditional condition of `batch` (`make_batch`) for n rows with every action zero: the conditioning the
    feature pass reads the model's hidden states under, the same for every clip it embeds, so that the commanded
    actions do not enter the features."""
    model = pipe.model
    data_batch = repeat_batch(batch, torch.zeros(n, n_actions, action_dim))
    model._normalize_video_databatch_inplace(data_batch)
    model._augment_image_dim_inplace(data_batch)
    return inference_conditions(model, data_batch)[0]


def block_features(model, condition, x0: torch.Tensor, block: int, sigma: float, seed: int = 0) -> torch.Tensor:
    """The tokens leaving `block` (1-based) [B, T, N, D] (float32) when the net sees the clean latent x0 [B, 16, T,
    h, w] noised to `sigma` (the same noise for every row, drawn from `seed`) under `condition`, the start frame held
    as the conditioning frame, as `denoise` holds it. Carries gradients to x0."""
    b, c, t, h, w = x0.shape
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    eps = torch.randn((1, c, t, h, w), generator=g).to(x0.device).expand_as(x0)
    xt = (1 - sigma) * x0.float() + sigma * eps
    mask = condition.condition_video_input_mask_B_C_T_H_W[:1].repeat(1, c, 1, 1, 1).type_as(xt)
    gt = condition.gt_frames[:1].type_as(xt)
    x_in = gt * mask + xt * (1 - mask)
    timesteps = torch.full((1, 1), sigma * 1000.0, device=x0.device, dtype=torch.float32)
    _, hidden = model.net(
        x_B_C_T_H_W=x_in.to(**model.tensor_kwargs),
        timesteps_B_T=timesteps,
        intermediate_feature_ids=[block - 1],
        **condition.to_dict(),
    )
    f = hidden[0].float()
    return f.view(b, t, f.shape[1] // t, f.shape[2])


def generate_action_chain(
    pipe,
    first_frame: torch.Tensor,
    actions: np.ndarray,
    guidance: float = ACTION_GUIDANCE,
    seed: int = 0,
    num_steps: int = 35,
    negative_prompt: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Roll the action-conditioned model over `actions` [N, 7] in consecutive calls, as `examples/action_conditioned.py`
    does: each call starts from the last decoded frame of the previous one, with seed = seed + start index.

    Returns the latent path [16, latent_length(1 + N), h, w] (float32, CPU) and the decoded video
    [3, 1 + N, H, W] uint8.
    The first latent frame of every later call re-encodes the previous call's last frame and is dropped.
    """
    n_pix = pixel_frames(pipe.model)
    chunk = n_pix - 1
    n_actions = len(actions)
    n_calls = int(np.ceil(n_actions / chunk))
    actions = np.concatenate([actions, np.zeros((n_calls * chunk - n_actions, actions.shape[1]), actions.dtype)])
    cond = first_frame
    latents, frames = [], []
    for c in range(n_calls):
        z = generate(
            pipe,
            action_video(cond, n_pix),
            prompt="",
            action=torch.from_numpy(actions[c * chunk : (c + 1) * chunk]).float(),
            guidance=guidance,
            seed=seed + c * chunk,
            num_steps=num_steps,
            negative_prompt=negative_prompt,
        )
        video = decode(pipe.model, z).cpu()
        latents.append(z[0].float().cpu()[:, 0 if c == 0 else 1 :])
        frames.append(video[:, 0 if c == 0 else 1 :])
        cond = video[:, -1]
    return torch.cat(latents, dim=1)[:, : latent_length(1 + n_actions)], torch.cat(frames, dim=1)[:, : 1 + n_actions]


def bridge_actions(state: np.ndarray, gripper: np.ndarray) -> np.ndarray:
    """Bridge arm actions [T - 1, 7] from states, with the repo's defaults (translation and rotation scaled by 20)."""
    from cosmos_predict2.action_conditioned import get_action_sequence_from_states

    meta = {"state": np.asarray(state).tolist(), "continuous_gripper_state": np.asarray(gripper).tolist()}
    return np.asarray(get_action_sequence_from_states(meta), np.float32)


def planar_actions(pos: np.ndarray, scale: float, gripper: float) -> np.ndarray:
    """2-D displacements as arm actions [T - 1, 7]: x-y translation scaled by `scale`, no rotation, fixed gripper."""
    d = np.diff(pos, axis=0)
    act = np.zeros((len(d), 7), np.float32)
    act[:, :2] = d * scale
    act[:, 6] = gripper
    return act


@dataclasses.dataclass
class X0Recorder:
    """Records the denoiser's clean-latent estimate x0 = x_t - sigma * v at sampling steps.

    The checkpoints are rectified-flow models: `generate_samples_from_batch` integrates the velocity returned by
    `model.get_velocity_fn_from_batch(...)` with FlowUniPCMultistepScheduler, sigma = timestep / 1000. Wrapping that
    method records x0 without touching the repo. Conditioning latent frames are not meaningful in x0.
    """

    every: int = 1
    sigmas: list = dataclasses.field(default_factory=list)
    x0s: list = dataclasses.field(default_factory=list)
    _calls: int = 0
    _original = None

    def attach(self, model) -> X0Recorder:
        self.sigmas.clear()
        self.x0s.clear()
        self._calls = 0
        n_train = float(getattr(model.sample_scheduler.config, "num_train_timesteps", 1000))
        self._original = model.get_velocity_fn_from_batch
        rec = self

        def wrapped(*args, **kwargs):
            velocity = rec._original(*args, **kwargs)

            def velocity_fn(noise, x_t, timestep):
                v = velocity(noise, x_t, timestep)
                if rec._calls % rec.every == 0:
                    sigma = float(timestep.flatten()[0]) / n_train
                    rec.sigmas.append(sigma)
                    rec.x0s.append((x_t.float() - sigma * v.float()).detach().to("cpu", torch.float16))
                rec._calls += 1
                return v

            return velocity_fn

        model.get_velocity_fn_from_batch = wrapped
        return self

    def detach(self, model) -> None:
        if self._original is not None:
            model.get_velocity_fn_from_batch = self._original
            self._original = None
