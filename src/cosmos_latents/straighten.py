"""Bridge post-training with an extra loss on the denoiser, held near a frozen reference model by a KL term.

NVIDIA's training step (Text2WorldModelRectifiedFlow.training_step) draws one noise level sigma per clip, noises the
clean latent x0 to x_sigma = (1 - sigma) x0 + sigma eps, runs the DiT once and gets the velocity v_hat, and the main
loss is the squared error against v = eps - x0. This model adds a term read at one of two places of the same pass:

    straighten_on = x0_hat   x0_hat = x_sigma - sigma v_hat, the denoiser's estimate of the clean latent (the sampler
                             at inference is a chain of such estimates); a path per 2x2 patch of it, 64 values, 320 per
                             frame. Frame 0 is the real conditioning frame, because `denoise` puts the true velocity
                             on that frame. The main loss pins x0_hat to the real latents, so the two losses compete.
    straighten_on = hidden   the tokens leaving block `straighten_block` (1-based, as REPA counts its layer 8 of 28):
                             a path per token, 2048 values, 320 per frame, read through the net's own
                             `intermediate_feature_ids`. No loss says what these tokens should be, so the term trains
                             blocks 1 to k without a target to fight; blocks k+1 to 28 are untouched by it.

and of one of two kinds:

    straighten_loss = curvature   the curvature loss of cosmos_latents.curvature (the paper's per-token form): losses
                                  A (x0_hat) and B (hidden).
    straighten_loss = distance    loss C's distance alignment (cosmos_latents.planhead.distance_alignment): a small
                                  head on the tokens, `net.plan_head`, trained jointly with the DiT, maps each latent
                                  frame to `straighten_head_dim` values whose distances within a clip should follow the
                                  distances of the gripper. The gripper positions come from the batch's own actions
                                  (planhead.integrate_actions), so NVIDIA's data loader is unchanged. The head is part
                                  of the net (optimizer, FSDP, EMA and checkpoints see it; inference loads non-strict
                                  and ignores it).
s
Two ways to weight the main loss and the term: `total = main + straighten_lambda * term` (the paper's form, the
default), or with `straighten_alpha` in (0, 1) the convex form of the weight ablation, `total = (1 - alpha) * main +
alpha * term`, which is the first form with lambda = alpha / (1 - alpha) up to a factor on the whole loss (Adam does
not see such a factor). With alpha set, straighten_lambda is not used. wandb's `loss` is the total either way,
`edm_loss` the main loss alone.

The KL term. With `straighten_teacher` (a .pt of weights, or a checkpoint of NVIDIA's registry by uuid or hf:// uri)
and `straighten_kl` = beta > 0, a frozen copy of those weights, the teacher, sees the same noised batch in every step,
and `beta * kl` is added to the total, where kl is the squared difference between the student's and the teacher's
output, divided by the teacher's mean square (scale-free). For a diffusion model this expected squared difference of
the two velocity fields bounds the KL divergence between the two models' video distributions, and it is the standard
form of KL-regularised fine-tuning (the objective pushes, the KL to the reference holds). `straighten_kl_on` places it:
`output` on the velocity (frames 1.., the conditioning frame excepted, as in the main loss), `hidden` on the tokens
of block `straighten_block`, or `same` (the default), the place the term reads. The teacher lives outside the model's
modules: not sharded, not in checkpoints, not in the optimizer; one extra forward pass per step, no gradient. With
the student started from the teacher's weights (jobs/jupiter_train.sbatch START=released), kl is 0 at step 1.

Every `straighten_log_every` steps rank 0 logs, for its own batch: the loss terms, the mean turn angle per token and
per whole frame of what the term reads, the angles of x0_hat (always) and of the real x0 for reference, the kl (raw
and relative), and for terms on the output the ratio of the gradients that the terms send into v_hat, where they
enter the network (for the hidden state the main loss does not pass through it in a way that is cheap to measure).

`register()` adds a model group and the experiment `ac_bridge_2b_straighten`, NVIDIA's Bridge recipe
(cosmos_predict2.experiments.base.action) with this model. Overrides: model.config.straighten_lambda=0.05,
model.config.straighten_alpha=0.2, model.config.straighten_on=hidden model.config.straighten_block=8,
model.config.straighten_loss=distance, model.config.straighten_teacher=<uuid or .pt> model.config.straighten_kl=1.0.
"""

from __future__ import annotations

import os

import attrs
import torch
from cosmos_predict2._src.imaginaire.lazy_config import LazyCall as L
from cosmos_predict2._src.imaginaire.lazy_config import LazyDict
from cosmos_predict2._src.imaginaire.utils import log
from cosmos_predict2._src.predict2.action.models.action_conditioned_video2world_rectified_flow_model import (
    ActionVideo2WorldModelRectifiedFlow,
    Video2WorldModelRectifiedFlowConfig,
)
from cosmos_predict2._src.predict2.conditioner import Text2WorldCondition
from cosmos_predict2.experiments.base.action import ac_reason_embeddings_rectified_flow_2b_256_320 as BRIDGE_RECIPE
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from cosmos_latents.curvature import (
    TOKEN_MODES,
    curvature_loss,
    curvature_stats,
    latent_tokens,
    mean_turn_angle,
    one_step_x0,
)
from cosmos_latents.planhead import PlanHead, distance_alignment, integrate_actions, latent_positions

MODEL_GROUP = "action_conditioned_straighten_fsdp_rectified_flow"
EXPERIMENT = "ac_bridge_2b_straighten"
STRAIGHTEN_ON = ("x0_hat", "hidden")
LOSSES = ("curvature", "distance")
KL_ON = ("same", "output", "hidden")


@attrs.define(slots=False)
class StraightenConfig(Video2WorldModelRectifiedFlowConfig):
    straighten_lambda: float = 0.0  # weight of the term; 0 trains the baseline and only logs the angles
    straighten_alpha: float = 0.0  # in (0, 1): total = (1 - alpha) main + alpha term instead, lambda unused
    straighten_on: str = "x0_hat"  # x0_hat: the one-step prediction of the clean latent; hidden: a block's tokens
    straighten_block: int = 8  # hidden: the block whose output tokens the term reads, 1-based
    straighten_tokens: str = "patch"  # x0_hat: a path per 2x2 patch (the DiT token grid), per frame, or per pixel
    straighten_patch: int = 2
    straighten_sigma_max: float = 1.0  # clips noised above this level get weight 0 in the term
    straighten_eps: float = 1e-6  # a pair of steps counts when both are longer than this
    straighten_log_every: int = 100
    straighten_loss: str = "curvature"  # curvature (losses A, B) or distance (loss C: a head on the tokens)
    straighten_head_dim: int = 128  # distance: values per latent frame the head gives
    straighten_head_width: int = 64  # distance: values per token inside the head
    straighten_head_grid: tuple[int, int] = (16, 20)  # distance: tokens per frame as (rows, columns); 256x320 input
    straighten_head_in: int = 0  # distance: values per token the head reads; 0: from the place (64, or the net width)
    straighten_teacher: str = ""  # KL: weights of the frozen reference (.pt, or a checkpoint uuid / hf:// uri); "" off
    straighten_kl: float = 0.0  # KL: beta, the weight of the kl term in the total
    straighten_kl_on: str = "same"  # KL: same (where the term reads), output or hidden

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        assert self.straighten_on in STRAIGHTEN_ON, f"straighten_on must be one of {STRAIGHTEN_ON}"
        assert self.straighten_tokens in TOKEN_MODES, f"straighten_tokens must be one of {TOKEN_MODES}"
        assert self.straighten_loss in LOSSES, f"straighten_loss must be one of {LOSSES}"
        assert self.straighten_kl_on in KL_ON, f"straighten_kl_on must be one of {KL_ON}"
        assert self.straighten_lambda >= 0
        assert 0 <= self.straighten_alpha < 1, "straighten_alpha must be 0 (off) or in (0, 1)"
        assert self.straighten_block >= 1
        assert self.straighten_kl >= 0
        assert not (self.straighten_kl > 0 and not self.straighten_teacher), "straighten_kl needs straighten_teacher"
        assert self.straighten_head_dim > 0 and self.straighten_head_width > 0 and self.straighten_head_in >= 0


def term_weights(cfg) -> tuple[float, float]:
    """(weight of the main loss, weight of the term) in the total. `cfg` is the model's config, which Hydra hands
    over as a DictConfig, not as a StraightenConfig, so this is not a method."""
    alpha = float(cfg.straighten_alpha)
    if alpha > 0:
        return 1.0 - alpha, alpha
    return 1.0, float(cfg.straighten_lambda)


def kl_place(cfg) -> str:
    """Where the kl term is read: output or hidden."""
    on = str(cfg.straighten_kl_on)
    if on != "same":
        return on
    return "output" if str(cfg.straighten_on) == "x0_hat" else "hidden"


def kl_active(cfg) -> bool:
    return float(cfg.straighten_kl) > 0 and bool(cfg.straighten_teacher)


def relative_difference(
    student: torch.Tensor, teacher: torch.Tensor, eps: float = 1e-12
) -> tuple[torch.Tensor, torch.Tensor]:
    """(mean squared difference divided by the teacher's mean square, the mean squared difference), in float32."""
    s, t = student.float(), teacher.float()
    raw = ((s - t) ** 2).mean()
    return raw / (t * t).mean().clamp_min(eps), raw


def net_weights(state_dict: dict) -> dict:
    """The DiT's weights out of a consolidated checkpoint: the keys under `net.` (how NVIDIA's EMA .pt files and
    scripts/convert_distcp_to_pt.py store them), else under `net_ema.`, else the dict as it is."""
    for prefix in ("net.", "net_ema."):
        sub = {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}
        if sub:
            return sub
    return dict(state_dict)


def resolve_weights(spec: str) -> str:
    """Local .pt file of a weights spec: a path, or a checkpoint of NVIDIA's registry (uuid or hf:// uri, cached in
    $HF_HOME by setup/jupiter_03_download.sh); a folder with model_ema_bf16.pt (jobs/jupiter_eval.sbatch) works too."""
    path = spec
    if not os.path.exists(path):
        import cosmos_predict2.config  # noqa: F401  (registers NVIDIA's checkpoints)
        from cosmos_predict2._src.imaginaire.utils.checkpoint_db import download_checkpoint

        path = download_checkpoint(spec)
    if os.path.isdir(path):
        path = os.path.join(path, "model_ema_bf16.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no weights file for {spec!r} ({path})")
    return path


def load_net_weights(net: torch.nn.Module, path: str) -> None:
    """Load a consolidated .pt into a bare net, strictly up to TransformerEngine's `_extra_state` entries."""
    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:  # a file with objects next to the tensors
        state = torch.load(path, map_location="cpu", weights_only=False)
    state = {k: v for k, v in net_weights(state).items() if not k.endswith("_extra_state")}
    result = net.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if not k.endswith("_extra_state")]
    assert not missing and not result.unexpected_keys, (
        f"{path} does not hold this net's weights: missing {missing[:5]}, unexpected {result.unexpected_keys[:5]}"
    )


def build_reference_net(
    config, spec: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16
) -> torch.nn.Module:
    """A frozen, unsharded copy of the net described by `config.net` with the weights of `spec`, in eval mode."""
    from cosmos_predict2._src.imaginaire.lazy_config import instantiate as lazy_instantiate

    with torch.device("meta"):
        net = lazy_instantiate(config.net)
    net.to_empty(device=device)
    net.init_weights()  # as NVIDIA's build_net: buffers made at construction are empty after to_empty
    load_net_weights(net, resolve_weights(spec))
    net.to(dtype=dtype)
    net.eval()
    net.requires_grad_(False)
    return net


class StraightenedActionModel(ActionVideo2WorldModelRectifiedFlow):
    """NVIDIA's action-conditioned rectified-flow model plus a term on x0_hat or on a block's tokens, and the kl term
    to a frozen reference."""

    _hidden: torch.Tensor | None = None  # the tokens leaving block k in the last `denoise` call, [B, T*H*W, D]
    _teacher_out: torch.Tensor | None = None  # the teacher's velocity on the same call, float32 [B, C, T, H, W]
    _teacher_hidden: torch.Tensor | None = None  # the teacher's tokens leaving block k, float32
    _kl_wanted: bool = False  # training_step asks `denoise` for the teacher's pass

    # ---- the head of the distance term, inside the net ----

    def head_in(self) -> int:
        cfg = self.config
        if int(cfg.straighten_head_in) > 0:
            return int(cfg.straighten_head_in)
        if cfg.straighten_on == "hidden":
            return int(cfg.net.model_channels)
        return int(cfg.net.in_channels) * int(cfg.straighten_patch) ** 2

    def make_head(self, device) -> PlanHead:
        cfg = self.config
        return PlanHead(
            self.head_in(),
            tuple(int(v) for v in cfg.straighten_head_grid),
            dim=int(cfg.straighten_head_dim),
            width=int(cfg.straighten_head_width),
            action_dim=0,
        ).to(device)

    def build_net(self, keep_on_cpu: bool = False):
        """NVIDIA's `build_net`, with `plan_head` attached to the net before FSDP when the term is the distance
        alignment. The head is created initialised on the device (the net's `init_weights` knows only NVIDIA's
        modules); rank 0's copy reaches the other ranks with the broadcast that follows in either loading path. The
        head is sharded as a unit of its own before the net's own `fully_shard` wraps the blocks and the root, so
        that calling it outside the net's forward gathers its weights."""
        if self.config.straighten_loss != "distance":
            return super().build_net(keep_on_cpu)
        from cosmos_predict2._src.imaginaire.lazy_config import instantiate as lazy_instantiate
        from cosmos_predict2._src.imaginaire.utils import misc
        from cosmos_predict2._src.imaginaire.utils.count_params import count_params
        from cosmos_predict2._src.predict2.utils.dtensor_helper import broadcast_dtensor_model_states
        from torch.distributed._composable.fsdp import fully_shard
        from torch.distributed._tensor.api import DTensor

        config = self.config
        assert not getattr(config, "use_lora", False), "the distance term is not combined with LoRA"
        with misc.timer("Creating PyTorch model"):
            with torch.device("meta"):
                net = lazy_instantiate(config.net)
            self._param_count = count_params(net, verbose=False)
            device = "cpu" if keep_on_cpu else "cuda"
            with misc.timer(f"meta to {device}"):
                net.to_empty(device=device)
                net.init_weights()
            attach_head(net, self.make_head(device))
            if not keep_on_cpu and self.fsdp_device_mesh:
                net.fully_shard(mesh=self.fsdp_device_mesh)
                net = fully_shard(net, mesh=self.fsdp_device_mesh, reshard_after_forward=True)
                broadcast_dtensor_model_states(net, self.fsdp_device_mesh)
                for name, param in net.named_parameters():
                    assert isinstance(param, DTensor), f"param should be DTensor, {name} got {type(param)}"
        if int(os.environ.get("COSMOS_PREDICT2_OFFLOAD_DIT", "0")) > 0:
            net.cpu()
        return net

    # ---- the teacher ----

    def teacher(self) -> torch.nn.Module:
        """The frozen reference net, built on first use; kept out of the module tree on purpose."""
        net = self.__dict__.get("_teacher_net")
        if net is None:
            net = build_reference_net(self.config, str(self.config.straighten_teacher), dtype=self.precision)
            self.__dict__["_teacher_net"] = net
            log.info(f"straighten: teacher loaded from {self.config.straighten_teacher}")
        return net

    def needs_hidden(self) -> bool:
        cfg = self.config
        return cfg.straighten_on == "hidden" or (self._kl_wanted and kl_place(cfg) == "hidden")

    def denoise(
        self,
        noise: torch.Tensor,
        xt_B_C_T_H_W: torch.Tensor,
        timesteps_B_T: torch.Tensor,
        condition: Text2WorldCondition,
    ) -> torch.Tensor:
        """NVIDIA's `denoise` of the action model, with the tokens leaving block `straighten_block` kept in
        `self._hidden` when a term reads the hidden state, and the teacher run on the same input when the kl term is
        active. The body follows NVIDIA's line by line (action_conditioned_video2world_rectified_flow_model.py); only
        the net calls differ."""
        want_hidden = self.needs_hidden()
        if not want_hidden and not self._kl_wanted:
            return super().denoise(noise, xt_B_C_T_H_W, timesteps_B_T, condition)
        k = int(self.config.straighten_block)
        assert 1 <= k <= len(self.net.blocks), f"straighten_block {k} is not within 1 to {len(self.net.blocks)}"

        if condition.is_video:
            condition_state_in_B_C_T_H_W = condition.gt_frames.type_as(xt_B_C_T_H_W)
            if not condition.use_video_condition:
                condition_state_in_B_C_T_H_W = condition_state_in_B_C_T_H_W * 0
            _, C, _, _, _ = xt_B_C_T_H_W.shape
            condition_video_mask = condition.condition_video_input_mask_B_C_T_H_W.repeat(1, C, 1, 1, 1).type_as(
                xt_B_C_T_H_W
            )
            xt_B_C_T_H_W = condition_state_in_B_C_T_H_W * condition_video_mask + xt_B_C_T_H_W * (
                1 - condition_video_mask
            )

        kwargs = dict(x_B_C_T_H_W=xt_B_C_T_H_W.to(**self.tensor_kwargs), timesteps_B_T=timesteps_B_T)
        kwargs.update(condition.to_dict())
        if want_hidden:
            net_output_B_C_T_H_W, hidden = self.net(intermediate_feature_ids=[k - 1], **kwargs)  # blocks from 0
            self._hidden = hidden[0]
        else:
            net_output_B_C_T_H_W = self.net(**kwargs)
        net_output_B_C_T_H_W = net_output_B_C_T_H_W.float()

        if self._kl_wanted:
            with torch.no_grad():
                teacher = self.teacher()
                if kl_place(self.config) == "hidden":
                    t_out, t_hidden = teacher(intermediate_feature_ids=[k - 1], **kwargs)
                    self._teacher_hidden = t_hidden[0].float()
                else:
                    t_out = teacher(**kwargs)
                self._teacher_out = t_out.float()

        if condition.is_video and self.config.denoise_replace_gt_frames:
            gt_frames_x0 = condition.gt_frames.type_as(net_output_B_C_T_H_W)
            gt_frames_velocity = noise - gt_frames_x0
            net_output_B_C_T_H_W = gt_frames_velocity * condition_video_mask + net_output_B_C_T_H_W * (
                1 - condition_video_mask
            )
        return net_output_B_C_T_H_W

    # ---- the training step ----

    def training_step(
        self, data_batch: dict[str, torch.Tensor], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        cfg = self.config
        self._hidden = self._teacher_out = self._teacher_hidden = None
        self._kl_wanted = kl_active(cfg)
        try:
            output_batch, loss = super().training_step(data_batch, iteration)
        finally:
            self._kl_wanted = False
        xt = output_batch["xt"]
        if self.is_image_batch(data_batch) or xt.shape[2] < 3:
            self._hidden = self._teacher_out = self._teacher_hidden = None
            return output_batch, loss  # a path needs three latent frames to turn

        vt_pred = output_batch["model_pred"]  # [B, C, T, H, W], float32, frame 0 holds the true velocity
        sigma = output_batch["sigma"].float().view(-1)  # [B], one noise level per clip
        x0_hat = one_step_x0(xt, vt_pred, sigma)
        weight = (sigma <= cfg.straighten_sigma_max).float()
        hidden = self._hidden
        if cfg.straighten_on == "hidden":
            assert hidden is not None, "denoise did not keep the hidden state"
            b, n, d = hidden.shape
            frames = xt.shape[2]  # the net keeps one token row per latent frame (temporal patch size 1)
            z = hidden.view(b, frames, n // frames, d)  # [B, T, tokens per frame, D]
        else:
            z = latent_tokens(x0_hat, cfg.straighten_tokens, cfg.straighten_patch)
        curv, cos, w = curvature_loss(z, cfg.straighten_eps, weight)
        term = self.distance_term(z, data_batch["action"], weight) if cfg.straighten_loss == "distance" else curv
        w_main, w_term = term_weights(cfg)
        total = w_main * loss + w_term * term

        kl = kl_raw = None
        if kl_active(cfg):
            if kl_place(cfg) == "hidden":
                assert hidden is not None and self._teacher_hidden is not None, "no hidden states for the kl term"
                kl, kl_raw = relative_difference(hidden, self._teacher_hidden)
            else:
                assert self._teacher_out is not None, "denoise did not run the teacher"
                kl, kl_raw = relative_difference(vt_pred[:, :, 1:], self._teacher_out[:, :, 1:])
            total = total + float(cfg.straighten_kl) * kl
            output_batch["kl_loss"] = kl.detach()
        self._hidden = self._teacher_out = self._teacher_hidden = None

        output_batch["curv_loss"] = curv.detach()
        output_batch["term_loss"] = term.detach()
        output_batch["main_loss"] = loss.detach()
        if cfg.straighten_log_every > 0 and (iteration == 1 or iteration % cfg.straighten_log_every == 0):
            self._log_straightening(
                iteration, loss, term, kl, kl_raw, cos, w, z, vt_pred, x0_hat, output_batch["x0"], sigma, weight
            )
        return output_batch, total

    def distance_term(self, z: torch.Tensor, actions: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Loss C's distance alignment of the head's readout of the tokens z [B, T, N, C] with the gripper positions
        that the batch's actions [B, K, 7] describe; clips of weight 0 are left out."""
        head = self.net.plan_head
        b, t, n, _ = z.shape
        grid = tuple(head.grid)
        assert n == grid[0] * grid[1], f"{n} tokens per frame do not fill the head's grid {grid}"
        s = head(z.to(next(head.parameters()).dtype)).float()
        pos = latent_positions(integrate_actions(actions.to(z.device)), t).to(s.device)
        valid = (weight > 0)[:, None].expand(b, t)
        return distance_alignment(s, pos, valid)

    @staticmethod
    def _output_grad_norm(value: torch.Tensor, vt_pred: torch.Tensor) -> float:
        """Norm of d value / d v_hat. Only the few ops between v_hat and the loss are traversed, the graph is kept."""
        if not vt_pred.requires_grad or not value.requires_grad:
            return float("nan")
        (g,) = torch.autograd.grad(value, vt_pred, retain_graph=True, allow_unused=True)
        return float("nan") if g is None else float(g.norm())

    def _log_straightening(self, iteration, loss, term, kl, kl_raw, cos, w, z, vt_pred, x0_hat, x0, sigma, weight):
        cfg = self.config
        stats = curvature_stats(cos, w)
        w_main, w_term = term_weights(cfg)
        name = "dist" if cfg.straighten_loss == "distance" else "curv"
        main_term, loss_term = w_main * loss, w_term * term
        kl_term = float(cfg.straighten_kl) * kl if kl is not None else None
        on_output = cfg.straighten_on != "hidden" and cfg.straighten_loss == "curvature"
        where = f"block {cfg.straighten_block}" if cfg.straighten_on == "hidden" else f"x0_hat {cfg.straighten_tokens}"
        ratios = []
        if on_output or (kl is not None and kl_place(cfg) == "output"):
            g_main = self._output_grad_norm(main_term, vt_pred)
            if on_output:
                g_term = self._output_grad_norm(loss_term, vt_pred) if w_term > 0 else 0.0
                ratios.append(f"{name}/main {g_term / g_main if g_main == g_main and g_main else float('nan'):.3f}")
            if kl is not None and kl_place(cfg) == "output":
                g_kl = self._output_grad_norm(kl_term, vt_pred)
                ratios.append(f"kl/main {g_kl / g_main if g_main == g_main and g_main else float('nan'):.3f}")
        ratio_text = "grad into v_hat: " + (", ".join(ratios) if ratios else "n/a for the hidden state")
        if cfg.straighten_alpha > 0:
            terms = (
                f"main {float(loss):.4f} x (1 - alpha) {w_main:g} = {float(main_term):.4f}"
                f" | {name} {float(term):.4f} x alpha {w_term:g} = {float(loss_term):.4f}"
            )
        else:
            terms = f"main {float(loss):.4f} | {name} {float(term):.4f} x lambda {w_term:g} = {float(loss_term):.4f}"
        if kl is not None:
            terms += (
                f" | kl {float(kl):.5f} (raw {float(kl_raw):.3e}, {kl_place(cfg)}) x beta {float(cfg.straighten_kl):g}"
                f" = {float(kl_term):.5f}"
            )
        with torch.no_grad():
            x0 = x0.float()
            # the whole frame as one point: all tokens of a frame flattened
            _, cos_frame, w_frame = curvature_loss(z.detach().flatten(2).unsqueeze(2), cfg.straighten_eps, weight)
            frame_read = curvature_stats(cos_frame, w_frame).mean_angle
            hat_patch = mean_turn_angle(x0_hat, "patch", 2, cfg.straighten_eps)
            hat_frame = mean_turn_angle(x0_hat, "frame", eps=cfg.straighten_eps)
            ref_patch = mean_turn_angle(x0, "patch", 2, cfg.straighten_eps)
            ref_frame = mean_turn_angle(x0, "frame", eps=cfg.straighten_eps)
            mean_sigma = float(sigma.mean())
            used = float(weight.mean())
        log.info(
            f"{iteration} : straighten | {terms} | {ratio_text}"
            f" | angle {where} token {stats.mean_angle:.1f} frame {frame_read:.1f}"
            f" | angle x0_hat patch {hat_patch:.1f} frame {hat_frame:.1f}"
            f" | angle x0 patch {ref_patch:.1f} frame {ref_frame:.1f}"
            f" | pairs counted {stats.valid_fraction:.3f} | mean sigma {mean_sigma:.3f} | clips used {used:.2f}"
        )


def attach_head(net: torch.nn.Module, head: PlanHead) -> None:
    """Make `head` the net's `plan_head`, and have the net's own `fully_shard` shard it as a unit first."""
    net.plan_head = head
    original = net.fully_shard

    def fully_shard_with_head(mesh, **kwargs):
        from torch.distributed._composable.fsdp import fully_shard

        fully_shard(net.plan_head, mesh=mesh, reshard_after_forward=True, **kwargs)
        return original(mesh, **kwargs)

    net.fully_shard = fully_shard_with_head


def register() -> None:
    """Register the model group and the experiment with Hydra's ConfigStore. Call before the config is composed."""
    cs = ConfigStore.instance()
    cs.store(
        group="model",
        package="_global_",
        name=MODEL_GROUP,
        node=dict(
            trainer=dict(distributed_parallelism="fsdp"),
            model=L(StraightenedActionModel)(
                config=StraightenConfig(fsdp_shard_size=8, state_t=24),  # as NVIDIA's group; the recipe sets the rest
                _recursive_=False,
            ),
        ),
    )
    node = OmegaConf.to_container(BRIDGE_RECIPE, resolve=False)
    node["defaults"] = [
        {"override /model": MODEL_GROUP} if isinstance(d, dict) and "override /model" in d else d
        for d in node["defaults"]
    ]
    assert {"override /model": MODEL_GROUP} in node["defaults"], "the Bridge recipe no longer overrides /model"
    node["job"]["name"] = "2b_bridge_straighten"
    node["model"]["config"].update(straighten_lambda=0.01, straighten_on="x0_hat", straighten_tokens="patch")
    cs.store(
        group="experiment", package="_global_", name=EXPERIMENT, node=LazyDict(node, flags={"allow_objects": True})
    )


register()
