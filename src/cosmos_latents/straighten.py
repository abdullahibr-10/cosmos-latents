"""Bridge post-training with a curvature loss on the denoiser: on its one-step prediction of the clean latent (A), or on
the hidden state after one of its blocks (B).

NVIDIA's training step (Text2WorldModelRectifiedFlow.training_step) draws one noise level sigma per clip, noises the
clean latent x0 to x_sigma = (1 - sigma) x0 + sigma eps, runs the DiT once and gets the velocity v_hat, and the main
loss is the squared error against v = eps - x0. This model adds lambda times the curvature loss of
cosmos_latents.curvature (the paper's per-token form) to it, read at one of two places of the same pass:

    straighten_on = x0_hat   x0_hat = x_sigma - sigma v_hat, the denoiser's estimate of the clean latent (the sampler
                             at inference is a chain of such estimates); a path per 2x2 patch of it, 64 values, 320 per
                             frame. Frame 0 is the real conditioning frame, because `denoise` puts the true velocity
                             on that frame. The main loss pins x0_hat to the real latents, so the two losses compete.
    straighten_on = hidden   the tokens leaving block `straighten_block` (1-based, as REPA counts its layer 8 of 28):
                             a path per token, 2048 values, 320 per frame, read through the net's own
                             `intermediate_feature_ids`. No loss says what these tokens should be, so the curvature
                             loss trains blocks 1 to k without a target to fight; blocks k+1 to 28 are untouched by it.

No extra network pass either way. The weights, the optimizer, the checkpoints and the evaluation are the same as the
baseline's; a run with lambda = 0 is the baseline, with the angles logged.

Two ways to weight the two terms: `total = main + straighten_lambda * curv` (the paper's form, the default), or with
`straighten_alpha` in (0, 1) the convex form of the weight ablation, `total = (1 - alpha) * main + alpha * curv`,
which is the first form with lambda = alpha / (1 - alpha) up to a factor on the whole loss (Adam does not see such a
factor). With alpha set, straighten_lambda is not used. wandb's `loss` is the total either way, `edm_loss` the main
loss alone.

Every `straighten_log_every` steps rank 0 logs, for its own batch: the two loss terms, the mean turn angle per token
and per whole frame of what the loss reads, the angles of x0_hat (always) and of the real x0 for reference, and for A
the ratio of the gradients that the two losses send into v_hat, where both enter the network (for B the main loss
does not pass through the hidden state in a way that is cheap to measure, so the log shows the loss values only).

`register()` adds a model group and the experiment `ac_bridge_2b_straighten`, NVIDIA's Bridge recipe
(cosmos_predict2.experiments.base.action) with this model. Overrides: model.config.straighten_lambda=0.05,
model.config.straighten_alpha=0.2, model.config.straighten_on=hidden model.config.straighten_block=8, and so on.
"""

from __future__ import annotations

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

MODEL_GROUP = "action_conditioned_straighten_fsdp_rectified_flow"
EXPERIMENT = "ac_bridge_2b_straighten"
STRAIGHTEN_ON = ("x0_hat", "hidden")


@attrs.define(slots=False)
class StraightenConfig(Video2WorldModelRectifiedFlowConfig):
    straighten_lambda: float = 0.0  # weight of the curvature loss; 0 trains the baseline and only logs the angles
    straighten_alpha: float = 0.0  # in (0, 1): total = (1 - alpha) main + alpha curv instead, lambda unused
    straighten_on: str = "x0_hat"  # x0_hat: the one-step prediction of the clean latent; hidden: a block's tokens
    straighten_block: int = 8  # hidden: the block whose output tokens the loss reads, 1-based
    straighten_tokens: str = "patch"  # x0_hat: a path per 2x2 patch (the DiT token grid), per frame, or per pixel
    straighten_patch: int = 2
    straighten_sigma_max: float = 1.0  # clips noised above this level get weight 0 in the curvature loss
    straighten_eps: float = 1e-6  # a pair of steps counts when both are longer than this
    straighten_log_every: int = 100

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        assert self.straighten_on in STRAIGHTEN_ON, f"straighten_on must be one of {STRAIGHTEN_ON}"
        assert self.straighten_tokens in TOKEN_MODES, f"straighten_tokens must be one of {TOKEN_MODES}"
        assert self.straighten_lambda >= 0
        assert 0 <= self.straighten_alpha < 1, "straighten_alpha must be 0 (off) or in (0, 1)"
        assert self.straighten_block >= 1


def term_weights(cfg) -> tuple[float, float]:
    """(weight of the main loss, weight of the curvature loss) in the total. `cfg` is the model's config, which
    Hydra hands over as a DictConfig, not as a StraightenConfig, so this is not a method."""
    alpha = float(cfg.straighten_alpha)
    if alpha > 0:
        return 1.0 - alpha, alpha
    return 1.0, float(cfg.straighten_lambda)


class StraightenedActionModel(ActionVideo2WorldModelRectifiedFlow):
    """NVIDIA's action-conditioned rectified-flow model plus the curvature loss on x0_hat or on a block's tokens."""

    _hidden: torch.Tensor | None = None  # the tokens leaving block k in the last `denoise` call, [B, T*H*W, D]

    def denoise(
        self,
        noise: torch.Tensor,
        xt_B_C_T_H_W: torch.Tensor,
        timesteps_B_T: torch.Tensor,
        condition: Text2WorldCondition,
    ) -> torch.Tensor:
        """NVIDIA's `denoise` of the action model, with the tokens leaving block `straighten_block` kept in
        `self._hidden` when the loss reads the hidden state. The body follows NVIDIA's line by line
        (action_conditioned_video2world_rectified_flow_model.py); only the net call asks for the block's output."""
        if self.config.straighten_on != "hidden":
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

        net_output_B_C_T_H_W, hidden = self.net(
            x_B_C_T_H_W=xt_B_C_T_H_W.to(**self.tensor_kwargs),
            timesteps_B_T=timesteps_B_T,
            intermediate_feature_ids=[k - 1],  # the net counts its blocks from 0
            **condition.to_dict(),
        )
        net_output_B_C_T_H_W = net_output_B_C_T_H_W.float()
        self._hidden = hidden[0]

        if condition.is_video and self.config.denoise_replace_gt_frames:
            gt_frames_x0 = condition.gt_frames.type_as(net_output_B_C_T_H_W)
            gt_frames_velocity = noise - gt_frames_x0
            net_output_B_C_T_H_W = gt_frames_velocity * condition_video_mask + net_output_B_C_T_H_W * (
                1 - condition_video_mask
            )
        return net_output_B_C_T_H_W

    def training_step(
        self, data_batch: dict[str, torch.Tensor], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        self._hidden = None
        output_batch, loss = super().training_step(data_batch, iteration)
        cfg = self.config
        xt = output_batch["xt"]
        if self.is_image_batch(data_batch) or xt.shape[2] < 3:
            return output_batch, loss  # a path needs three latent frames to turn

        vt_pred = output_batch["model_pred"]  # [B, C, T, H, W], float32, frame 0 holds the true velocity
        sigma = output_batch["sigma"].float().view(-1)  # [B], one noise level per clip
        x0_hat = one_step_x0(xt, vt_pred, sigma)
        weight = (sigma <= cfg.straighten_sigma_max).float()
        if cfg.straighten_on == "hidden":
            assert self._hidden is not None, "denoise did not keep the hidden state"
            b, n, d = self._hidden.shape
            frames = xt.shape[2]  # the net keeps one token row per latent frame (temporal patch size 1)
            z = self._hidden.view(b, frames, n // frames, d)  # [B, T, tokens per frame, D]
            self._hidden = None
        else:
            z = latent_tokens(x0_hat, cfg.straighten_tokens, cfg.straighten_patch)
        curv, cos, w = curvature_loss(z, cfg.straighten_eps, weight)
        w_main, w_curv = term_weights(cfg)
        total = w_main * loss + w_curv * curv

        output_batch["curv_loss"] = curv.detach()
        output_batch["main_loss"] = loss.detach()
        if cfg.straighten_log_every > 0 and (iteration == 1 or iteration % cfg.straighten_log_every == 0):
            self._log_straightening(
                iteration, loss, curv, cos, w, z, vt_pred, x0_hat, output_batch["x0"], sigma, weight
            )
        return output_batch, total

    @staticmethod
    def _output_grad_norm(value: torch.Tensor, vt_pred: torch.Tensor) -> float:
        """Norm of d value / d v_hat. Only the few ops between v_hat and the loss are traversed, the graph is kept."""
        if not vt_pred.requires_grad:
            return float("nan")
        (g,) = torch.autograd.grad(value, vt_pred, retain_graph=True, allow_unused=True)
        return float("nan") if g is None else float(g.norm())

    def _log_straightening(self, iteration, loss, curv, cos, w, z, vt_pred, x0_hat, x0, sigma, weight) -> None:
        cfg = self.config
        stats = curvature_stats(cos, w)
        w_main, w_curv = term_weights(cfg)
        main_term, curv_term = w_main * loss, w_curv * curv
        if cfg.straighten_on == "hidden":
            where, ratio_text = f"block {cfg.straighten_block}", "grad into v_hat: n/a for the hidden state"
        else:
            where = f"x0_hat {cfg.straighten_tokens}"
            g_curv = self._output_grad_norm(curv_term, vt_pred) if w_curv > 0 else 0.0
            g_main = self._output_grad_norm(main_term, vt_pred)
            ratio = g_curv / g_main if g_main and g_main == g_main else float("nan")
            ratio_text = f"grad into v_hat: curv/main {ratio:.3f} ({g_curv:.3e}/{g_main:.3e})"
        if cfg.straighten_alpha > 0:
            terms = (
                f"main {float(loss):.4f} x (1 - alpha) {w_main:g} = {float(main_term):.4f}"
                f" | curv {float(curv):.4f} x alpha {w_curv:g} = {float(curv_term):.4f}"
            )
        else:
            terms = f"main {float(loss):.4f} | curv {float(curv):.4f} x lambda {w_curv:g} = {float(curv_term):.4f}"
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
