"""Bridge post-training with a curvature loss on the denoiser's one-step prediction of the clean latent.

NVIDIA's training step (Text2WorldModelRectifiedFlow.training_step) draws one noise level sigma per clip, noises the
clean latent x0 to x_sigma = (1 - sigma) x0 + sigma eps, runs the DiT once and gets the velocity v_hat, and the main
loss is the squared error against v = eps - x0. From the same pass, x0_hat = x_sigma - sigma v_hat is the denoiser's
estimate of the clean latent (the sampler at inference is a chain of such estimates). This model adds

    loss = main loss + lambda * curvature loss of x0_hat   (cosmos_latents.curvature, the paper's per-token form)

with no extra network pass. Frame 0 of x0_hat is the real conditioning frame, because `denoise` puts the true velocity
on that frame. The weights, the optimizer, the checkpoints and the evaluation are the same as the baseline's; a run
with lambda = 0 is the baseline, with the angles logged.

Every `straighten_log_every` steps rank 0 logs, for its own batch: the two loss terms, the ratio of the gradients that
the two losses send into v_hat (the output of the DiT, where both enter the network), the mean turn angle of x0_hat
per token and per whole frame, and the same angles of the real x0 for reference.

`register()` adds a model group and the experiment `ac_bridge_2b_straighten`, NVIDIA's Bridge recipe
(cosmos_predict2.experiments.base.action) with this model. Overrides: model.config.straighten_lambda=0.05 and so on.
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
STRAIGHTEN_ON = ("x0_hat",)


@attrs.define(slots=False)
class StraightenConfig(Video2WorldModelRectifiedFlowConfig):
    straighten_lambda: float = 0.0  # weight of the curvature loss; 0 trains the baseline and only logs the angles
    straighten_on: str = "x0_hat"  # where the loss reads: the one-step prediction of the clean latent
    straighten_tokens: str = "patch"  # a path per 2x2 patch (the DiT token grid), per whole frame, or per pixel
    straighten_patch: int = 2
    straighten_sigma_max: float = 1.0  # clips noised above this level get weight 0 in the curvature loss
    straighten_eps: float = 1e-6  # a pair of steps counts when both are longer than this
    straighten_log_every: int = 100

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        assert self.straighten_on in STRAIGHTEN_ON, f"straighten_on must be one of {STRAIGHTEN_ON}"
        assert self.straighten_tokens in TOKEN_MODES, f"straighten_tokens must be one of {TOKEN_MODES}"
        assert self.straighten_lambda >= 0


class StraightenedActionModel(ActionVideo2WorldModelRectifiedFlow):
    """NVIDIA's action-conditioned rectified-flow model plus the curvature loss on x0_hat."""

    def training_step(
        self, data_batch: dict[str, torch.Tensor], iteration: int
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        output_batch, loss = super().training_step(data_batch, iteration)
        cfg = self.config
        xt = output_batch["xt"]
        if self.is_image_batch(data_batch) or xt.shape[2] < 3:
            return output_batch, loss  # a path needs three latent frames to turn

        vt_pred = output_batch["model_pred"]  # [B, C, T, H, W], float32, frame 0 holds the true velocity
        sigma = output_batch["sigma"].float().view(-1)  # [B], one noise level per clip
        x0_hat = one_step_x0(xt, vt_pred, sigma)
        weight = (sigma <= cfg.straighten_sigma_max).float()
        z = latent_tokens(x0_hat, cfg.straighten_tokens, cfg.straighten_patch)
        curv, cos, w = curvature_loss(z, cfg.straighten_eps, weight)
        total = loss + cfg.straighten_lambda * curv

        output_batch["curv_loss"] = curv.detach()
        output_batch["main_loss"] = loss.detach()
        if cfg.straighten_log_every > 0 and (iteration == 1 or iteration % cfg.straighten_log_every == 0):
            self._log_straightening(iteration, loss, curv, cos, w, vt_pred, x0_hat, output_batch["x0"], sigma, weight)
        return output_batch, total

    @staticmethod
    def _output_grad_norm(value: torch.Tensor, vt_pred: torch.Tensor) -> float:
        """Norm of d value / d v_hat. Only the few ops between v_hat and the loss are traversed, the graph is kept."""
        if not vt_pred.requires_grad:
            return float("nan")
        (g,) = torch.autograd.grad(value, vt_pred, retain_graph=True, allow_unused=True)
        return float("nan") if g is None else float(g.norm())

    def _log_straightening(self, iteration, loss, curv, cos, w, vt_pred, x0_hat, x0, sigma, weight) -> None:
        cfg = self.config
        stats = curvature_stats(cos, w)
        scaled = cfg.straighten_lambda * curv
        g_curv = self._output_grad_norm(scaled, vt_pred) if cfg.straighten_lambda > 0 else 0.0
        g_main = self._output_grad_norm(loss, vt_pred)
        ratio = g_curv / g_main if g_main and g_main == g_main else float("nan")
        with torch.no_grad():
            x0 = x0.float()
            frame_hat = mean_turn_angle(x0_hat, "frame", eps=cfg.straighten_eps)
            tokens_ref = mean_turn_angle(x0, cfg.straighten_tokens, cfg.straighten_patch, cfg.straighten_eps)
            frame_ref = mean_turn_angle(x0, "frame", eps=cfg.straighten_eps)
            mean_sigma = float(sigma.mean())
            used = float(weight.mean())
            main_value, curv_value, scaled_value = float(loss), float(curv), float(scaled)
        log.info(
            f"{iteration} : straighten | main {main_value:.4f} | curv {curv_value:.4f}"
            f" x lambda {cfg.straighten_lambda:g} = {scaled_value:.4f}"
            f" | grad into v_hat: curv/main {ratio:.3f} ({g_curv:.3e}/{g_main:.3e})"
            f" | angle x0_hat {cfg.straighten_tokens} {stats.mean_angle:.1f} frame {frame_hat:.1f}"
            f" | angle x0 {cfg.straighten_tokens} {tokens_ref:.1f} frame {frame_ref:.1f}"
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
