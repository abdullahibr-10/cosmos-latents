"""The straightening experiment composes on top of NVIDIA's Bridge recipe, the way `--dryrun` composes it in
jobs/jupiter_train.sbatch. Needs NVIDIA's repository on the Python path (the activated environment) and imports its
whole config code, so it runs only with CL_NVIDIA_TESTS=1:
    (source setup/activate.sh && cd "$PROJECT_DIR" && CL_NVIDIA_TESTS=1 python -m pytest -q tests/test_straighten.py)
"""

import os

import pytest

if not os.environ.get("CL_NVIDIA_TESTS"):
    pytest.skip("set CL_NVIDIA_TESTS=1 in NVIDIA's environment to compose the experiment", allow_module_level=True)
pytest.importorskip("cosmos_predict2")

OVERRIDES = ["~dataloader_train.dataloaders", "job.name=test", "trainer.max_iter=5"]


def compose(experiment, *extra):
    from cosmos_predict2._src.imaginaire.utils.config_helper import override
    from cosmos_predict2._src.predict2.action.configs.action_conditioned.config import make_config

    import cosmos_latents.straighten  # noqa: F401  registers the experiment, as cosmos_latents.train does

    return override(make_config(), ["--", f"experiment={experiment}", *OVERRIDES, *extra])


def target_name(target):
    return target if isinstance(target, str) else f"{target.__module__}.{target.__qualname__}"


def test_straighten_experiment_is_the_recipe_with_our_model():
    from cosmos_latents import straighten

    recipe = compose("ac_reason_embeddings_rectified_flow_2b_256_320")
    ours = compose(straighten.EXPERIMENT, "model.config.straighten_lambda=0.05")

    assert target_name(ours.model["_target_"]) == "cosmos_latents.straighten.StraightenedActionModel"
    assert ours.model.config.straighten_lambda == 0.05
    assert ours.model.config.straighten_on == "x0_hat"
    assert ours.model.config.straighten_tokens == "patch"
    # the recipe's own settings survive the model swap
    for key in ["min_num_conditional_frames", "max_num_conditional_frames", "state_t", "fsdp_shard_size"]:
        assert ours.model.config[key] == recipe.model.config[key], key
    assert ours.model.config.net.action_dim == recipe.model.config.net.action_dim == 7
    assert ours.model.config.net.temporal_compression_ratio == recipe.model.config.net.temporal_compression_ratio == 4
    assert ours.trainer.distributed_parallelism == recipe.trainer.distributed_parallelism == "fsdp"
    assert ours.optimizer.lr == recipe.optimizer.lr
    assert ours.checkpoint.load_path == recipe.checkpoint.load_path
    assert ours.checkpoint.save_iter == recipe.checkpoint.save_iter
    assert ours.dataloader_train.batch_size == recipe.dataloader_train.batch_size


def test_hidden_state_variant_composes():
    from cosmos_latents import straighten

    cfg = compose(straighten.EXPERIMENT, "model.config.straighten_on=hidden", "model.config.straighten_block=8")
    assert cfg.model.config.straighten_on == "hidden"
    assert cfg.model.config.straighten_block == 8


def test_convex_weighting_composes():
    from cosmos_latents import straighten

    cfg = compose(straighten.EXPERIMENT, "model.config.straighten_alpha=0.2")
    assert cfg.model.config.straighten_alpha == 0.2
    assert straighten.term_weights(cfg.model.config) == (0.8, 0.2)
    assert straighten.term_weights(compose(straighten.EXPERIMENT).model.config) == (1.0, 0.01)


def test_unknown_straighten_key_is_refused():
    from hydra.errors import ConfigCompositionException

    from cosmos_latents import straighten

    with pytest.raises(ConfigCompositionException):
        compose(straighten.EXPERIMENT, "model.config.straighten_typo=1")


def test_kl_and_distance_variants_compose():
    from cosmos_latents import straighten

    cfg = compose(
        straighten.EXPERIMENT,
        "model.config.straighten_on=hidden",
        "model.config.straighten_loss=distance",
        "model.config.straighten_alpha=0.3",
        "model.config.straighten_kl=2.5",
        "model.config.straighten_teacher=/tmp/teacher.pt",
    )
    assert cfg.model.config.straighten_loss == "distance"
    assert cfg.model.config.straighten_kl == 2.5
    assert cfg.model.config.straighten_teacher == "/tmp/teacher.pt"
    assert straighten.kl_active(cfg.model.config) and straighten.kl_place(cfg.model.config) == "hidden"
    assert tuple(cfg.model.config.straighten_head_grid) == (16, 20)
    assert int(cfg.model.config.net.model_channels) == 2048  # what the head reads on the hidden state
    teacher = ("model.config.straighten_teacher=/tmp/teacher.pt", "model.config.straighten_kl=1")
    out = compose(straighten.EXPERIMENT, *teacher)
    assert straighten.kl_place(out.model.config) == "output"
    assert not straighten.kl_active(compose(straighten.EXPERIMENT).model.config)
