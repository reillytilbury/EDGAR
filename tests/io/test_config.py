# ruff: noqa: F841

import pytest
from pathlib import Path
import shutil
from edgar.io.config import Config, LLMsConfig, RetryConfig, ScoringConfig, RunConfig
import yaml
from pydantic import ValidationError
from edgar.io.task_spec import TaskSpec
import jax


def _llms_kwargs(**overrides):
    """Minimal valid LLMsConfig kwargs, with optional overrides."""
    kwargs = dict(
        num_parents=2,
        retry=RetryConfig(),
        default_provider="google",
        log_raw_llm_response=False,
        max_lines=50,
        swear_words=[],
        max_tokens=10000,
        idea_probability=0.0,
    )
    kwargs.update(overrides)
    return kwargs


def test_provider_default_fills_gemini_presets():
    """With no explicit models and default provider, roles resolve to Gemini presets."""
    cfg = LLMsConfig(**_llms_kwargs())
    assert cfg.default_provider == "google"
    assert cfg.model_llm == "gemini-2.5-flash"
    assert cfg.param_est_llm == "gemini-2.5-flash"
    assert cfg.jax_model_translator_llm == "gemini-2.5-flash-lite"


def test_provider_anthropic_fills_claude_presets():
    """provider: anthropic resolves all unset roles to Claude presets."""
    cfg = LLMsConfig(**_llms_kwargs(default_provider="anthropic"))
    assert cfg.model_llm == "claude-sonnet-4-5"
    assert cfg.param_est_llm == "claude-sonnet-4-5"
    assert cfg.jax_model_translator_llm == "claude-haiku-4-5"


def test_explicit_model_override_survives_provider():
    """An explicitly-set role wins over the provider preset; unset roles still fill."""
    cfg = LLMsConfig(
        **_llms_kwargs(default_provider="anthropic", model_llm="gemini-2.5-pro")
    )
    assert cfg.model_llm == "gemini-2.5-pro"
    assert cfg.param_est_llm == "claude-sonnet-4-5"


def test_legacy_param_est_temperature_is_ignored():
    """Old user configs remain loadable but do not expose the removed setting."""
    cfg = LLMsConfig(**_llms_kwargs(param_est_temperature=1.0))
    assert "param_est_temperature" not in cfg.model_dump()
    assert not hasattr(cfg, "param_est_temperature")


try:
    gpu_available = len(jax.devices("gpu")) > 0
except Exception:
    gpu_available = False
try:
    tpu_available = len(jax.devices("tpu")) > 0
except Exception:
    tpu_available = False

available_backends = []
if gpu_available:
    available_backends.append("gpu")
if tpu_available:
    available_backends.append("tpu")
available_backends.append("cpu")


@pytest.mark.parametrize("backend", available_backends)
def test_scoring_jax_backend_accepts_available_backends(backend):
    base = dict(
        param_penalty_weight=0.0,
        loss_kwargs={},
        timeout_s=1.0,
        banned_strings=[],
        n_param_ests=1,
        gradient_descent={"max_iter": 1, "learning_rate": 0.1},
    )
    assert ScoringConfig(**base, jax_backend=backend).jax_backend == backend


def test_scoring_jax_device_rejects_unknown_platform():
    with pytest.raises(ValidationError):
        ScoringConfig(
            param_penalty_weight=0.0,
            loss_kwargs={},
            timeout_s=1.0,
            banned_strings=[],
            n_param_ests=1,
            jax_backend="foo",
            gradient_descent={"max_iter": 1, "learning_rate": 0.1},
        )


def test_scoring_jax_device_accepts_default_none():
    base = dict(
        param_penalty_weight=0.0,
        loss_kwargs={},
        timeout_s=1.0,
        banned_strings=[],
        n_param_ests=1,
        gradient_descent={"max_iter": 1, "learning_rate": 0.1},
    )
    assert ScoringConfig(**base, jax_backend=None).jax_backend is None


@pytest.mark.parametrize("workers", [0, -1])
def test_scoring_max_workers_must_be_positive(workers):
    base = dict(
        param_penalty_weight=0.0,
        loss_kwargs={},
        timeout_s=1.0,
        banned_strings=[],
        n_param_ests=1,
        gradient_descent={"max_iter": 1, "learning_rate": 0.1},
    )
    with pytest.raises(ValidationError):
        ScoringConfig(**base, max_workers=workers)


def test_scoring_max_workers_defaults_to_automatic():
    base = dict(
        param_penalty_weight=0.0,
        loss_kwargs={},
        timeout_s=1.0,
        banned_strings=[],
        n_param_ests=1,
        gradient_descent={"max_iter": 1, "learning_rate": 0.1},
    )
    assert ScoringConfig(**base).max_workers is None


def test_scoring_optimizer_config_tracks_selected_optimizer():
    base = dict(
        param_penalty_weight=0.0,
        loss_kwargs={},
        timeout_s=1.0,
        banned_strings=[],
        n_param_ests=1,
        gradient_descent={"max_iter": 1, "learning_rate": 0.1},
        scipy_minimize={"method": "Powell"},
    )
    config = ScoringConfig(**base)
    assert config.optimizer_config is config.gradient_descent

    config.optimizer = "scipy"
    assert config.optimizer_config is config.scipy_minimize
    assert config.model_dump()["optimizer_config"] == {
        "method": "Powell",
        "tol": None,
        "bounds": None,
        "options": {},
    }


@pytest.mark.parametrize(
    ("optimizer", "missing_field"),
    [("adam", "gradient_descent"), ("scipy", "scipy_minimize")],
)
def test_scoring_optimizer_config_requires_selected_config(optimizer, missing_field):
    with pytest.raises(ValidationError, match=missing_field):
        ScoringConfig(
            param_penalty_weight=0.0,
            loss_kwargs={},
            timeout_s=1.0,
            banned_strings=[],
            n_param_ests=1,
            optimizer=optimizer,
        )


def test_scoring_optimizer_assignment_revalidates_selected_config():
    config = ScoringConfig(
        param_penalty_weight=0.0,
        loss_kwargs={},
        timeout_s=1.0,
        banned_strings=[],
        n_param_ests=1,
        gradient_descent={"max_iter": 1, "learning_rate": 0.1},
    )
    with pytest.raises(ValidationError, match="scipy_minimize"):
        config.optimizer = "scipy"


def test_scoring_warns_when_both_optimizer_configs_are_set():
    with pytest.warns(
        UserWarning,
        match=r"Both scoring\.gradient_descent and scoring\.scipy_minimize are configured",
    ):
        ScoringConfig(
            param_penalty_weight=0.0,
            loss_kwargs={},
            timeout_s=1.0,
            banned_strings=[],
            n_param_ests=1,
            optimizer="adam",
            gradient_descent={"max_iter": 1, "learning_rate": 0.1},
            scipy_minimize={"method": "Powell"},
        )
    with pytest.warns(
        UserWarning,
        match=r"Both scoring\.gradient_descent and scoring\.scipy_minimize are configured",
    ):
        ScoringConfig(
            param_penalty_weight=0.0,
            loss_kwargs={},
            timeout_s=1.0,
            banned_strings=[],
            n_param_ests=1,
            optimizer="scipy",
            gradient_descent={"max_iter": 1, "learning_rate": 0.1},
            scipy_minimize={"method": "Powell"},
        )


def test_load_perfect_config():
    """
    Tests that a config with all fields specified loads correctly, and that all fields are correctly read from the config file.
    """
    config = Config.from_yaml(
        "tests/io/test_configs/perfect/config.yaml",
        default_path="tests/io/test_configs/perfect/default_config.yaml",
    )
    # All fields should be from perfect/config.yaml
    assert config.io.data_path == ""
    assert config.io.save_path == ""
    assert config.io.save_trajectories
    assert config.evolution.n_generations == 12
    assert config.evolution.n_islands == 8
    assert config.evolution.batch_size == 6
    assert config.evolution.critical_population_size == 12
    assert config.evolution.n_migrants == 2
    assert config.evolution.topology == [1, 2, 3, 4, 5, 6, 7, 0]
    assert config.evolution.exploit_point == 0.2
    assert config.evolution.dedup_loss_tol == 0.5
    assert config.llms.default_provider == "google"
    assert config.llms.num_parents == 2
    assert config.llms.idea_probability == 0.0
    assert config.llms.retry.max_retries == 3
    assert config.llms.retry.initial_delay == 1.0
    assert config.llms.retry.backoff_multiplier == 2.0
    assert config.llms.retry.max_delay == 60.0
    assert config.llms.retry.retryable_status_codes == [500, 503]
    assert config.llms.model_llm == 3 * ["gemini-2.5-flash"]
    assert config.llms.param_est_llm == "gemini-2.5-flash"
    assert config.llms.jax_model_translator_llm == "gemini-2.5-flash-lite"
    assert not config.llms.log_raw_llm_response
    assert config.llms.max_tokens == 10000
    assert config.llms.max_lines == 50
    assert config.llms.swear_words == [
        "lstsq",
        "scipy.optimize",
        "optimize.minimize",
        "curve_fit",
        "sklearn",
    ]
    assert config.scoring.n_param_ests == 1
    assert config.scoring.param_penalty_weight == 0.01
    assert config.scoring.loss_kwargs == {"perfect_config_value": True}
    assert config.scoring.timeout_s == 120.0
    assert config.scoring.jax_backend is None  # default
    assert config.scoring.banned_strings == ["config"]
    assert config.scoring.gradient_descent.max_iter == 1000
    assert config.scoring.gradient_descent.learning_rate == 0.01
    # All prompt fields should be from perfect/prompts.yaml
    assert config.prompts.model.base == "default_base1"
    assert config.prompts.model.explore == "default_explore1"
    assert config.prompts.model.exploit == "default_exploit1"
    assert config.prompts.model.code_guidelines == "default_code_guidelines1"
    assert config.prompts.model.docstring_guidelines == "default_docstring_guidelines1"
    assert config.prompts.model.image_analysis_instructions is None
    assert (
        config.prompts.model.parent_program_template
        == "default_program_detail_template1"
    )
    assert config.prompts.model.ideas == ["Idea 1", "Idea 2"]
    assert config.prompts.parameter_estimator.base == "default_param_est_base1"
    assert config.prompts.parameter_estimator.explore is None
    assert config.prompts.parameter_estimator.exploit is None
    assert (
        config.prompts.parameter_estimator.code_guidelines
        == "default_param_est_code_guidelines1"
    )
    assert (
        config.prompts.parameter_estimator.docstring_guidelines
        == "default_param_est_docstring_guidelines1"
    )
    assert config.prompts.parameter_estimator.image_analysis_instructions is None
    assert (
        config.prompts.parameter_estimator.parent_program_template
        == "default_param_est_program_detail_template1"
    )
    assert config.prompts.jax_translator_model.base == "default_jax_base1"
    assert config.prompts.jax_translator_model.explore is None
    assert config.prompts.jax_translator_model.exploit is None
    assert (
        config.prompts.jax_translator_model.code_guidelines
        == "default_jax_code_guidelines1"
    )
    assert (
        config.prompts.jax_translator_model.docstring_guidelines
        == "default_jax_docstring_guidelines1"
    )
    assert config.prompts.jax_translator_model.image_analysis_instructions is None
    assert (
        config.prompts.jax_translator_model.parent_program_template
        == "default_jax_program_detail_template1"
    )


def test_load_missing_field_config_perfect_default():
    """
    Tests that if a config is missing a field, the missing values are filled in from the default.
    """
    config = Config.from_yaml(
        "tests/io/test_configs/missing_field/config.yaml",
        default_path="tests/io/test_configs/perfect/default_config.yaml",
    )
    assert config.io.data_path == "a"
    assert config.io.save_path == "b"


def test_load_missing_field_config_missing_default():
    """
    Tests that if a config is missing a field, and the default is also missing the field, an error is raised.
    """
    with pytest.raises(ValidationError):
        config = Config.from_yaml(
            "tests/io/test_configs/missing_field/config.yaml",
            default_path="tests/io/test_configs/missing_field/default_config.yaml",
        )


def test_load_missing_subfield_config_perfect_default():
    """
    Tests that if a config is missing a subfield, the missing value is filled in from the default.
    """
    config = Config.from_yaml(
        "tests/io/test_configs/missing_subfield/config.yaml",
        default_path="tests/io/test_configs/perfect/default_config.yaml",
    )
    assert config.evolution.n_generations == 10


def test_load_missing_subfield_config_missing_default():
    """
    Tests that if a config is missing a subfield, and the default is also missing the subfield.
    """
    with pytest.raises(ValidationError):
        config = Config.from_yaml(
            "tests/io/test_configs/missing_subfield/config.yaml",
            default_path="tests/io/test_configs/missing_subfield/default_config.yaml",
        )


def test_load_invalid_subfield_config_perfect_default():
    """
    Tests that if a config has an invalid subfield, the error is raised, even though the default has a valid value.
    """
    with pytest.raises(ValidationError):
        config = Config.from_yaml(
            "tests/io/test_configs/invalid_subfield/config.yaml",
            default_path="tests/io/test_configs/perfect/default_config.yaml",
        )


def test_load_invalid_topology_config():
    """
    Tests that if a config has an invalid topology, the error is raised, even though the default has a valid topology
    """
    with pytest.raises(ValidationError):
        config = Config.from_yaml(
            "tests/io/test_configs/invalid_topology/config_invalidset.yaml",
            default_path="tests/io/test_configs/perfect/default_config.yaml",
        )
    with pytest.raises(ValidationError):
        config = Config.from_yaml(
            "tests/io/test_configs/invalid_topology/config_invalidlength.yaml",
            default_path="tests/io/test_configs/perfect/default_config.yaml",
        )


def test_load_invalid_exploit_point_config():
    """
    Tests that if a config has an invalid exploit_point (outside [0, 1]), a ValidationError is raised.
    """
    with pytest.raises(
        ValidationError, match="exploit_point .* must be between 0 and 1"
    ):
        Config.from_yaml(
            "tests/io/test_configs/invalid_exploit_point/config_too_high.yaml",
            default_path="tests/io/test_configs/perfect/default_config.yaml",
        )
    with pytest.raises(
        ValidationError, match="exploit_point .* must be between 0 and 1"
    ):
        Config.from_yaml(
            "tests/io/test_configs/invalid_exploit_point/config_too_low.yaml",
            default_path="tests/io/test_configs/perfect/default_config.yaml",
        )


def test_load_additional_field():
    """
    Tests that if a config has an additional field, a warning is raised, printing out the unexpected field.
    """
    with pytest.warns(UserWarning, match="additional_field"):
        config = Config.from_yaml(
            "tests/io/test_configs/additional_field/config.yaml",
            default_path="tests/io/test_configs/perfect/default_config.yaml",
        )


def test_load_additional_subfield():
    """
    Tests that if a config has an additional subfield, a warning is raised, printing out the unexpected subfield.
    """
    with pytest.warns(UserWarning, match="additional_subfield"):
        config = Config.from_yaml(
            "tests/io/test_configs/additional_subfield/config.yaml",
            default_path="tests/io/test_configs/perfect/default_config.yaml",
        )


def test_load_missing_prompt_field():
    """
    Tests that if a config is missing a prompt field, the missing value is filled in from the default.
    """
    config = Config.from_yaml(
        "tests/io/test_configs/missing_field/config.yaml",
        default_path="tests/io/test_configs/perfect/default_config.yaml",
    )
    assert config.prompts.jax_translator_model.base == "default_jax_base"


def test_load_missing_prompt_field_no_default():
    """
    Tests that if a config is missing a prompt field, and the default is also missing the field, an error is raised.
    """
    with pytest.raises(ValidationError):
        config = Config.from_yaml(
            "tests/io/test_configs/missing_field/config.yaml",
            default_path="tests/io/test_configs/missing_field/default_config.yaml",
        )


def test_load_missing_prompt_subfield():
    """
    Tests that if a config is missing a prompt subfield, the missing value is filled in from the default.
    """
    config = Config.from_yaml(
        "tests/io/test_configs/missing_subfield/config.yaml",
        default_path="tests/io/test_configs/perfect/default_config.yaml",
    )
    assert config.prompts.model.code_guidelines == "default_code_guidelines"


def test_load_missing_prompt_subfield_no_default():
    """
    Tests that if a config is missing a prompt subfield, and the default is also missing the subfield, an error is raised.
    """
    with pytest.raises(ValidationError):
        config = Config.from_yaml(
            "tests/io/test_configs/missing_subfield/config.yaml",
            default_path="tests/io/test_configs/missing_subfield/default_config.yaml",
        )


def test_load_invalid_prompt_subfield():
    """
    Tests that if a config has an invalid prompt subfield, an error is raised, even if the default has a valid value.
    """
    with pytest.raises(ValidationError):
        config = Config.from_yaml(
            "tests/io/test_configs/invalid_subfield/config.yaml",
            default_path="tests/io/test_configs/perfect/default_config.yaml",
        )


def test_config_taskspec_round_trip(tmp_path):
    """
    Tests that the config can be converted to a TaskSpec and back without losing any information.
    """
    config = Config.from_yaml("tests/io/test_task/config.yaml")
    taskspec = TaskSpec.from_config(config)
    saved_taskspec = taskspec.save(tmp_path)
    config_from_taskspec = Config.from_taskspec(saved_taskspec)
    a, b = config.model_dump(), config_from_taskspec.model_dump()
    assert a == b, "\n".join(f"  {k}: {a[k]!r} != {b[k]!r}" for k in a if a[k] != b[k])


@pytest.mark.parametrize(
    "stages",
    [
        ["generate_models"],
        ["generate_models", "generate_param_ests"],
        ["generate_models", "translate_programs"],
        ["generate_models", "generate_param_ests", "translate_programs"],
    ],
)
def test_generation_stages_round_trip(tmp_path, stages):
    """Stage selections survive YAML loading, TaskSpec construction and persistence."""
    project = tmp_path / "project"
    shutil.copytree(Path("tests/io/test_task"), project)
    config_path = project / "config.yaml"
    record = yaml.safe_load(config_path.read_text())
    record["run"]["generation_stages"] = stages
    config_path.write_text(yaml.safe_dump(record))
    config = Config.from_yaml(config_path)
    assert config.run.generation_stages == stages
    spec = TaskSpec.from_config(config)
    assert spec.run["generation_stages"] == stages
    saved = spec.save(tmp_path)
    assert Config.from_taskspec(saved).run.generation_stages == stages


@pytest.mark.parametrize(
    "stages",
    [
        [],
        ["translate_programs"],
        ["generate_models", "generate_models"],
        ["generate_models", "translate_programs", "generate_param_ests"],
        ["generate_models", "unknown"],
        "generate_models",
        None,
    ],
)
def test_invalid_generation_stages(stages):
    with pytest.raises(ValidationError):
        RunConfig(random_seed=None, generation_stages=stages)


def test_generation_stages_required_without_yaml():
    with pytest.raises(ValidationError):
        RunConfig(random_seed=None)


def test_legacy_task_spec_uses_yaml_run_defaults(tmp_path):
    spec = TaskSpec.from_config(Config.from_yaml("tests/io/test_task/config.yaml"))
    saved = spec.save(tmp_path)
    record = yaml.safe_load(saved.read_text())
    record["run"].pop("generation_stages")
    saved.chmod(0o644)
    saved.write_text(yaml.safe_dump(record))
    config = Config.from_taskspec(saved)
    assert config.run.random_seed == 42
    assert config.run.generation_stages == [
        "generate_models",
        "generate_param_ests",
        "translate_programs",
    ]
