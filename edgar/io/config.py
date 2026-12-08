"""
Config: a flat, serialisable bundle of all settings needed to build a TaskSpec.

Two constructors:
    Config.from_yaml(path)       — load a config.yaml and merge with project defaults
    Config.from_taskspec(path)   — extract config from a task_spec.yaml saved by a previous run

Private helpers (_deep_merge, _git_state) are also used by TaskSpec.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Literal
from dataclasses import field
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    computed_field,
    field_validator,
    model_validator,
)

from ..llm.prompt_schema import PromptSchema

ValidLLMs = Literal[
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-3-pro-preview",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",
    "gemini-3.1-pro-preview",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-4-argon",
    "claude-haiku-4-5",
    "claude-sonnet-4-5",
    "claude-sonnet-4-6",
    "claude-opus-4-5",
    "claude-opus-4-6",
    "claude-opus-4-7",
    "claude-code-headless",
]
"""Literal type for valid LLM model names.
"""


ValidResponseSchemas = Literal[
    "ModelSchema",
    "ModelSchemaDynamicDefaultParams",
    "ParamEstSchema",
    "TranslationSchema",
]
"""Literal type for valid response schema names expected from LLMs."""


Provider = Literal["google", "anthropic"]
"""Supported default providers"""

ThinkingLevel = Literal["minimal", "low", "medium", "high", "xhigh"]
"""Reasoning effort levels, mapped by PydanticAI to each provider's setting (e.g.
`thinking_level` for Gemini 3, a thinking token budget for Gemini 2.5)."""

GenerationStage = Literal[
    "generate_models", "generate_param_ests", "translate_programs"
]
GENERATION_STAGE_ORDER: tuple[GenerationStage, ...] = (
    "generate_models",
    "generate_param_ests",
    "translate_programs",
)


_PROVIDER_MODEL_DEFAULTS: dict[Provider, dict[str, ValidLLMs]] = {
    "google": {
        "model_llm": "gemini-2.5-flash",
        "param_est_llm": "gemini-2.5-flash",
        "jax_model_translator_llm": "gemini-2.5-flash-lite",
    },
    "anthropic": {
        "model_llm": "claude-sonnet-4-5",
        "param_est_llm": "claude-sonnet-4-5",
        "jax_model_translator_llm": "claude-haiku-4-5",
    },
}
"""Default model per role for each provider.

Any role left unset (`None`) in the config inherits its provider's default here,
so a project can switch providers by setting only `llms.provider`. Individual
roles can still be overridden with an explicit model name of either provider.
"""

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
"""The root directory of the EDGAR project."""


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, with override taking precedence.

    Example: `base = {"a": 1, "b": 2} and override = {"b": 3, "c": 4}` would produce `{"a": 1, "b": 3, "c": 4}`.

    Args:
        base: The base dictionary.
        override: The dictionary with overriding values.

    Returns:
        A new dictionary representing the merged result.
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


# ── sub-models ──
# Here we define the types of all expected config sections, and define any validation logic. Use this to ensure parameters have desired properties/types


class _LaxModel(BaseModel):
    """Pydantic BaseModel that issues a warning for unexpected fields.

    Instead of raising an error for unknown fields, it logs
    a warning, allowing the system to continue processing configurations
    with new or custom parameters that are not explicitly defined in the
    schema. Project-specific parameters should be placed under
    `project_params`.
    """

    model_config = ConfigDict(extra="ignore")  # Doesnt raise an error if extra fields

    @model_validator(mode="before")
    @classmethod
    def warn_extra_fields(cls, values: dict) -> dict:
        """Warns if the input dictionary contains any unexpected fields for the model.

        This validator runs before Pydantic's default validation and checks for
        keys in the input dictionary (`values`) that are not defined as fields
        in the `_LaxModel` subclass. If such extra fields are found, a warning
        is issued to the user, indicating which fields will be ignored.

        Args:
            values: The dictionary of values to validate.

        Returns:
            The original dictionary of values, unchanged.
        """
        if isinstance(values, dict):
            extra = set(values.keys()) - set(cls.model_fields.keys())
            if extra:
                warnings.warn(
                    f"Config section '{cls.__name__}' contains unknown fields that will be ignored: {sorted(extra)}. Valid fields are: {sorted(cls.model_fields.keys())}. Project-specific parameters should go under 'project_params'"
                )
        return values


class RunConfig(_LaxModel):
    """Configuration settings related to the overall EDGAR run.

    Attributes:
        random_seed: An optional integer seed for the random number generator
            to ensure reproducibility of runs. If None, a random seed will be used.
        generation_stages: Ordered stages to execute for each new generation.
            Omitting translation requires JAX-compatible model generation and seeds.
    """

    random_seed: int | None
    generation_stages: list[GenerationStage]

    @field_validator("generation_stages")
    @classmethod
    def check_generation_stages(
        cls, stages: list[GenerationStage]
    ) -> list[GenerationStage]:
        if not stages or stages[0] != "generate_models":
            raise ValueError("generation_stages must start with generate_models")
        if len(stages) != len(set(stages)) or stages != [
            stage for stage in GENERATION_STAGE_ORDER if stage in stages
        ]:
            raise ValueError("generation_stages must be unique and in canonical order")
        return stages


class IOConfig(_LaxModel):
    """Configuration settings for input/output operations.

    Attributes:
        data_path: The path to the directory or file containing the experiment's data.
        save_path: The base path under which all run artifacts (logs, programs,
            dashboard data) are saved, at `<save_path>/<task_name>/YYYY-MM-DD/HH-MM-SS/`.
        save_trajectories: Whether to save program optimization trajectories to population.jsonl.
    """

    data_path: str
    save_path: str
    save_trajectories: bool


class EvolutionConfig(_LaxModel):
    """Configuration settings for the evolutionary algorithm.

    Attributes:
        n_generations: The total number of evolutionary generations to run.
        n_islands: The number of independent islands (subpopulations) in the
            island evolutionary algorithm.
        batch_size: The number of new programs to generate and score per
            generation on each island.
        critical_population_size: The target population size for each island
            after pruning. This value influences the number of programs retained.
        n_migrants: The number of programs to migrate between islands each generation.
        topology: A list of integers representing the migration topology.
            `topology[i]` specifies the island that island `i` will migrate programs to.
            Must be a permutation of `range(n_islands)`.
        exploit_point: The point in the run (as a fraction of total generations) to transition
            from "explore" to "exploit" mode. Defaults to 0.5.
        dedup_loss_tol: Absolute tolerance on the difference in `discover.final` losses
            below which two programs (with matching `n_params` and fingerprints) are
            considered duplicates. Loss scales differ across projects, so set this
            relative to the project's typical loss. Defaults to 0.01
    """

    n_generations: int
    n_islands: int
    batch_size: int
    critical_population_size: int
    n_migrants: int
    topology: list[int]
    exploit_point: float
    dedup_loss_tol: float = 0.01

    @model_validator(mode="after")
    def check_args(self) -> EvolutionConfig:
        """Validates the values of evolution parameters.

        This validator ensures the structural integrity of the evolutionary
        algorithm's configuration. It verifies that the `topology` list's
        length matches `n_islands` and that it forms a complete permutation
        of island indices (0 to `n_islands - 1`). It also checks that
        `exploit_point` is a valid fraction between 0 and 1, inclusive.

        Raises:
            ValueError: If the `topology` length does not match `n_islands`,
                if it does not contain valid island indices, or if
                `exploit_point` is outside the [0, 1] range.

        Returns:
            The validated `EvolutionConfig` instance.
        """
        if len(self.topology) != self.n_islands:
            raise ValueError(
                f"topology length ({len(self.topology)}) must equal n_islands ({self.n_islands})"
            )
        if set(self.topology) != set(range(self.n_islands)):
            raise ValueError(
                f"topology must contain exactly the indices 0 to {self.n_islands - 1}"
            )
        if not (0 <= self.exploit_point <= 1):
            raise ValueError(
                f"exploit_point ({self.exploit_point}) must be between 0 and 1"
            )
        if self.dedup_loss_tol < 0 or not isinstance(self.dedup_loss_tol, float):
            raise ValueError(
                f"dedup_loss_tol ({self.dedup_loss_tol}) must be a non-negative float"
            )

        return self


class RetryConfig(_LaxModel):
    """Configuration for retrying failed LLM calls.

    Attributes:
        max_retries: The maximum number of times to retry a failed LLM call.
        initial_delay: The initial delay in seconds before the first retry.
        backoff_multiplier: The multiplier for exponential backoff between retries.
        max_delay: The maximum delay in seconds between retries.
        retryable_status_codes: A list of HTTP status codes that should trigger a retry.
    """

    max_retries: int = 3
    initial_delay: float = 1.0
    backoff_multiplier: float = 2.0
    max_delay: float = 60.0
    retryable_status_codes: list[int] = field(default_factory=lambda: [500, 503])


class LLMsConfig(_LaxModel):
    """Configuration settings for Large Language Model interactions.

    Attributes:
        num_parents: The number of parent programs to include in the prompt
            when generating new programs.
        retry: Configuration for retrying failed LLM API calls.
        default_provider: The default LLM provider ("google" or "anthropic"). Selects the default
            model for any role left unset below. The actual API called is always inferred from the
            model name prefix, not this field.
        model_llm: The LLM model(s) to use for generating new scientific models
            (numpy `model` code and `default_params`). Can be a single LLM or a list for cycling.
        param_est_llm: The LLM model to use for generating `parameter_estimator` code.
        jax_model_translator_llm: The LLM model to use for translating numpy `model`
            code into JAX-compatible code.
        model_thinking: Reasoning effort for `model_llm` calls. `None` uses the
            provider's default.
        param_est_thinking: Reasoning effort for `param_est_llm` calls. `None` uses
            the provider's default.
        log_raw_llm_response: If True, logs the raw JSON responses from LLM calls
            for debugging purposes.
        max_lines: The maximum number of lines allowed in generated code snippets.
        swear_words: A list of words to filter out or flag in LLM-generated text.
        max_tokens: The maximum number of tokens to request from the LLM in a response.
    """

    num_parents: int
    retry: RetryConfig
    default_provider: Provider
    model_llm: ValidLLMs | list[ValidLLMs] | None = None
    param_est_llm: ValidLLMs | None = None
    jax_model_translator_llm: ValidLLMs | None = None
    model_thinking: ThinkingLevel | None = None
    param_est_thinking: ThinkingLevel | None = None
    model_response_schema: ValidResponseSchemas = "ModelSchema"
    param_est_response_schema: ValidResponseSchemas = "ParamEstSchema"
    jax_model_response_schema: ValidResponseSchemas = "TranslationSchema"
    log_raw_llm_response: bool
    max_lines: int
    swear_words: list[str]
    max_tokens: int
    idea_probability: float

    @model_validator(mode="after")
    def fill_provider_defaults(self) -> LLMsConfig:
        """Fills any unset LLM role with the selected provider's default model.

        If `model_llm`, `param_est_llm`, or `jax_model_translator_llm` are
        `None` in the configuration, this method automatically assigns the
        corresponding default model based on the `default_provider` (e.g.,
        "google" or "anthropic"). This allows users to switch providers
        globally without explicitly setting every LLM model for each role.
        Explicitly set LLM roles (whether from the default provider or
        another) are not modified.

        Returns:
            The `LLMsConfig` instance with all LLM roles resolved to concrete
            model names.
        """
        presets = _PROVIDER_MODEL_DEFAULTS[self.default_provider]
        for role, default in presets.items():
            if getattr(self, role) is None:
                setattr(self, role, default)
        return self


class GradientDescentConfig(_LaxModel):
    """Configuration settings for the gradient descent optimizer.

    Attributes:
        max_iter: The maximum number of iterations for the gradient descent algorithm.
        learning_rate: The learning rate used by the optimizer.
        gradient_clip_norm: Optional global-norm gradient clip. When set, the
            optimizer becomes ``optax.chain(clip_by_global_norm(norm), adam(lr))``
            (pre-Adam clipping). Needed for state-space models that backprop
            through long ``lax.scan`` sequences.
    """

    max_iter: int
    learning_rate: float
    gradient_clip_norm: float | None = None


class ScipyMinimizeConfig(_LaxModel):
    """Supported keyword arguments for ``scipy.optimize.minimize``."""

    method: str | None = None
    tol: float | None = None
    bounds: list[tuple[float | None, float | None]] | None = None
    options: dict = field(default_factory=dict)


class ScoringConfig(_LaxModel):
    """Configuration settings for model scoring and evaluation.

    Attributes:
        param_penalty_weight: A weighting factor for the parameter complexity penalty
            added to the loss function. Higher values penalize more complex models.
        loss_kwargs: Keyword arguments passed to the project's loss function(s).
        timeout_s: The maximum time in seconds allowed for scoring a single program.
            If exceeded, the program is considered to have infinite loss.
        banned_strings: A list of substrings that must not appear in the JAX-translated model.
            If any appear, the model is banned and assigned infinite loss.
        n_param_ests: The number of initial parameter estimators and number of optimizations to run per program (each starting from a different initial parameter estimate).
        jax_backend: The JAX backend to use for scoring ("cpu", "gpu", or "tpu").
        max_workers: Optional maximum number of simultaneous CPU scoring workers.
        gradient_descent: Configuration for the gradient descent optimization
            performed during scoring.
    """

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    param_penalty_weight: float
    loss_kwargs: dict
    timeout_s: float
    banned_strings: list[str]
    n_param_ests: int
    optimizer: Literal["adam", "scipy"] = "adam"
    gradient_descent: GradientDescentConfig | None = None
    scipy_minimize: ScipyMinimizeConfig | None = None
    jax_backend: Literal["cpu", "gpu", "tpu"] | None = None
    max_workers: int | None = None

    @field_validator("max_workers")
    @classmethod
    def check_max_workers(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("max_workers must be a positive integer or None")
        return value

    @computed_field
    @property
    def optimizer_config(self) -> GradientDescentConfig | ScipyMinimizeConfig:
        """Return the optimizer-specific settings selected by ``optimizer``.

        This is derived rather than stored so changing the optimizer (including
        through a CLI override) cannot leave a stale config object behind.
        """
        if self.optimizer == "adam":
            return self.gradient_descent

        return self.scipy_minimize

    @model_validator(mode="after")
    def check_jax_backend(self) -> ScoringConfig:
        """
        Validates the `jax_backend` is available, otherwise raises an error
        """
        import jax

        try:
            jax.config.update("jax_default_device", jax.devices(self.jax_backend)[0])
        except Exception as e:
            raise RuntimeError(f"{e}\n jax_backend options are cpu/gpu/tpu") from e

        if self.optimizer == "adam" and self.gradient_descent is None:
            raise ValueError(
                "scoring.gradient_descent must be configured when optimizer is 'adam'"
            )
        elif self.optimizer == "scipy" and self.scipy_minimize is None:
            raise ValueError(
                "scoring.scipy_minimize must be configured when optimizer is 'scipy'"
            )
        if self.gradient_descent and self.scipy_minimize:
            if self.optimizer == "adam":
                warnings.warn(
                    "Both scoring.gradient_descent and scoring.scipy_minimize are configured. Only scoring.gradient_descent will be used."
                )
            else:
                warnings.warn(
                    "Both scoring.gradient_descent and scoring.scipy_minimize are configured. Only scoring.scipy_minimize will be used."
                )
        return self


class PromptsConfig(_LaxModel):
    """Configuration containing the prompt schemas for different LLM generation tasks.

    Attributes:
        model: The PromptSchema for generating new scientific models.
        parameter_estimator: The PromptSchema for generating parameter estimators.
        jax_translator_model: The PromptSchema for translating numpy models to JAX.
    """

    model: PromptSchema
    parameter_estimator: PromptSchema
    jax_translator_model: PromptSchema


# ── Config ──


class Config(BaseModel):
    """A comprehensive, flat, and serializable bundle of all EDGAR settings.

    This class serves as the central container for all configuration
    parameters required to build a `TaskSpec` and execute an EDGAR run.
    It is designed to be easily constructed from YAML files for live runs
    or extracted from saved `task_spec.yaml` files for reproducibility.

    Attributes:
        task_name: The unique identifier for the current scientific task or project.
        project_dir: The file system path to the root directory of the EDGAR project,
            where task-specific files (e.g., data, seed models) are located.
        io: Input/output configuration settings, defining paths for data and saving results.
        evolution: Configuration parameters governing the evolutionary algorithm,
            including generations, islands, batch size, and migration.
        llms: Settings for interactions with Large Language Models,
            such as parent selection, retry policies, and model choices.
        scoring: Configuration for evaluating model performance, including
            loss penalties, timeouts, and gradient descent settings.
        run: General run-specific configuration, including the model generation stages.
        project_params: A flexible dictionary for arbitrary, user-defined
            project-specific parameters that do not fit into the structured
            configuration sections.
        prompts: Collection of `PromptSchema` objects used to construct
            LLM prompts for various generation tasks.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    task_name: str
    project_dir: Path
    io: IOConfig
    evolution: EvolutionConfig
    llms: LLMsConfig
    scoring: ScoringConfig
    run: RunConfig
    project_params: dict  # Not checked for types or otherwise as project-specific
    prompts: PromptsConfig

    @classmethod
    def from_yaml(
        cls, path: Path | str, default_path: Path | str | None = None
    ) -> Config:
        """Loads configuration from a YAML file, merging with project and prompt defaults.

        This method is the primary constructor for a `Config` object when
        initiating a new EDGAR run. It performs a hierarchical merge of
        configuration settings:
        1. Loads a base default configuration from `REPO_ROOT/projects/config_default.yaml`.
        2. Merges this with a task-specific `config.yaml` (provided by `path`),
           where the task-specific settings override defaults.
        3. Similarly, it loads default prompt schemas from
           `default_dir/prompt_defaults.yaml` and merges them with any
           task-specific prompt overrides from `project_dir/prompts.yaml`.

        This ensures a robust and flexible configuration system where users can
        override global defaults for specific projects or tasks. Any top-level
        fields in the `config.yaml` that are not explicitly defined in the
        `Config` model (i.e., not `io`, `evolution`, `llms`, etc.) will trigger
        a warning and be ignored, with a suggestion to place custom parameters
        under `project_params`.

        Args:
            path: The file system path to the project's `config.yaml` file.
                This path can be relative to `REPO_ROOT` or absolute.
            default_path: An optional file system path to an alternative
                default `config.yaml`. If `None`, it defaults to
                `REPO_ROOT/projects/config_default.yaml`. This path can also be
                relative to `REPO_ROOT` or absolute.

        Returns:
            A `Config` object populated with the merged configuration settings,
            ready to be used for `TaskSpec` construction.
        """
        path = Path(path)
        if not path.is_absolute():
            path = REPO_ROOT / path
        if default_path is None:
            default_path = REPO_ROOT / "projects" / "config_default.yaml"
        default_path = Path(default_path)
        if not default_path.is_absolute():
            default_path = REPO_ROOT / default_path

        task_name = path.parent.name
        project_dir = path.parent
        default_dir = default_path.parent

        default_config = yaml.safe_load(default_path.read_text()) or {}
        config = _deep_merge(default_config, yaml.safe_load(path.read_text()) or {})

        default_prompts = (
            yaml.safe_load((default_dir / "prompt_defaults.yaml").read_text()) or {}
        )
        task_prompt_path = project_dir / "prompts.yaml"
        task_prompts = (
            yaml.safe_load(task_prompt_path.read_text())
            if task_prompt_path.exists()
            else {}
        )
        prompts = _deep_merge(default_prompts, task_prompts)

        # Warn about any unexpected top-level fields in config
        io = config.pop("io", {})
        evolution = config.pop("evolution", {})
        llms = config.pop("llms", {})
        scoring = config.pop("scoring", {})
        project_params = config.pop("project_params", {})
        run = config.pop("run", {})
        if config:
            warnings.warn(
                f"Config contains unknown keys: {list(config.keys())}, custom keys should be defined under field 'project_params', these keys will be ignored",
                stacklevel=2,
            )

        return cls(
            task_name=task_name,
            project_dir=project_dir,
            io=io,
            evolution=evolution,
            llms=llms,
            scoring=scoring,
            run=run,
            project_params=project_params,
            prompts=prompts,
        )

    @classmethod
    def from_taskspec(cls, path: Path) -> Config:
        """Extracts configuration settings from a previously saved `task_spec.yaml`.

        This method is designed to reconstruct the exact configuration of a
        past EDGAR run, facilitating reproducibility and post-hoc analysis.
        It loads the `task_spec.yaml` file, which contains a snapshot of all
        configuration parameters at the time the run was initiated.

        Note that callables (e.g., `load_data_fn`, `loss_fn`), git state,
        and the run's creation timestamp are regenerated when a `TaskSpec` is
        later constructed from this `Config` object using `TaskSpec.from_config`.
        Saved configuration takes precedence; missing run fields in older specs
        are filled from `projects/config_default.yaml`.

        Args:
            path: The file system path to a `task_spec.yaml` file, typically
                found in a previous run's output directory. This path can be
                relative to `REPO_ROOT` or absolute.

        Returns:
            A `Config` object populated with the settings extracted from the
            `task_spec.yaml`, enabling the reproduction of the original run's
            configuration.
        """
        path = Path(path)
        if not path.is_absolute():
            path = REPO_ROOT / path

        record = yaml.safe_load(path.read_text())
        schemas = record["prompt_schemas"]
        prompts = {
            "model": schemas["model"],
            "parameter_estimator": schemas["param_est"],
            "jax_translator_model": schemas["jax_model"],
        }
        default_run = (
            yaml.safe_load((REPO_ROOT / "projects" / "config_default.yaml").read_text())
            or {}
        )["run"]
        return cls(
            task_name=record["task_name"],
            project_dir=Path(record["project_dir"])
            if "project_dir" in record
            else REPO_ROOT / "projects" / record["task_name"],
            io=record.get("io", {}),
            evolution=record.get("evolution", {}),
            llms=record.get("llms", {}),
            scoring=record.get("scoring", {}),
            project_params=record.get("project_params", {}),
            run=_deep_merge(default_run, record.get("run") or {}),
            prompts=prompts,
        )
