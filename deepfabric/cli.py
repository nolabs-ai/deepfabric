import asyncio
import contextlib
import json
import os
import platform
import select
import signal
import sys
import time

from pathlib import Path
from stat import S_ISREG
from typing import TYPE_CHECKING, Literal, NoReturn, cast

if TYPE_CHECKING:
    from rich.tree import Tree as RichTree

    from .topic_inspector import TopicInspectionResult
    from .tui import DeepFabricTUI

import click
import yaml

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic import ValidationError as PydanticValidationError
from rich.text import Text

from .auth import auth as auth_group
from .checkpoint import version_error
from .config import DeepFabricConfig
from .config_manager import apply_cli_overrides, get_final_parameters, load_config
from .constants import (
    CHECKPOINT_FAILURES_SUFFIX,
    CHECKPOINT_METADATA_SUFFIX,
    CHECKPOINT_SAMPLES_SUFFIX,
    CHECKPOINT_VERSION,
)
from .dataset_manager import create_dataset, resolve_num_samples, save_dataset
from .exceptions import ConfigurationError, DataSetGeneratorError, ProviderBlockedError
from .generator import DataSetGenerator, export_fingerprint
from .graph import Graph
from .llm import VerificationStatus, verify_provider_api_key
from .llm.prompt_trace import get_prompt_trace, prompt_tracing
from .llm.token_usage import TokenUsageTracker, active_token_tracker, track_token_usage
from .metrics import set_trace_debug, trace
from .output_safety import clear_output, output_session, protect_paths, refer_to_same_file
from .prompt_preview import preview_generation
from .prompt_templates import template_manifest
from .run_report import RunReport, file_reference, record_event, reporting
from .topic_manager import load_or_build_topic_model, save_topic_model
from .topic_model import TopicModel
from .tui import configure_tui, get_dataset_tui, get_tui
from .update_checker import check_for_updates
from .utils import (
    build_checkpoint_file_paths,
    check_dir_writable,
    check_path_writable,
    get_bool_env,
    get_checkpoint_dir,
    parse_num_samples,
)
from .validation import show_validation_success, validate_path_requirements

try:
    import msvcrt
except ImportError:
    msvcrt = None

OverrideValue = str | int | float | bool | None
OverrideMap = dict[str, OverrideValue]


def handle_error(ctx: click.Context, error: Exception) -> NoReturn:
    """Handle errors in CLI commands."""
    _ = ctx  # Unused but required for click context
    tui = get_tui()

    # Check if this is formatted error from our event handlers
    error_msg = str(error)
    if not error_msg.startswith("Error: "):
        tui.error(f"Error: {error_msg}")
    else:
        tui.error(error_msg)

    sys.exit(1)


def _get_checkpoint_topics_path(
    checkpoint_dir: str,
    output_save_as: str,
) -> str | None:
    """
    Read checkpoint metadata to get the topics path used in the original run.

    Args:
        checkpoint_dir: Directory containing checkpoint files
        output_save_as: Output file path (used to derive checkpoint file names)

    Returns:
        Topics file path from checkpoint metadata, or None if not available
    """
    metadata_path, _, _ = build_checkpoint_file_paths(output_save_as, checkpoint_dir)

    if not metadata_path.exists():
        return None

    try:
        with open(metadata_path, encoding="utf-8") as f:
            metadata = json.load(f)
        return metadata.get("topics_file") or metadata.get("topics_save_as")
    except (OSError, json.JSONDecodeError):
        return None


@click.group()
@click.version_option()
@click.option(
    "--debug",
    is_flag=True,
    envvar="DEEPFABRIC_DEBUG",
    help="Enable debug mode for detailed output",
)
@click.pass_context
def cli(ctx: click.Context, debug: bool):
    """DeepFabric CLI - Generate synthetic training data for language models."""
    # Store debug flag in context for subcommands to access
    ctx.ensure_object(dict)
    ctx.obj["debug"] = debug

    # Check for updates on CLI startup (silently fail if any issues occur)
    with contextlib.suppress(Exception):
        check_for_updates()


class GenerateOptions(BaseModel):
    """
    Validated command options for dataset generation.

    These options can be provided via CLI arguments or a configuration file.
    so they are marked as optional here.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    config_file: str | None = None
    # New naming convention
    output_system_prompt: str | None = None
    topic_prompt: str | None = None
    topics_system_prompt: str | None = None
    generation_system_prompt: str | None = None
    topics_save_as: str | None = None
    topics_load: str | None = None
    output_save_as: str | None = None
    run_report_path: str | None = None
    provider: str | None = None
    model: str | None = None
    temperature: float | None = None
    degree: int | None = None
    depth: int | None = None
    num_samples: int | str | None = None
    batch_size: int | None = None
    base_url: str | None = None
    include_system_message: bool | None = None
    mode: Literal["tree", "graph"] | None = Field(default=None)
    debug: bool = False
    topic_only: bool = False
    tui: Literal["rich", "simple"] = Field(default="rich")

    # Modular conversation configuration
    conversation_type: Literal["basic", "cot"] | None = None
    reasoning_style: Literal["freetext", "agent", "structured", "hybrid"] | None = None
    agent_mode: Literal["single_turn", "multi_turn"] | None = (
        None  # Deprecated, kept for backward compat
    )

    # Cloud upload (experimental)
    cloud_upload: Literal["all", "dataset", "graph", "none"] | None = None

    # Checkpointing options
    checkpoint_interval: int | None = None
    checkpoint_path: str | None = None
    resume: bool = False
    retry_failed: bool = False
    prepared_engine: DataSetGenerator | None = None
    prepared_topics: TopicModel | None = None
    replace_retry_output: bool = False
    overwrite: bool = False
    replace_topics_output: bool = False
    replace_dataset_output: bool = False
    trace_prompt: bool = False
    trace_prompt_file: str | None = None
    verbose: bool = False
    dry_run: bool = False

    @model_validator(mode="after")
    def validate_mode_constraints(self) -> "GenerateOptions":
        if self.topic_only and self.topics_load:
            raise ValueError("--topic-only cannot be used with --topics-load")
        return self


class GenerationPreparation(BaseModel):
    """Validated state required to run dataset generation."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    config: DeepFabricConfig
    topics_overrides: OverrideMap = Field(default_factory=dict)
    generation_overrides: OverrideMap = Field(default_factory=dict)
    num_samples: int | str  # Can be int, "auto", or percentage like "50%"
    batch_size: int
    depth: int
    degree: int
    loading_existing: bool

    @model_validator(mode="after")
    def validate_positive_dimensions(self) -> "GenerationPreparation":
        # Skip num_samples validation for dynamic values (auto or percentage)
        if isinstance(self.num_samples, int) and self.num_samples <= 0:
            raise ValueError("num_samples must be greater than zero")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        if self.depth <= 0:
            raise ValueError("depth must be greater than zero")
        if self.degree <= 0:
            raise ValueError("degree must be greater than zero")
        return self


def _validate_api_keys(
    config: DeepFabricConfig,
    provider_override: str | None = None,
) -> None:
    """Validate that required API keys are present and working for configured providers.

    Args:
        config: The loaded configuration
        provider_override: Optional CLI provider override that takes precedence

    Raises:
        ConfigurationError: If any required API key is missing or invalid
    """
    tui = get_tui()

    # Get providers from config
    providers = config.get_configured_providers()

    # If there's a provider override from CLI, that takes precedence for all components
    if provider_override:
        providers = {provider_override}

    # Display what we're checking
    provider_list = ", ".join(sorted(providers))
    tui.info(f"Validating API keys for: {provider_list}")

    # Verify each provider's API key
    errors = []
    validated_providers = []
    for provider in providers:
        result = verify_provider_api_key(provider)

        # Determine the primary env var to show in error messages
        env_var = result.api_key_env_var or f"{provider.upper()}_API_KEY"
        primary_var = env_var.split(" or ")[0] if " or " in env_var else env_var

        if result.status == VerificationStatus.MISSING:
            errors.append(
                f"  {provider}: API key not found.\n"
                f"    Export it with: export {primary_var}=your-api-key"
            )
        elif result.status == VerificationStatus.INVALID:
            errors.append(
                f"  {provider}: API key is invalid.\n"
                f"    Check your key and re-export: export {primary_var}=your-api-key"
            )
        elif result.status == VerificationStatus.CONNECTION_ERROR:
            if provider == "ollama":
                errors.append(
                    f"  {provider}: Cannot connect to Ollama server.\n"
                    f"    Make sure Ollama is running: ollama serve"
                )
            else:
                errors.append(
                    f"  {provider}: Connection failed.\n"
                    f"    Check your internet connection and try again."
                )
        elif result.status == VerificationStatus.RATE_LIMITED:
            errors.append(
                f"  {provider}: Rate limit exceeded.\n"
                f"    Wait a moment and try again, or check your API quota."
            )
        else:
            # VALID or NOT_APPLICABLE (e.g., ollama)
            validated_providers.append(provider)

    if errors:
        error_list = "\n".join(errors)
        raise ConfigurationError(f"API key verification failed:\n\n{error_list}")

    # Show success message
    tui.success(f"API keys validated for: {', '.join(sorted(validated_providers))}")
    print()  # Visual separator before next section


def _load_and_prepare_generation_context(
    options: GenerateOptions,
    *,
    skip_path_validation: bool = False,
) -> GenerationPreparation:
    """Load configuration, compute overrides, and validate derived parameters."""
    tui = get_tui()

    # Step 1: Load configuration
    tui.info("Loading configuration...")
    config = load_config(
        config_file=options.config_file,
        topic_prompt=options.topic_prompt,
        topics_system_prompt=options.topics_system_prompt,
        generation_system_prompt=options.generation_system_prompt,
        output_system_prompt=options.output_system_prompt,
        provider=options.provider,
        model=options.model,
        temperature=options.temperature,
        degree=options.degree,
        depth=options.depth,
        num_samples=options.num_samples,
        batch_size=options.batch_size,
        topics_save_as=options.topics_save_as,
        output_save_as=options.output_save_as,
        include_system_message=options.include_system_message,
        mode=options.mode,
        conversation_type=options.conversation_type,
        reasoning_style=options.reasoning_style,
        agent_mode=options.agent_mode,
    )

    # Step 2: Validate API keys EARLY - this is critical for user feedback
    # This must happen before any LLM operations and should be clearly visible
    if not options.dry_run:
        _validate_api_keys(config, options.provider)

    topics_overrides_raw, generation_overrides_raw = apply_cli_overrides(
        output_system_prompt=options.output_system_prompt,
        topic_prompt=options.topic_prompt,
        topics_system_prompt=options.topics_system_prompt,
        generation_system_prompt=options.generation_system_prompt,
        provider=options.provider,
        model=options.model,
        temperature=options.temperature,
        degree=options.degree,
        depth=options.depth,
        base_url=options.base_url,
    )

    final_num_samples, final_batch_size, final_depth, final_degree = get_final_parameters(
        config=config,
        num_samples=options.num_samples,
        batch_size=options.batch_size,
        depth=options.depth,
        degree=options.degree,
    )

    loading_existing = bool(options.topics_load)

    # Skip path validation for topic-only mode since we're not generating dataset samples
    if not skip_path_validation and not options.dry_run:
        validate_path_requirements(
            mode=config.topics.mode,
            depth=final_depth,
            degree=final_degree,
            num_samples=final_num_samples,
            batch_size=final_batch_size,
            loading_existing=loading_existing,
        )

        show_validation_success(
            mode=config.topics.mode,
            depth=final_depth,
            degree=final_degree,
            num_samples=final_num_samples,
            batch_size=final_batch_size,
            loading_existing=loading_existing,
        )

    try:
        return GenerationPreparation(
            config=config,
            topics_overrides=cast(OverrideMap, topics_overrides_raw),
            generation_overrides=cast(OverrideMap, generation_overrides_raw),
            num_samples=final_num_samples,
            batch_size=final_batch_size,
            depth=final_depth,
            degree=final_degree,
            loading_existing=loading_existing,
        )
    except (ValueError, PydanticValidationError) as error:
        raise ConfigurationError(str(error)) from error


def _initialize_topic_model(
    *,
    preparation: GenerationPreparation,
    options: GenerateOptions,
) -> TopicModel:
    """Load existing topic structures or build new ones and persist when needed."""

    topic_model = load_or_build_topic_model(
        config=preparation.config,
        topics_load=options.topics_load,
        topics_overrides=preparation.topics_overrides,
        provider=options.provider,
        model=options.model,
        base_url=options.base_url,
        debug=options.debug,
    )

    if not options.topics_load:
        actual = save_topic_model(
            topic_model=topic_model,
            config=preparation.config,
            topics_save_as=options.topics_save_as,
            replace=options.replace_topics_output,
        )
        options.topics_save_as = actual

    return topic_model


def _trigger_cloud_upload(
    *,
    preparation: GenerationPreparation,
    options: GenerateOptions,
    dataset_path: str | None = None,
) -> None:
    """Trigger cloud upload if EXPERIMENTAL_DF is enabled and mode is 'graph'.

    Args:
        preparation: Generation preparation context
        options: CLI options including cloud_upload flag
        dataset_path: Path to dataset file (None for topic-only mode)
    """
    # Cloud upload only supports graph mode, not tree mode
    # Use config.topics.mode since options.mode may have CLI default value
    actual_mode = preparation.config.topics.mode
    if not (get_bool_env("EXPERIMENTAL_DF") and actual_mode == "graph"):
        return

    from .cloud_upload import handle_cloud_upload  # noqa: PLC0415

    graph_path = (
        options.topics_load
        or options.topics_save_as
        or preparation.config.topics.save_as
        or "topic_graph.json"
    )

    handle_cloud_upload(
        dataset_path=dataset_path,
        graph_path=graph_path,
        cloud_upload_flag=options.cloud_upload,
    )


def _prompt_with_timeout(
    choices: list[str],
    default: str,
    timeout: int = 20,
) -> str:
    """Prompt for a choice with a visible countdown, auto-selecting default on timeout."""
    if platform.system() == "Windows":
        if msvcrt is not None and sys.stdin.isatty():
            return _windows_prompt_with_timeout(choices, default, timeout)
        line = sys.stdin.readline().strip()
        return line if line in choices else default
    valid = set(choices)
    try:
        sys.stdin.fileno()
    except (AttributeError, OSError, ValueError):
        # In-memory CLI hosts have no descriptor for select(), but may supply
        # explicit input. EOF selects the same non-destructive default.
        line = sys.stdin.readline().strip()
        return line if line in valid else default
    for remaining in range(timeout, 0, -1):
        sys.stdout.write(f"\r  Choose [{'/'.join(choices)}] (auto-{default} in {remaining:2d}s): ")
        sys.stdout.flush()
        ready, _, _ = select.select([sys.stdin], [], [], 1.0)
        if ready:
            line = sys.stdin.readline().strip()
            sys.stdout.write("\n")
            sys.stdout.flush()
            if line in valid:
                return line
            return default
    sys.stdout.write("\n")
    sys.stdout.flush()
    return default


def _windows_prompt_with_timeout(choices, default, timeout):
    """Read a Windows console without blocking the collision-choice timeout."""
    deadline = time.monotonic() + timeout
    entered = ""
    try:
        while time.monotonic() < deadline:
            remaining = max(1, int(deadline - time.monotonic()) + 1)
            sys.stdout.write(
                f"\r  Choose [{'/'.join(choices)}] (auto-{default} in {remaining:2d}s): {entered} "
            )
            sys.stdout.flush()
            if msvcrt.kbhit():
                character = msvcrt.getwch()
                if character in ("\r", "\n"):
                    return entered.strip() if entered.strip() in choices else default
                if character == "\x03":
                    raise KeyboardInterrupt
                if character in ("\x00", "\xe0"):
                    msvcrt.getwch()  # Consume an extended key's scan code.
                elif character == "\b":
                    entered = entered[:-1]
                else:
                    entered += character
            time.sleep(0.05)
        return default
    finally:
        sys.stdout.write("\n")
        sys.stdout.flush()


def _show_existing_path(kind: str, path: str | Path) -> None:
    """Emphasize the file identity while leaving its full path unstyled."""
    target = Path(path).expanduser()
    if target.exists() or target.is_symlink():
        get_tui().console.print(
            Text.assemble(
                (f"Existing {kind}: {target.name}", "bold yellow"), " | ", str(target.absolute())
            ),
            highlight=False,
        )


def _collision_choice(
    path: str, *, topics: bool = False, continuing: bool = False, overwrite: bool = False
) -> str:
    """Collect collision policy without creating files or probing write access."""
    target = Path(path).expanduser()
    if not target.exists() and not target.is_symlink():
        return "unique"
    tui = get_tui()
    _show_existing_path("topic output" if topics else "dataset output", path)
    if overwrite:
        if target.is_symlink() or target.is_file():
            # Replaced atomically on save, so a failed run leaves the existing file intact.
            tui.info(f"--overwrite: {path} will be replaced after a successful save")
            return "replace"
        # A directory or special file cannot be replaced by a file; fail before any work.
        tui.warning(f"--overwrite: {path} is not a regular file; saving under a new filename")
        return "unique"
    tui.console.print("  1) Save this run under a new filename")
    label = "Clear output and continue" if continuing else "Clear and start fresh"
    tui.console.print(f"  2) {label} (delete after all choices are confirmed)")
    tui.console.print("  3) Abort")
    choices = ["1", "2", "3"]
    if topics:
        tui.console.print("  4) Use existing topics (resume progress if requested)")
        choices.append("4")
    choice = _prompt_with_timeout(choices, default="1", timeout=20)
    if choice == "3":
        tui.info("Aborted; all existing files are unchanged")
        sys.exit(0)
    return {"1": "unique", "2": "clear", "4": "load"}[choice]


def _prepare_output_destinations(preparation, options) -> str:
    """Collect checkpoint/topic/dataset decisions before any destructive action."""
    config = preparation.config
    checkpoint_config = config.output.checkpoint
    paths = build_checkpoint_file_paths(
        config.output.save_as,
        options.checkpoint_path or (checkpoint_config.path if checkpoint_config else None),
        config_path=options.config_file or options.output_save_as or config.output.save_as,
    )
    directory = str(paths[0].parent)
    interval = (
        options.checkpoint_interval
        if options.checkpoint_interval is not None
        else checkpoint_config.interval
        if checkpoint_config
        else None
    )
    stem = Path(config.output.save_as).stem
    topic_path = (
        options.topics_save_as
        or config.topics.save_as
        or ("topic_graph.json" if config.topics.mode == "graph" else "topic_tree.jsonl")
    )
    dataset_path = options.output_save_as or config.output.save_as
    inferred = _get_checkpoint_topics_path(directory, config.output.save_as)
    trace_session = get_prompt_trace()
    get_tui().console.print("Existing files (topic output is conditional on resume/loading):")
    for kind, path in [
        ("configuration input", options.config_file),
        ("topic input", options.topics_load),
        ("checkpoint topic reference", inferred),
        *(("checkpoint", path) for path in paths),
        ("topic output (if generated)", topic_path),
        ("dataset output", None if options.topic_only else dataset_path),
        ("report output (planned)", options.run_report_path),
        ("prompt trace output", trace_session.path if trace_session else None),
    ]:
        if path:
            _show_existing_path(kind, path)
    _check_output_aliases(options, topic_path, dataset_path, directory, stem)

    deletions = []
    engine = None
    complete = False
    if not options.topic_only:
        options.retry_failed = options.retry_failed or bool(
            checkpoint_config and checkpoint_config.retry_failed
        )
        options.resume = options.resume or options.retry_failed
        if interval is not None and paths[0].exists():
            engine = DataSetGenerator(**_generation_engine_params(preparation, options, directory))
            try:
                loaded = engine.load_checkpoint(retry_failed=False)
            except (DataSetGeneratorError, ValueError) as exc:
                _unloadable_checkpoint_choice(paths[0], exc)
                deletions.extend(paths)
                options.resume = options.retry_failed = False
                loaded = False
            if not loaded:
                engine = None
            else:
                failures = engine._flushed_failures_count
                outstanding = engine._generation_plan["target"] - len(engine._completed)
                complete = not failures and not outstanding
                if (
                    complete
                    or not options.resume
                    or (failures and not outstanding and not options.retry_failed)
                ):
                    action = _checkpoint_choice(
                        engine._flushed_samples_count,
                        failures,
                        outstanding,
                        resume_requested=options.resume,
                    )
                    if action == "abort":
                        get_tui().info("Aborted; all existing files are unchanged")
                        sys.exit(0)
                    if action == "clear":
                        deletions.extend(paths)
                        options.resume = options.retry_failed = False
                        engine = None
                    else:
                        options.resume = True
                        options.retry_failed = action == "retry"
                elif failures and not options.retry_failed:
                    get_tui().info(
                        "Previously failed slots will be skipped. Use --retry-failed to continue "
                        "outstanding work and retry failed slots."
                    )
        # Missing/disabled checkpoint retains the existing fresh-generation fallback.
        if engine is not None:
            if not options.topics_load:
                if not inferred or not Path(inferred).is_file():
                    raise ConfigurationError(
                        "Cannot resume: checkpoint topics are missing; "
                        "provide the original saved topics with --topics-load"
                    )
                options.topics_load = inferred
                get_tui().info(f"Resume: auto-loading topics from {inferred}")
            engine.config.topics_file = str(Path(options.topics_load).resolve())
            options.prepared_engine = engine
            if options.retry_failed or complete:
                _prepare_retry_checkpoint(preparation, options, directory)

    if not options.topics_load:
        choice = _collision_choice(
            topic_path, topics=True, continuing=options.resume, overwrite=options.overwrite
        )
        if choice == "clear":
            deletions.append(Path(topic_path))
        elif choice == "load":
            options.topics_load = topic_path
        elif choice == "replace":
            options.replace_topics_output = True
    continuing = options.resume or bool(options.topics_load)
    retry_target = _retry_export_target(engine, dataset_path) if options.resume else None
    if retry_target is not None:
        options.replace_retry_output = True
        options.output_save_as = dataset_path = retry_target
        get_tui().info(
            "Continuing checkpoint: this run's earlier export will be replaced "
            "only after a successful save: " + retry_target
        )
    elif not options.topic_only:
        choice = _collision_choice(dataset_path, continuing=continuing, overwrite=options.overwrite)
        if choice == "clear":
            deletions.append(Path(dataset_path))
        elif choice == "replace":
            options.replace_dataset_output = True
    _check_output_aliases(options, topic_path, dataset_path, directory, stem)
    inputs = [path for path in (options.config_file, options.topics_load) if path]
    for target in deletions:
        for input_path in inputs:
            if refer_to_same_file(target.expanduser(), Path(input_path).expanduser()):
                raise ConfigurationError(f"Cannot clear path that aliases an input: {target}")
    protect_paths(*inputs)
    for target in dict.fromkeys(deletions):
        clear_output(target)
        get_tui().info(f"Output cleared: {target}")
    if any(path in deletions for path in paths):
        get_tui().info("Checkpoint cleared, starting fresh generation")
    protect_paths(*paths)
    if options.retry_failed and engine is not None:
        engine.retry_checkpoint_failures()
    return directory


def _retry_export_target(engine, dataset_path: str) -> str | None:
    """Return the file a retry may replace: only one this checkpoint's run exported.

    A collision may have saved the earlier export under a numbered name, leaving the
    configured path holding unrelated data. Anything else goes through the
    collision prompt, including a file at the recorded path that has changed since.
    """
    export = engine.dataset_export if engine is not None else None
    if not export:
        return None
    try:
        stat = Path(export["saved"]).stat()
        if not S_ISREG(stat.st_mode) or stat.st_size != export["size"]:
            return None
        if export_fingerprint(export["saved"])["sha256"] != export["sha256"]:
            return None
    except (OSError, ValueError):
        return None
    selected = str(Path(dataset_path).expanduser().resolve())
    return export["saved"] if selected in (export["requested"], export["saved"]) else None


def _unloadable_checkpoint_choice(metadata_path: Path, exc: Exception) -> None:
    """Offer clear or abort for a checkpoint that cannot be loaded; abort exits non-zero."""
    tui = get_tui()
    tui.error(f"Existing checkpoint cannot be loaded: {metadata_path}")
    tui.error(f"Reason: {exc}")
    tui.console.print()
    tui.console.print("  1) Clear checkpoint and start fresh", markup=False)
    tui.console.print("  2) Abort [default]", markup=False)
    tui.console.print()
    if _prompt_with_timeout(["1", "2"], default="2", timeout=20) != "1":
        tui.info("Aborted; all existing files are unchanged")
        sys.exit(1)


def _checkpoint_choice(
    samples: int, failures: int, outstanding: int, *, resume_requested: bool = False
) -> str:
    """Choose continuation, or recovery/abort when all slots already succeeded."""
    tui = get_tui()
    tui.warning(
        f"Existing checkpoint found for this configuration: {samples} successful samples, "
        f"{failures} failed, {outstanding} outstanding."
    )
    default = "1"
    if not failures and not outstanding:
        tui.info("All checkpoint slots succeeded. No generation remains.")
        actions = [("save", "Save samples to output and remove checkpoint")]
        if not resume_requested:
            default = "3"
    elif failures and not outstanding:
        tui.info("Plain resume would generate no new samples.")
        actions = [("retry", "Retry failed samples")]
    elif failures:
        actions = [
            ("resume", "Resume without retrying failed samples"),
            ("retry", "Resume and retry failed samples"),
        ]
    else:
        actions = [("resume", "Resume from checkpoint")]
    actions.extend([("clear", "Clear checkpoint and start fresh"), ("abort", "Abort")])
    tui.console.print()
    for index, (_, label) in enumerate(actions, 1):
        suffix = " [default]" if str(index) == default else ""
        tui.console.print(f"  {index}) {label}{suffix}", markup=False)
    tui.console.print()
    choices = [str(index) for index in range(1, len(actions) + 1)]
    choice = _prompt_with_timeout(choices, default=default, timeout=20)
    return actions[int(choice) - 1][0]


def _generation_engine_params(preparation, options, checkpoint_dir):
    overrides = {}
    if options.checkpoint_interval is not None:
        overrides["checkpoint_interval"] = options.checkpoint_interval
    if options.checkpoint_path is not None:
        overrides["checkpoint_path"] = options.checkpoint_path
    if options.retry_failed:
        overrides["checkpoint_retry_failed"] = True
    params = preparation.config.get_generation_params(
        **preparation.generation_overrides, **overrides
    )
    if params.get("checkpoint_path") is None:
        params["checkpoint_path"] = checkpoint_dir
    default = (
        "topic_graph.json" if preparation.config.topics.mode == "graph" else "topic_tree.jsonl"
    )
    params["topics_file"] = str(
        Path(
            options.topics_load
            or options.topics_save_as
            or preparation.config.topics.save_as
            or default
        ).resolve()
    )
    return params


def _prepare_retry_checkpoint(preparation, options, checkpoint_dir):
    """Validate loaded state and topic plan before retry or completed-run saving."""
    if not options.topics_load:
        raise ConfigurationError(
            "--retry-failed requires the checkpoint's existing compatible topics"
        )
    engine = options.prepared_engine or DataSetGenerator(
        **_generation_engine_params(preparation, options, checkpoint_dir)
    )
    if options.prepared_engine is None and not engine.load_checkpoint(retry_failed=False):
        raise ConfigurationError("--retry-failed requires an actually loaded compatible checkpoint")
    topic_model = _initialize_topic_model(preparation=preparation, options=options)
    target = resolve_num_samples(preparation.num_samples, len(topic_model.get_unique_topics()))
    if engine._generation_plan != engine._prepare_topic_allocations(target, topic_model):
        raise ConfigurationError(
            "Checkpoint target/topic plan differs from the requested generation plan"
        )
    options.prepared_engine = engine
    options.prepared_topics = topic_model


def _check_output_aliases(options, topic_path, dataset_path, directory, stem):
    """Reject destructive equality and existing hard-link aliases before work."""
    inputs = [path for path in (options.config_file, options.topics_load) if path]
    outputs = [] if options.topic_only else [dataset_path]
    if not options.topics_load:
        outputs.append(topic_path)
    if options.run_report_path:
        outputs.append(options.run_report_path)
    trace_session = get_prompt_trace()
    if trace_session and trace_session.path:
        outputs.append(str(trace_session.path))
    checkpoints = [
        str(Path(directory) / f"{stem}{suffix}")
        for suffix in (
            CHECKPOINT_METADATA_SUFFIX,
            CHECKPOINT_SAMPLES_SUFFIX,
            CHECKPOINT_FAILURES_SUFFIX,
        )
    ]
    protected = inputs + checkpoints
    for index, output in enumerate(outputs):
        target = Path(output).expanduser()
        for other in protected + outputs[:index]:
            if refer_to_same_file(target, Path(other).expanduser()):
                raise ConfigurationError(
                    f"Output path aliases another input/output: {output} ({other})"
                )


def _run_generation(
    *,
    preparation: GenerationPreparation,
    topic_model: TopicModel,
    options: GenerateOptions,
    checkpoint_dir: str,
) -> None:
    """Create the dataset using the prepared configuration and topic model."""
    tui = get_tui()

    generation_params = _generation_engine_params(preparation, options, checkpoint_dir)
    engine = options.prepared_engine or DataSetGenerator(**generation_params)

    # Handle resume from checkpoint
    if options.resume:
        if options.prepared_engine is not None or engine.load_checkpoint(retry_failed=False):
            samples_done = engine._flushed_samples_count
            failures_done = engine._flushed_failures_count
            ids_processed = len(engine._completed)
            retry_msg = " (retrying failed samples)" if options.retry_failed else ""
            get_dataset_tui().set_checkpoint_resume_status(samples_done, failures_done)
            tui.info(
                f"Resuming from checkpoint: {samples_done} samples, "
                f"{failures_done} failed, {ids_processed} slots processed{retry_msg}"
            )
        else:
            tui.info("No checkpoint found, starting fresh generation")

    # Set up graceful Ctrl+C handling
    has_checkpoint = generation_params.get("checkpoint_interval") is not None
    interrupt_count = 0

    def handle_sigint(_signum, _frame):
        nonlocal interrupt_count
        interrupt_count += 1

        if interrupt_count == 1:
            engine.stop_requested = True
            if has_checkpoint:
                tui.warning("Stopping after current checkpoint... (Ctrl+C again to force quit)")
            else:
                tui.warning(
                    "Stopping... partial results will be saved. (Ctrl+C again to force quit)"
                )
            dataset_tui = get_dataset_tui()
            dataset_tui.log_event("⚠ Graceful stop requested")
            dataset_tui.status_stop_requested()
        else:
            tui.error("Force quit!")
            sys.exit(1)

    original_handler = signal.signal(signal.SIGINT, handle_sigint)
    try:
        dataset = create_dataset(
            engine=engine,
            topic_model=topic_model,
            config=preparation.config,
            num_samples=preparation.num_samples,
            batch_size=preparation.batch_size,
            include_system_message=options.include_system_message,
            provider=options.provider,
            model=options.model,
            generation_overrides=preparation.generation_overrides,
            debug=options.debug,
        )
    finally:
        signal.signal(signal.SIGINT, original_handler)

    output_config = preparation.config.get_output_config()
    output_save_path = options.output_save_as or output_config["save_as"]
    requested_save_path = output_save_path

    # If gracefully stopped, handle based on checkpoint availability
    if engine.stop_requested:
        if has_checkpoint:
            # Checkpoint on disk — user can resume later
            return
        # No checkpoint — save whatever was generated so far
        if dataset and len(dataset) > 0:
            tui.info(f"Saving {len(dataset)} samples generated before stop")
            saved = save_dataset(
                dataset,
                output_save_path,
                preparation.config,
                engine=engine,
                # Partial results never replace an existing dataset under --overwrite.
                replace=options.replace_retry_output,
            )
            output_save_path = saved.dataset_path
            options.output_save_as = output_save_path
            record_event("dataset_saved", path=output_save_path, rows=len(dataset))
        else:
            tui.warning("No samples were generated before stop")
        return

    still_own_export = []

    def replace_if() -> bool:
        # Checked again just before replacing: generation may have taken hours.
        still_own_export.append(_retry_export_target(engine, output_save_path) is not None)
        return still_own_export[-1]

    saved = save_dataset(
        dataset,
        output_save_path,
        preparation.config,
        engine=engine,
        replace=options.replace_retry_output or options.replace_dataset_output,
        # Only a retry's replacement depends on the file still being its own export.
        replace_if=replace_if if options.replace_retry_output else None,
    )
    if still_own_export == [False]:
        tui.warning(f"{output_save_path} changed during this run; saved under a new filename")
    output_save_path = saved.dataset_path
    options.output_save_as = output_save_path
    record_event("dataset_saved", path=output_save_path, rows=len(dataset))

    # Clean up checkpoint files after successful completion. Keep them when samples
    # failed, so the failed slots can still be retried with --resume --retry-failed.
    if generation_params.get("checkpoint_interval") is not None:
        failure_count = len(engine.get_all_failures())
        if failure_count:
            # A retry keeps the original requested path so later retries still match it.
            previous = engine.dataset_export if options.replace_retry_output else None
            try:
                engine.record_dataset_export(
                    previous["requested"] if previous else requested_save_path, output_save_path
                )
            except Exception as exc:  # noqa: BLE001 - the dataset is already saved
                # Without the record a later retry just prompts, which is the safe direction.
                tui.warning(f"Could not record the dataset export in the checkpoint: {exc}")
            samples = "sample" if failure_count == 1 else "samples"
            tui.warning(
                f"{failure_count} {samples} failed; keeping checkpoint files in "
                f"{generation_params['checkpoint_path']}. To retry them, rerun the same "
                "command with --resume --retry-failed"
            )
        else:
            # Final accounting/report publication precedes deletion in generate's finally.
            tracker = active_token_tracker()
            if tracker is not None:
                tracker.checkpoint_cleanup = engine

    trace(
        "dataset_generated",
        {"samples": len(dataset)},
    )

    # Cloud upload (experimental feature)
    _trigger_cloud_upload(
        preparation=preparation,
        options=options,
        dataset_path=output_save_path,
    )


def _report_token_usage(tracker: TokenUsageTracker) -> None:
    """Display exact token counts after the live TUI stops, without creating files."""
    report = tracker.snapshot()
    _display_token_usage(report)
    if "cumulative" in report:
        tui = get_tui()
        tui.info("Cumulative recorded token usage (all recorded invocations)")
        _display_token_usage(report["cumulative"])
        if report["cumulative"]["prior_usage_unknown"]:
            tui.warning("Earlier checkpoint token usage is unknown (legacy checkpoint).")
        if report["cumulative"]["persistence_failures"]:
            tui.warning(
                "Some token accounting snapshots could not be saved; persisted usage may be incomplete."
            )
        if report["cumulative"]["unfinished_invocations"]:
            tui.warning("Unfinished invocations may have unrecorded provider usage.")


def _display_token_usage(report: dict) -> None:
    if not report["requests"]:
        return
    tui = get_tui()
    for group in report["by_model"]:
        tokens = group["tokens"]
        counts = " ".join(
            f"{label}={tokens[field]:,}" if tokens[field] is not None else f"{label}=unknown"
            for label, field in (
                ("input", "input_tokens"),
                ("output", "output_tokens"),
                ("total", "total_tokens"),
            )
        )
        partial = " (incomplete)" if not group["complete"] else ""
        tui.info(f"Token usage • {group['provider']}/{group['model']} • {counts}{partial}")
        if any(
            tokens[key] is not None
            for key in ("reasoning_tokens", "cached_input_tokens", "cache_creation_input_tokens")
        ):
            tui.info(
                f"  reasoning={tokens['reasoning_tokens'] if tokens['reasoning_tokens'] is not None else 'unknown'} "
                f"cached_input={tokens['cached_input_tokens'] if tokens['cached_input_tokens'] is not None else 'unknown'} "
                f"cache_creation_input={tokens['cache_creation_input_tokens'] if tokens['cache_creation_input_tokens'] is not None else 'unknown'} "
                "(included in output/input counts)"
            )
    if not report["complete"]:
        tui.warning("Token totals are incomplete: some calls did not return full usage metadata.")


@cli.command()
@click.argument("config_file", type=click.Path(exists=True), required=False)
@click.option(
    "--output-system-prompt",
    help="System prompt for final dataset output (if include_system_message is true)",
)
@click.option("--topic-prompt", help="Starting topic/seed for topic generation")
@click.option("--topics-system-prompt", help="System prompt for topic generation")
@click.option("--generation-system-prompt", help="System prompt for dataset content generation")
@click.option("--topics-save-as", help="Save path for the generated topics")
@click.option(
    "--topics-load",
    type=click.Path(exists=True),
    help="Path to existing topics file (JSONL for tree, JSON for graph)",
)
@click.option("--output-save-as", help="Save path for the dataset")
@click.option("--provider", help="LLM provider (e.g., ollama, openai)")
@click.option("--model", help="Model name (e.g., qwen3:8b, gpt-4o)")
@click.option("--temperature", type=float, help="Temperature setting")
@click.option("--degree", type=int, help="Degree (branching factor)")
@click.option("--depth", type=int, help="Depth setting")
@click.option(
    "--num-samples",
    type=str,
    help="Number of samples: integer, 'auto' (all topics), or percentage like '50%'",
)
@click.option("--batch-size", type=int, help="Batch size")
@click.option("--base-url", help="Base URL for LLM provider API endpoint")
@click.option(
    "--include-system-message/--no-system-message",
    default=None,
    help="Include system message in dataset output (default: true)",
)
@click.option(
    "--mode",
    type=click.Choice(["tree", "graph"]),
    default=None,
    help="Topic generation mode (default: graph)",
)
@click.option(
    "--debug",
    is_flag=True,
    help="Enable debug mode for detailed error output",
)
@click.option(
    "--tui",
    type=click.Choice(["rich", "simple"]),
    default="rich",
    show_default=True,
    help="TUI mode: rich (two-pane with preview) or simple (headless-friendly)",
)
@click.option(
    "--topic-only",
    is_flag=True,
    help="Only create topic assets, no dataset",
)
@click.option(
    "--conversation-type",
    type=click.Choice(["basic", "cot"]),
    help="Base conversation type: basic (simple chat), cot (with reasoning)",
)
@click.option(
    "--reasoning-style",
    type=click.Choice(["freetext", "agent"]),
    help="Reasoning style for cot: freetext (natural language) or agent (structured for tool-calling)",
)
@click.option(
    "--agent-mode",
    type=click.Choice(["single_turn", "multi_turn"]),
    help="[Deprecated] Agent mode is now implicit when tools are configured. 'multi_turn' is no longer supported.",
)
@click.option(
    "--cloud-upload",
    type=click.Choice(["all", "dataset", "graph", "none"], case_sensitive=False),
    default=None,
    help="Upload to DeepFabric Cloud (experimental): all, dataset, graph, or none. ",
)
@click.option(
    "--checkpoint-interval",
    type=int,
    help="Save checkpoint every N samples. Enables resumable generation.",
)
@click.option(
    "--checkpoint-path",
    type=click.Path(),
    help="Override checkpoint directory (default: output.checkpoint.path, else XDG data dir)",
)
@click.option(
    "--resume",
    is_flag=True,
    help="Resume from existing checkpoint if available",
)
@click.option(
    "--retry-failed",
    is_flag=True,
    help="Resume an existing checkpoint and retry failed samples as well as outstanding slots",
)
@click.option(
    "--overwrite",
    is_flag=True,
    help="Replace existing topic and dataset outputs without prompting, after a successful save",
)
@click.option("--trace-prompt", is_flag=True, help="Record prompts to a JSONL file.")
@click.option(
    "--trace-prompt-file",
    type=click.Path(dir_okay=False),
    help="Trace file (requires --trace-prompt).",
)
@click.option("--verbose", is_flag=True, help="Trace every prompt instead of the first per stage.")
@click.option(
    "--run-report",
    type=click.Path(dir_okay=False),
    is_flag=False,
    flag_value="",
    default=None,
    metavar="[PATH]",
    help="Save run metrics and token usage (default: <output-stem>.report.json beside the dataset).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Preview prompts with placeholders; do not call models or generate output assets.",
)
@click.option("--trace-prompt", is_flag=True, help="Record prompts to a JSONL file.")
@click.option(
    "--trace-prompt-file",
    type=click.Path(dir_okay=False),
    help="Trace file (requires --trace-prompt).",
)
@click.option("--verbose", is_flag=True, help="Trace every prompt instead of the first per stage.")
@click.option(
    "--run-report",
    type=click.Path(dir_okay=False),
    is_flag=False,
    flag_value="",
    default=None,
    metavar="[PATH]",
    help="Save run metrics and token usage (default: <output-stem>.report.json beside the dataset).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Preview prompts with placeholders; do not call models or generate output assets.",
)
def generate(  # noqa: PLR0913
    config_file: str | None,
    output_system_prompt: str | None = None,
    topic_prompt: str | None = None,
    topics_system_prompt: str | None = None,
    generation_system_prompt: str | None = None,
    topics_save_as: str | None = None,
    topics_load: str | None = None,
    output_save_as: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    degree: int | None = None,
    depth: int | None = None,
    num_samples: str | None = None,
    batch_size: int | None = None,
    base_url: str | None = None,
    include_system_message: bool | None = None,
    mode: Literal["tree", "graph"] = "tree",
    debug: bool = False,
    topic_only: bool = False,
    conversation_type: Literal["basic", "cot"] | None = None,
    reasoning_style: Literal["freetext", "agent"] | None = None,
    agent_mode: Literal["single_turn", "multi_turn"] | None = None,
    cloud_upload: Literal["all", "dataset", "graph", "none"] | None = None,
    tui: Literal["rich", "simple"] = "rich",
    checkpoint_interval: int | None = None,
    checkpoint_path: str | None = None,
    resume: bool = False,
    retry_failed: bool = False,
    overwrite: bool = False,
    trace_prompt: bool = False,
    trace_prompt_file: str | None = None,
    verbose: bool = False,
    dry_run: bool = False,
    run_report: str | None = None,
) -> None:
    """Generate training data from a YAML configuration file or CLI parameters."""
    if trace_prompt_file and not trace_prompt:
        raise click.UsageError("--trace-prompt-file requires --trace-prompt")
    if retry_failed and dry_run:
        raise click.UsageError(
            "--retry-failed cannot be combined with --dry-run; retry requires loading a checkpoint"
        )
    click.get_current_context().with_resource(
        prompt_tracing(
            enabled=trace_prompt, path=trace_prompt_file, verbose=verbose, dry_run=dry_run
        )
    )
    click.get_current_context().with_resource(output_session())
    usage_tracker = TokenUsageTracker()
    click.get_current_context().with_resource(track_token_usage(usage_tracker))
    run_metrics = RunReport() if run_report is not None and not dry_run else None
    click.get_current_context().with_resource(reporting(run_metrics))
    run_status = "failed"
    report_ready = False
    default_report_path = run_report == ""
    # Handle deprecated --agent-mode flag
    if agent_mode == "multi_turn":
        click.echo(
            "Error: --agent-mode multi_turn is deprecated and no longer supported. "
            "Omit --agent-mode and the default supported agent mode will be used.",
            err=True,
        )
        sys.exit(1)
    elif agent_mode == "single_turn":
        click.echo(
            "Note: --agent-mode single_turn is deprecated. "
            "Single-turn agent mode is now implicit when tools are configured."
        )

    set_trace_debug(debug)
    trace(
        "cli_generate",
        {
            "mode": mode,
            "has_config": config_file is not None,
            "provider": provider,
            "model": model,
        },
    )

    try:
        # Parse num_samples from CLI string (could be int, "auto", or "50%")
        parsed_num_samples = parse_num_samples(num_samples)

        options = GenerateOptions(
            config_file=config_file,
            output_system_prompt=output_system_prompt,
            topic_prompt=topic_prompt,
            topics_system_prompt=topics_system_prompt,
            generation_system_prompt=generation_system_prompt,
            topics_save_as=topics_save_as,
            topics_load=topics_load,
            output_save_as=output_save_as,
            provider=provider,
            model=model,
            temperature=temperature,
            degree=degree,
            depth=depth,
            num_samples=parsed_num_samples,
            batch_size=batch_size,
            base_url=base_url,
            include_system_message=include_system_message,
            mode=mode,
            debug=debug,
            topic_only=topic_only,
            conversation_type=conversation_type,
            reasoning_style=reasoning_style,
            agent_mode=agent_mode,
            cloud_upload=cloud_upload,
            tui=tui,
            checkpoint_interval=checkpoint_interval,
            checkpoint_path=checkpoint_path,
            resume=resume,
            retry_failed=retry_failed,
            overwrite=overwrite,
            trace_prompt=trace_prompt,
            trace_prompt_file=trace_prompt_file,
            verbose=verbose,
            dry_run=dry_run,
        )
    except (PydanticValidationError, ValueError) as error:
        handle_error(click.get_current_context(), ConfigurationError(str(error)))
        return

    try:
        # Configure TUI before any output
        configure_tui("simple" if dry_run else options.tui)
        tui = get_tui()  # type: ignore

        # Show initialization header
        tui.info("Initializing DeepFabric...")  # type: ignore
        print()

        preparation = _load_and_prepare_generation_context(options, skip_path_validation=topic_only)

        checkpoint_dir = ""
        if run_metrics is not None:
            options.run_report_path = run_report or str(
                Path(options.output_save_as or preparation.config.output.save_as).with_suffix(
                    ".report.json"
                )
            )
        if not dry_run:
            checkpoint_dir = _prepare_output_destinations(preparation, options)

        if run_metrics is not None:
            dataset_path = options.output_save_as or preparation.config.output.save_as
            run_report = run_report or str(Path(dataset_path).with_suffix(".report.json"))
            topics_path = (
                options.topics_save_as
                or preparation.config.topics.save_as
                or (
                    "topic_graph.json"
                    if preparation.config.topics.mode == "graph"
                    else "topic_tree.jsonl"
                )
            )
            protected_paths = [
                config_file,
                options.topics_load,
                dataset_path,
                topics_path,
                get_prompt_trace().path if get_prompt_trace() else None,
                *[
                    str(
                        Path(checkpoint_dir)
                        / f"{Path(preparation.config.output.save_as).stem}{suffix}"
                    )
                    for suffix in (
                        CHECKPOINT_METADATA_SUFFIX,
                        CHECKPOINT_SAMPLES_SUFFIX,
                        CHECKPOINT_FAILURES_SUFFIX,
                    )
                ],
            ]
            report_path = Path(run_report).expanduser()
            if any(
                path and refer_to_same_file(Path(path).expanduser(), report_path)
                for path in protected_paths
            ):
                raise ConfigurationError(
                    "--run-report must differ from input, dataset, topic and prompt-trace paths"
                )
            run_metrics.prepare_path(run_report)
            report_ready = True
            params = preparation.config.get_generation_params(**preparation.generation_overrides)
            run_metrics.metadata.update(
                config=file_reference(config_file),
                topics=file_reference(options.topics_load),
                output_path=str(Path(dataset_path).resolve()),
                topic_only=topic_only,
                resume_requested=resume,
                num_samples=preparation.num_samples,
                concurrency=preparation.batch_size,
                prompt_templates=template_manifest(
                    params["prompt_templates"], params["prompt_template"]
                ),
                topic_prompt_templates=template_manifest(
                    preparation.config.topics.prompt_templates
                ),
                settings={
                    key: params.get(key)
                    for key in (
                        "provider",
                        "model_name",
                        "temperature",
                        "max_tokens",
                        "max_retries",
                        "sample_retries",
                        "topic_sample_mode",
                        "shared_scope",
                        "seed_field",
                    )
                },
            )
        if dry_run:
            asyncio.run(
                preview_generation(
                    preparation.config,
                    topics_overrides=preparation.topics_overrides,
                    generation_overrides=preparation.generation_overrides,
                    topic_only=topic_only,
                    topics_load=options.topics_load,
                    num_samples=preparation.num_samples,
                )
            )
            return

        if run_metrics is not None:
            run_metrics.metadata["topics"] = file_reference(options.topics_load)

        topic_model = options.prepared_topics or _initialize_topic_model(
            preparation=preparation,
            options=options,
        )

        if topic_only:
            run_status = "completed"
            # Cloud upload for topic-only mode (graph only, no dataset)
            _trigger_cloud_upload(
                preparation=preparation,
                options=options,
                dataset_path=None,
            )
            return

        _run_generation(
            preparation=preparation,
            topic_model=topic_model,
            options=options,
            checkpoint_dir=checkpoint_dir,
        )
        run_status = "completed"

    except ConfigurationError as e:
        handle_error(click.get_current_context(), e)
    except ProviderBlockedError as e:
        run_status = "stopped"
        get_tui().error(str(e))
        sys.exit(1)
    except Exception as e:
        tui = get_tui()  # type: ignore
        tui.error(f"Unexpected error: {str(e)}")  # type: ignore
        sys.exit(1)
    finally:
        if not dry_run:
            if usage_tracker.accounting is not None:
                get_tui().info("Token usage for this invocation")
            _report_token_usage(usage_tracker)
            report_saved = run_metrics is None
            if run_metrics is not None and report_ready:
                try:
                    if default_report_path and options.output_save_as:
                        run_report = str(Path(options.output_save_as).with_suffix(".report.json"))
                    if options.output_save_as:
                        run_metrics.metadata["output_path"] = str(
                            Path(options.output_save_as).resolve()
                        )
                    actual_report = run_metrics.write(
                        run_report, usage_tracker.snapshot(), run_status
                    )
                except OSError as error:
                    get_tui().warning(f"Could not save run report: {error}")
                    run_status = "failed"
                else:
                    report_saved = True
                    get_tui().info(f"Run report saved to {actual_report}")
            cleanup = getattr(usage_tracker, "checkpoint_cleanup", None)
            if cleanup is not None:
                if report_saved:
                    try:
                        cleanup.clear_checkpoint()
                        get_tui().info("Checkpoint files cleaned up after successful generation")
                    except OSError as error:
                        get_tui().warning(f"Failed to clean up checkpoint files: {error}")
                else:
                    get_tui().warning(
                        "Keeping checkpoint files because the requested report was not saved."
                    )
            if run_status == "failed" and report_ready:
                sys.exit(1)


@cli.command("upload-hf")
@click.argument("dataset_file", type=click.Path(exists=True))
@click.option(
    "--repo",
    required=True,
    help="Hugging Face repository (e.g., username/dataset-name)",
)
@click.option(
    "--token",
    help="Hugging Face API token (can also be set via HF_TOKEN env var)",
)
@click.option(
    "--tags",
    multiple=True,
    help="Tags for the dataset (can be specified multiple times)",
)
def upload_hf(
    dataset_file: str,
    repo: str,
    token: str | None = None,
    tags: list[str] | None = None,
) -> None:
    """Upload a dataset to Hugging Face Hub."""
    trace("cli_upload_hf", {"has_tags": len(tags) > 0 if tags else False})

    try:
        # Get token from CLI arg or env var
        token = token or os.getenv("HF_TOKEN")
        if not token:
            handle_error(
                click.get_current_context(),
                ValueError("Hugging Face token not provided. Set via --token or HF_TOKEN env var."),
            )

        # Lazy import to avoid slow startup when not using HF features
        from .hf_hub import HFUploader  # noqa: PLC0415

        uploader = HFUploader(token)
        result = uploader.push_to_hub(str(repo), dataset_file, tags=list(tags) if tags else [])

        tui = get_tui()
        if result["status"] == "success":
            tui.success(result["message"])
        else:
            tui.error(result["message"])
            sys.exit(1)

    except Exception as e:
        tui = get_tui()
        tui.error(f"Error uploading to Hugging Face Hub: {str(e)}")
        sys.exit(1)


@cli.command("upload-kaggle")
@click.argument("dataset_file", type=click.Path(exists=True))
@click.option(
    "--handle",
    required=True,
    help="Kaggle dataset handle (e.g., username/dataset-name)",
)
@click.option(
    "--username",
    help="Kaggle username (can also be set via KAGGLE_USERNAME env var)",
)
@click.option(
    "--key",
    help="Kaggle API key (can also be set via KAGGLE_KEY env var)",
)
@click.option(
    "--tags",
    multiple=True,
    help="Tags for the dataset (can be specified multiple times)",
)
@click.option(
    "--version-notes",
    help="Version notes for the dataset update",
)
@click.option(
    "--description",
    help="Description for the dataset",
)
def upload_kaggle(
    dataset_file: str,
    handle: str,
    username: str | None = None,
    key: str | None = None,
    tags: list[str] | None = None,
    version_notes: str | None = None,
    description: str | None = None,
) -> None:
    """Upload a dataset to Kaggle."""
    trace("cli_upload_kaggle", {"has_tags": len(tags) > 0 if tags else False})

    try:
        # Get credentials from CLI args or env vars
        username = username or os.getenv("KAGGLE_USERNAME")
        key = key or os.getenv("KAGGLE_KEY")

        if not username or not key:
            handle_error(
                click.get_current_context(),
                ValueError(
                    "Kaggle credentials not provided. "
                    "Set via --username/--key or KAGGLE_USERNAME/KAGGLE_KEY env vars."
                ),
            )

        # Lazy import to avoid slow startup when not using Kaggle features
        from .kaggle_hub import KaggleUploader  # noqa: PLC0415

        uploader = KaggleUploader(username, key)
        result = uploader.push_to_hub(
            str(handle),
            dataset_file,
            tags=list(tags) if tags else [],
            version_notes=version_notes,
            description=description,
        )

        tui = get_tui()
        if result["status"] == "success":
            tui.success(result["message"])
        else:
            tui.error(result["message"])
            sys.exit(1)

    except Exception as e:
        tui = get_tui()
        tui.error(f"Error uploading to Kaggle: {str(e)}")
        sys.exit(1)


# DeepFabric Cloud upload command group
@click.group()
def upload() -> None:
    """Upload datasets and graphs to DeepFabric Cloud."""
    pass


def _upload_to_cloud(
    file: str,
    resource_type: Literal["dataset", "graph"],
    handle: str | None,
    name: str | None,
    description: str | None,
    tags: list[str] | None,
    config_file: str | None,
) -> None:
    """Shared helper for uploading datasets and graphs to DeepFabric Cloud.

    Args:
        file: Path to the file to upload
        resource_type: Either "dataset" or "graph"
        handle: Resource handle (e.g., username/resource-name)
        name: Display name for the resource
        description: Description for the resource
        tags: Tags for the resource (only used for datasets)
        config_file: Path to config file with upload settings
    """
    # Lazy imports to avoid slow startup
    import httpx  # noqa: PLC0415

    from .auth import DEFAULT_API_URL  # noqa: PLC0415
    from .cloud_upload import (  # noqa: PLC0415
        _get_user_friendly_error,
        build_urls,
        derive_frontend_url,
        derive_name_and_slug,
        ensure_authenticated,
        get_current_user,
        upload_dataset,
        upload_topic_graph,
    )

    tui = get_tui()
    config_key = resource_type  # "dataset" or "graph"
    url_resource_type = "datasets" if resource_type == "dataset" else "graphs"

    # Load handle from config if not provided via CLI
    final_handle = handle
    final_description = description or ""
    final_tags = list(tags) if tags else []

    if config_file:
        config = DeepFabricConfig.from_yaml(config_file)
        cloud_config = config.get_deepfabric_cloud_config()
        if not final_handle:
            final_handle = cloud_config.get(config_key)
        if not description and cloud_config.get("description"):
            final_description = cloud_config.get("description", "")
        if resource_type == "dataset" and not tags and cloud_config.get("tags"):
            final_tags = cloud_config.get("tags", [])

    # Ensure authenticated
    if not ensure_authenticated(DEFAULT_API_URL, headless=False):
        tui.error("Authentication required. Run 'deepfabric auth login' first.")
        sys.exit(1)

    # Derive name and slug from filename if not provided
    default_name, default_slug = derive_name_and_slug(file)
    final_name = name or default_name

    # Use slug from handle if provided, otherwise use derived slug
    if final_handle and "/" in final_handle:
        final_slug = final_handle.split("/")[-1]
    else:
        final_slug = final_handle or default_slug

    tui.info(f"Uploading {resource_type} '{final_name}'...")

    try:
        # Call the appropriate upload function
        if resource_type == "dataset":
            result = upload_dataset(
                dataset_path=file,
                name=final_name,
                slug=final_slug,
                description=final_description,
                tags=final_tags,
                api_url=DEFAULT_API_URL,
            )
            resource_id = result.get("dataset_id") or result.get("id")
        else:
            result = upload_topic_graph(
                graph_path=file,
                name=final_name,
                description=final_description,
                slug=final_slug,
                api_url=DEFAULT_API_URL,
            )
            resource_id = result.get("id")

        # Display success message
        tui.success(f"{resource_type.capitalize()} '{final_name}' uploaded successfully!")

        # Display URL if available
        if resource_id:
            user_info = get_current_user(DEFAULT_API_URL)
            username = user_info.get("username") if user_info else None
            frontend_url = derive_frontend_url(DEFAULT_API_URL)
            public_url, internal_url = build_urls(
                url_resource_type, resource_id, final_slug, username, frontend_url
            )
            tui.info(f"View at: {public_url or internal_url}")

    except httpx.HTTPStatusError as e:
        error_msg = _get_user_friendly_error(e)
        if "already exists" in error_msg.lower():
            tui.error(
                f"A {resource_type} with slug '{final_slug}' already exists. "
                "Use a different --handle value."
            )
        else:
            tui.error(f"Error uploading {resource_type}: {error_msg}")
        sys.exit(1)
    except Exception as e:
        tui.error(f"Error uploading {resource_type}: {str(e)}")
        sys.exit(1)


@upload.command("dataset")
@click.argument("file", type=click.Path(exists=True))
@click.option("--handle", help="Dataset handle (e.g., username/dataset-name)")
@click.option("--name", help="Display name for the dataset")
@click.option("--description", help="Description for the dataset")
@click.option(
    "--tags", multiple=True, help="Tags for the dataset (can be specified multiple times)"
)
@click.option(
    "--config",
    "config_file",
    type=click.Path(exists=True),
    help="Config file with upload settings",
)
def upload_dataset_cmd(
    file: str,
    handle: str | None,
    name: str | None,
    description: str | None,
    tags: tuple[str, ...],
    config_file: str | None,
) -> None:
    """Upload a dataset to DeepFabric Cloud.

    FILE is the path to the JSONL dataset file.

    Examples:

        deepfabric upload dataset my-dataset.jsonl --handle myuser/my-dataset

        deepfabric upload dataset output.jsonl --config config.yaml
    """
    trace(
        "cli_upload_dataset",
        {"has_config": config_file is not None, "has_handle": handle is not None},
    )
    _upload_to_cloud(
        file=file,
        resource_type="dataset",
        handle=handle,
        name=name,
        description=description,
        tags=list(tags) if tags else None,
        config_file=config_file,
    )


@upload.command("graph")
@click.argument("file", type=click.Path(exists=True))
@click.option("--handle", help="Graph handle (e.g., username/graph-name)")
@click.option("--name", help="Display name for the graph")
@click.option("--description", help="Description for the graph")
@click.option(
    "--config",
    "config_file",
    type=click.Path(exists=True),
    help="Config file with upload settings",
)
def upload_graph_cmd(
    file: str,
    handle: str | None,
    name: str | None,
    description: str | None,
    config_file: str | None,
) -> None:
    """Upload a topic graph to DeepFabric Cloud.

    FILE is the path to the JSON graph file.

    Examples:

        deepfabric upload graph topic_graph.json --handle myuser/my-graph

        deepfabric upload graph graph.json --config config.yaml
    """
    trace(
        "cli_upload_graph",
        {"has_config": config_file is not None, "has_handle": handle is not None},
    )
    _upload_to_cloud(
        file=file,
        resource_type="graph",
        handle=handle,
        name=name,
        description=description,
        tags=None,
        config_file=config_file,
    )


@cli.command()
@click.argument("graph_file", type=click.Path(exists=True))
@click.option(
    "--output",
    "-o",
    required=True,
    help="Output SVG file path",
)
def visualize(graph_file: str, output: str) -> None:
    """Visualize a topic graph as an SVG file."""
    try:
        # Load the graph
        with open(graph_file) as f:
            import json  # noqa: PLC0415

            graph_data = json.load(f)

        # Create a minimal Graph object for visualization
        # We need to get the args from somewhere - for now, use defaults
        from .constants import (  # noqa: PLC0415
            TOPIC_GRAPH_DEFAULT_DEGREE,
            TOPIC_GRAPH_DEFAULT_DEPTH,
        )

        # Create parameters for Graph instantiation
        graph_params = {
            "topic_prompt": "placeholder",  # Not needed for visualization
            "model_name": "placeholder/model",  # Not needed for visualization
            "degree": graph_data.get("degree", TOPIC_GRAPH_DEFAULT_DEGREE),
            "depth": graph_data.get("depth", TOPIC_GRAPH_DEFAULT_DEPTH),
            "temperature": 0.7,  # Default, not used for visualization
        }

        # Use the Graph.from_json method to properly load the graph structure
        import tempfile  # noqa: PLC0415

        # Create a temporary file with the graph data and use from_json
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp_file:
            json.dump(graph_data, tmp_file)
            temp_path = tmp_file.name

        try:
            graph = Graph.from_json(temp_path, graph_params)
        finally:
            import os  # noqa: PLC0415

            os.unlink(temp_path)

        # Visualize the graph
        graph.visualize(output)
        tui = get_tui()
        tui.success(f"Graph visualization saved to: {output}.svg")

    except Exception as e:
        tui = get_tui()
        tui.error(f"Error visualizing graph: {str(e)}")
        sys.exit(1)


@cli.command()
@click.argument("config_file", type=click.Path(exists=True))
@click.option(
    "--check-api/--no-check-api",
    default=True,
    help="Validate API keys by making test calls (default: enabled)",
)
def validate(config_file: str, check_api: bool) -> None:  # noqa: PLR0912
    """Validate a DeepFabric configuration file."""
    try:
        # Try to load the configuration
        config = DeepFabricConfig.from_yaml(config_file)

        # Check required sections
        errors = []
        warnings = []

        # Check for system prompt
        if not config.generation.system_prompt:
            warnings.append("No generation.system_prompt defined")

        # Check topics configuration
        if not config.topics.prompt:
            errors.append("topics.prompt is required")

        # Check output configuration
        if not config.output.save_as:
            warnings.append("No output.save_as path defined for dataset")

        # Report results
        tui = get_tui()
        if errors:
            tui.error("Configuration validation failed:")
            for error in errors:
                tui.console.print(f"  - {error}", style="red")
            sys.exit(1)

        if warnings:
            tui.console.print("Warnings:", style="yellow bold")
            for warning in warnings:
                tui.warning(warning)
            tui.console.print()

        # Print configuration summary
        tui.console.print("Configuration Summary:", style="cyan bold")

        # Topics summary with estimated paths
        depth = config.topics.depth
        degree = config.topics.degree
        # Estimated paths = degree^depth (each level branches by degree)
        estimated_paths = degree**depth
        tui.info(
            f"Topics: mode={config.topics.mode}, depth={depth}, degree={degree}, "
            f"estimated_paths={estimated_paths} ({degree}^{depth})"
        )

        # Output summary with topic allocation information
        num_samples = config.output.num_samples
        batch_size = config.output.batch_size

        # Show output configuration
        output_info = f"Output: num_samples={num_samples}, concurrency={batch_size}"
        if config.output.checkpoint:
            checkpoint = config.output.checkpoint
            output_info += f", checkpoint_interval={checkpoint.interval}"
        tui.info(output_info)

        if config.topics.mode == "graph":
            tui.info(
                "  → Graph topic count is an estimate; allocation uses actual non-root unique nodes"
            )
        if isinstance(num_samples, int):
            base, extra = divmod(num_samples, estimated_paths)
            tui.info(
                f"  → Estimated one-pass allocation: base quota {base}; {extra} topics receive one extra"
            )
        elif num_samples == "auto":
            tui.info(
                "  → One sample per actual unique topic; count resolved after loading/building topics"
            )
        else:
            tui.info("  → Allocation calculated at runtime from actual unique topics")

        if config.huggingface:
            hf_config = config.get_huggingface_config()
            tui.info(f"Hugging Face: repo={hf_config.get('repository', 'not set')}")

        if config.kaggle:
            kaggle_config = config.get_kaggle_config()
            tui.info(f"Kaggle: handle={kaggle_config.get('handle', 'not set')}")

        # Check path writability
        tui.console.print("\nPath Writability:", style="cyan bold")
        path_errors = []

        # Check topics.save_as if configured
        if config.topics.save_as:
            is_writable, error_msg = check_path_writable(config.topics.save_as, "topics.save_as")
            if is_writable:
                tui.success(f"topics.save_as: {config.topics.save_as}")
            else:
                path_errors.append(error_msg)
                tui.error(f"topics.save_as: {error_msg}")

        # Check output.save_as
        if config.output.save_as:
            is_writable, error_msg = check_path_writable(config.output.save_as, "output.save_as")
            if is_writable:
                tui.success(f"output.save_as: {config.output.save_as}")
            else:
                path_errors.append(error_msg)
                tui.error(f"output.save_as: {error_msg}")

        # Check checkpoint directory if enabled
        if config.output.checkpoint:
            checkpoint_path = config.output.checkpoint.path or get_checkpoint_dir(config_file)
            is_writable, error_msg = check_dir_writable(checkpoint_path, "checkpoint directory")
            if is_writable:
                tui.success(f"checkpoint directory: {checkpoint_path}")
            else:
                path_errors.append(error_msg)
                tui.error(f"checkpoint directory: {error_msg}")

        if path_errors:
            tui.console.print()
            tui.error("Some paths are not writable. Fix permissions or choose different paths.")
            sys.exit(1)

        # Validate API keys if requested
        if check_api:
            tui.console.print("\nAPI Keys:", style="cyan bold")
            try:
                _validate_api_keys(config)
            except ConfigurationError as e:
                tui.error(str(e))
                sys.exit(1)
        else:
            tui.console.print("\nSkipping API key validation (use --check-api to enable)")

        # Final success message
        tui.console.print()
        tui.success("Configuration is valid")

    except FileNotFoundError:
        handle_error(
            click.get_current_context(),
            ValueError(f"Config file not found: {config_file}"),
        )
    except yaml.YAMLError as e:
        handle_error(
            click.get_current_context(),
            ValueError(f"Invalid YAML in config file: {str(e)}"),
        )
    except Exception as e:
        handle_error(
            click.get_current_context(),
            ValueError(f"Error validating config file: {str(e)}"),
        )


@cli.command()
def info() -> None:
    """Show DeepFabric version and configuration information."""
    try:
        import importlib.metadata  # noqa: PLC0415

        # Get version
        try:
            version = importlib.metadata.version("deepfabric")
        except importlib.metadata.PackageNotFoundError:
            version = "development"

        tui = get_tui()
        header = tui.create_header(
            f"DeepFabric v{version}",
            "Large Scale Topic based Synthetic Data Generation",
        )
        tui.console.print(header)

        tui.console.print("\nAvailable Commands:", style="cyan bold")
        commands = [
            ("generate", "Generate training data from configuration"),
            ("validate", "Validate a configuration file"),
            ("visualize", "Create SVG visualization of a topic graph"),
            ("upload-hf", "Upload dataset to Hugging Face Hub"),
            ("upload-kaggle", "Upload dataset to Kaggle"),
            ("evaluate", "Evaluate a fine-tuned model on tool-calling tasks"),
            ("import-tools", "Import tool definitions from external sources"),
            ("info", "Show this information"),
        ]
        for cmd, desc in commands:
            tui.console.print(f"  [cyan]{cmd}[/cyan] - {desc}")

        tui.console.print("\nEnvironment Variables:", style="cyan bold")
        env_vars = [
            ("OPENAI_API_KEY", "OpenAI API key"),
            ("ANTHROPIC_API_KEY", "Anthropic API key"),
            ("HF_TOKEN", "Hugging Face API token"),
        ]
        for var, desc in env_vars:
            tui.console.print(f"  [yellow]{var}[/yellow] - {desc}")

        tui.console.print(
            "\nFor more information, visit: [link]https://github.com/nolabs-ai/deepfabric[/link]"
        )

    except Exception as e:
        tui = get_tui()
        tui.error(f"Error getting info: {str(e)}")
        sys.exit(1)


@cli.command()
@click.argument("model_path", type=click.Path())
@click.argument("dataset_path", type=click.Path(exists=True))
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    help="Path to save evaluation results (JSON)",
)
@click.option(
    "--adapter-path",
    type=click.Path(),
    help="Path to PEFT/LoRA adapter (for adapter-based fine-tuning)",
)
@click.option(
    "--batch-size",
    type=int,
    default=1,
    help="Batch size for evaluation",
)
@click.option(
    "--max-samples",
    type=int,
    help="Maximum number of samples to evaluate (default: all)",
)
@click.option(
    "--temperature",
    type=float,
    default=0.7,
    help="Sampling temperature",
)
@click.option(
    "--max-tokens",
    type=int,
    default=2048,
    help="Maximum tokens to generate",
)
@click.option(
    "--top-p",
    type=float,
    default=0.9,
    help="Nucleus sampling top-p",
)
@click.option(
    "--backend",
    type=click.Choice(["transformers", "ollama"]),
    default="transformers",
    help="Inference backend to use",
)
@click.option(
    "--device",
    type=str,
    help="Device to use (cuda, cpu, mps, etc.) - only for transformers backend",
)
@click.option(
    "--no-save-predictions",
    is_flag=True,
    help="Don't save individual predictions to output file",
)
def evaluate(
    model_path: str,
    dataset_path: str,
    output: str | None,
    adapter_path: str | None,
    batch_size: int,
    max_samples: int | None,
    temperature: float,
    max_tokens: int,
    top_p: float,
    backend: str,
    device: str | None,
    no_save_predictions: bool,
):
    """Evaluate a fine-tuned model on tool-calling tasks.

    MODEL_PATH: Path to base model or fine-tuned model (local directory or HuggingFace Hub ID)

    DATASET_PATH: Path to evaluation dataset (JSONL format)

    Typical workflow:

        # Full fine-tuning: evaluate checkpoint
        deepfabric evaluate ./checkpoints/final ./eval.jsonl --output results.json

        # LoRA/PEFT: evaluate adapter on base model
        deepfabric evaluate unsloth/Qwen3-4B-Instruct ./eval.jsonl \\
            --adapter-path ./lora_model \\
            --output results.json

        # Quick evaluation during development
        deepfabric evaluate ./my-model ./eval.jsonl --max-samples 50

        # Evaluate HuggingFace model
        deepfabric evaluate username/model-name ./eval.jsonl \\
            --temperature 0.5 \\
            --device cuda
    """
    tui = get_tui()

    try:
        from typing import Literal, cast  # noqa: PLC0415

        from .evaluation import EvaluatorConfig, InferenceConfig  # noqa: PLC0415
        from .evaluation.evaluator import Evaluator  # noqa: PLC0415

        # Create inference configuration
        inference_config = InferenceConfig(
            model=model_path,
            adapter_path=adapter_path,
            backend=cast(Literal["transformers", "ollama"], backend),
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            device=device,
            batch_size=batch_size,
        )

        # Create evaluator configuration
        evaluator_config = EvaluatorConfig(
            dataset_path=dataset_path,
            output_path=output,
            inference_config=inference_config,
            batch_size=batch_size,
            max_samples=max_samples,
            save_predictions=not no_save_predictions,
            metric_weights={
                "accuracy": 1.0,
                "exact_match": 1.0,
                "f1_score": 0.5,
            },
            evaluators=["tool_calling"],
            reporters=["console", "json"] if output else ["console"],
            cloud_api_key=os.getenv("OPENAI_API_KEY"),
        )

        # Display configuration
        tui.console.print("\n[bold]Evaluation Configuration:[/bold]")
        tui.console.print(f"  Model: {model_path}")
        tui.console.print(f"  Backend: {backend}")
        if adapter_path:
            tui.console.print(f"  Adapter: {adapter_path}")
        tui.console.print(f"  Dataset: {dataset_path}")
        if output:
            tui.console.print(f"  Output: {output}")
        tui.console.print(f"  Batch size: {batch_size}")
        if max_samples:
            tui.console.print(f"  Max samples: {max_samples}")
        tui.console.print(f"  Temperature: {temperature}")
        tui.console.print(f"  Max tokens: {max_tokens}")
        if device and backend == "transformers":
            tui.console.print(f"  Device: {device}")
        tui.console.print()

        # Create evaluator and run evaluation
        tui.console.print("[bold blue]Loading model...[/bold blue]")
        tui.console.print(
            "[dim]This may take several minutes for large models (downloading + loading into memory)[/dim]"
        )
        evaluator = Evaluator(evaluator_config)
        tui.console.print("[green]Model loaded successfully![/green]\n")

        # Track evaluation start
        trace(
            "evaluation_started",
            {
                "model_path": model_path,
                "backend": backend,
                "has_adapter": adapter_path is not None,
                "dataset_path": dataset_path,
                "batch_size": batch_size,
                "max_samples": max_samples,
                "temperature": temperature,
            },
        )

        try:
            result = evaluator.evaluate()

            # Print summary
            evaluator.print_summary(result.metrics)

            if output:
                tui.console.print(f"\n[green]Full results saved to {output}[/green]")

        finally:
            evaluator.cleanup()

    except FileNotFoundError as e:
        trace(
            "evaluation_failed",
            {
                "model_path": model_path,
                "backend": backend,
                "dataset_path": dataset_path,
                "error_type": "FileNotFoundError",
            },
        )
        handle_error(click.get_current_context(), e)
    except ValueError as e:
        trace(
            "evaluation_failed",
            {
                "model_path": model_path,
                "backend": backend,
                "dataset_path": dataset_path,
                "error_type": "ValueError",
            },
        )
        handle_error(click.get_current_context(), e)
    except Exception as e:
        trace(
            "evaluation_failed",
            {
                "model_path": model_path,
                "backend": backend,
                "dataset_path": dataset_path,
                "error_type": type(e).__name__,
            },
        )
        handle_error(click.get_current_context(), e)


# Register the auth and upload command groups
# EXPERIMENTAL: Only enable cloud features if explicitly opted in
if get_bool_env("EXPERIMENTAL_DF"):
    cli.add_command(auth_group)
    cli.add_command(upload)


@cli.command("import-tools")
@click.option(
    "--transport",
    type=click.Choice(["stdio", "http"]),
    required=True,
    help="MCP transport type: stdio (subprocess) or http (Streamable HTTP)",
)
@click.option(
    "--command",
    "-c",
    help="Shell command to launch MCP server (required for stdio transport)",
)
@click.option(
    "--endpoint",
    "-e",
    help="HTTP endpoint URL for MCP server (required for http transport)",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    help="Output file path (.json or .yaml). Optional if --spin is used.",
)
@click.option(
    "--spin",
    "-s",
    "spin_endpoint",
    help="Spin server URL to push tools to (e.g., http://localhost:3000)",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["deepfabric", "openai"]),
    default="deepfabric",
    help="Output format: deepfabric (native) or openai (TRL compatible)",
)
@click.option(
    "--env",
    multiple=True,
    help="Environment variables for stdio (format: KEY=VALUE, can be repeated)",
)
@click.option(
    "--header",
    multiple=True,
    help="HTTP headers for authentication (format: KEY=VALUE, can be repeated)",
)
@click.option(
    "--timeout",
    type=float,
    default=30.0,
    help="Request timeout in seconds (default: 30)",
)
def import_tools(
    transport: str,
    command: str | None,
    endpoint: str | None,
    output: str | None,
    spin_endpoint: str | None,
    output_format: str,
    env: tuple[str, ...],
    header: tuple[str, ...],
    timeout: float,
) -> None:
    """Import tool definitions from an MCP (Model Context Protocol) server.

    This command connects to an MCP server, fetches available tools via the
    tools/list method, and either saves them to a file or pushes them to a
    Spin server (or both).

    Supports both MCP transport types:

    \b
    STDIO: Launches the MCP server as a subprocess
      deepfabric import-tools --transport stdio \\
        --command "npx -y @modelcontextprotocol/server-filesystem /tmp" \\
        --output tools.json

    \b
    HTTP: Connects to a running MCP server via HTTP
      deepfabric import-tools --transport http \\
        --endpoint "http://localhost:3000/mcp" \\
        --output tools.json

    \b
    Push directly to Spin server:
      deepfabric import-tools --transport stdio \\
        --command "npx -y figma-developer-mcp --stdio" \\
        --env "FIGMA_API_KEY=your-key" \\
        --spin http://localhost:3000

    \b
    Both save to file and push to Spin:
      deepfabric import-tools --transport stdio \\
        --command "your-mcp-server" \\
        --output tools.json \\
        --spin http://localhost:3000
    """
    tui = get_tui()

    # Validate that at least one output is specified
    if not output and not spin_endpoint:
        tui.error("At least one of --output or --spin is required")
        sys.exit(1)

    def parse_key_value_pairs(pairs: tuple[str, ...], pair_type: str) -> dict[str, str]:
        """Parse a tuple of 'KEY=VALUE' strings into a dictionary."""
        result: dict[str, str] = {}
        for p in pairs:
            if "=" not in p:
                tui.error(f"Invalid {pair_type} format: {p} (expected KEY=VALUE)")
                sys.exit(1)
            key, value = p.split("=", 1)
            result[key] = value
        return result

    env_dict = parse_key_value_pairs(env, "env")
    header_dict = parse_key_value_pairs(header, "header")

    # Validate transport-specific options
    if transport == "stdio" and not command:
        tui.error("--command is required for stdio transport")
        sys.exit(1)
    if transport == "http" and not endpoint:
        tui.error("--endpoint is required for http transport")
        sys.exit(1)

    try:
        # Lazy import to avoid slow startup
        from typing import Literal, cast  # noqa: PLC0415

        from .tools.mcp_client import (  # noqa: PLC0415
            fetch_and_push_to_spin,
            fetch_tools_from_mcp,
            save_tools_to_file,
        )

        tui.info(f"Connecting to MCP server via {transport}...")

        # If pushing to Spin, use the combined function
        if spin_endpoint:
            registry, spin_result = fetch_and_push_to_spin(
                transport=cast(Literal["stdio", "http"], transport),
                spin_endpoint=spin_endpoint,
                command=command,
                endpoint=endpoint,
                env=env_dict if env_dict else None,
                headers=header_dict if header_dict else None,
                timeout=timeout,
            )
            tui.success(f"Pushed {spin_result.loaded} tools to Spin server at {spin_endpoint}")
        else:
            # Just fetch without pushing to Spin
            registry = fetch_tools_from_mcp(
                transport=cast(Literal["stdio", "http"], transport),
                command=command,
                endpoint=endpoint,
                env=env_dict if env_dict else None,
                headers=header_dict if header_dict else None,
                timeout=timeout,
            )

        if not registry.tools:
            tui.warning("No tools found from MCP server")
            sys.exit(0)

        # Save to file if output path specified
        if output:
            save_tools_to_file(
                registry,
                output,
                output_format=cast(Literal["deepfabric", "openai"], output_format),
            )
            tui.success(f"Saved {len(registry.tools)} tools to {output}")

        # List the tools
        tui.console.print("\nImported tools:", style="cyan bold")
        for tool in registry.tools:
            param_count = len(tool.parameters)
            desc = tool.description[:60] if tool.description else "(no description)"
            tui.console.print(f"  - {tool.name} ({param_count} params): {desc}...")

    except Exception as e:
        tui.error(f"Failed to import tools: {str(e)}")
        sys.exit(1)


@cli.command("checkpoint-status")
@click.argument("config_file", type=click.Path(exists=True))
def checkpoint_status(config_file: str) -> None:
    """Show checkpoint status for a generation config.

    Displays the current state of any checkpoint files associated with
    the given configuration file, including progress, failures, and
    resume instructions.
    """
    tui = get_tui()

    try:
        config = DeepFabricConfig.from_yaml(config_file)
    except Exception as e:
        tui.error(f"Failed to load config: {e}")
        sys.exit(1)

    # Get checkpoint configuration
    checkpoint_config = config.get_checkpoint_config()
    output_config = config.get_output_config()
    save_as = output_config.get("save_as")

    if not save_as:
        tui.error("Config does not specify output.save_as - cannot determine checkpoint paths")
        sys.exit(1)

    metadata_path, samples_path, failures_path = build_checkpoint_file_paths(
        save_as, checkpoint_config.get("path"), config_path=config_file
    )

    # Check if checkpoint exists
    if not metadata_path.exists():
        tui.info(f"No checkpoint found at: {metadata_path}")
        tui.console.print()
        tui.info("To enable checkpointing, run:")
        tui.info(f"  deepfabric generate {config_file} --checkpoint-interval 10")
        return

    # Load and display checkpoint metadata
    try:
        with open(metadata_path) as f:
            metadata = json.load(f)
    except Exception as e:
        tui.error(f"Failed to read checkpoint metadata: {e}")
        sys.exit(1)

    # Count samples in checkpoint file
    checkpoint_sample_count = 0
    if samples_path.exists():
        with open(samples_path) as f:
            checkpoint_sample_count = sum(1 for line in f if line.strip())

    # Count failures
    checkpoint_failures = 0
    failure_details = []
    if failures_path.exists():
        with open(failures_path) as f:
            for raw_line in f:
                stripped = raw_line.strip()
                if stripped:
                    checkpoint_failures += 1
                    try:
                        failure = json.loads(stripped)
                        failure_details.append(failure)
                    except json.JSONDecodeError:
                        pass

    # Get target samples from config
    # num_samples is the total target, not per-batch. It can be int, "auto", or percentage like "50%"
    target_samples = output_config.get("num_samples", 0)
    # "auto" or percentage strings can't be resolved without topic model
    total_target = (metadata.get("plan") or {}).get(
        "target", 0 if isinstance(target_samples, str) else (target_samples or 0)
    )

    # Display status
    tui.console.print()
    tui.console.print(f"[bold]Checkpoint Status:[/bold] {metadata_path}")
    tui.console.print()

    # Progress
    progress_pct = (checkpoint_sample_count / total_target * 100) if total_target > 0 else 0
    tui.console.print(
        f"  [cyan]Progress:[/cyan]     {checkpoint_sample_count}/{total_target} samples ({progress_pct:.1f}%)"
    )
    tui.console.print(f"  [cyan]Failed:[/cyan]       {checkpoint_failures} samples")

    completed = metadata.get("completed", [])
    tui.console.print(f"  [cyan]Slots done:[/cyan]   {len(completed)}")
    plan = metadata.get("plan") or {}
    if plan.get("generation_mode") == "topic_allocation":
        tui.console.print(
            f"  [cyan]Allocation:[/cyan]   {plan['selected_topics']}/{plan['unique_topics']} topics, "
            f"base quota {plan['base_quota']}, {plan['remainder']} topics with one extra"
        )

    # Config info
    tui.console.print()
    tui.console.print(f"  [dim]Provider:[/dim]      {metadata.get('provider', 'unknown')}")
    tui.console.print(f"  [dim]Model:[/dim]         {metadata.get('model_name', 'unknown')}")
    tui.console.print(f"  [dim]Conv type:[/dim]     {metadata.get('conversation_type', 'unknown')}")
    if metadata.get("reasoning_style"):
        tui.console.print(f"  [dim]Reasoning:[/dim]     {metadata.get('reasoning_style')}")
    tui.console.print(f"  [dim]Last saved:[/dim]    {metadata.get('created_at', 'unknown')}")

    # Show topics file path if available
    topics_path = metadata.get("topics_file") or metadata.get("topics_save_as")
    if topics_path:
        topics_exists = Path(topics_path).exists()
        status = "[green]exists[/green]" if topics_exists else "[red]missing[/red]"
        tui.console.print(f"  [dim]Topics file:[/dim]  {topics_path} ({status})")

    # Show failed topics if any
    max_failures_to_show = 5
    max_error_length = 60
    if failure_details:
        tui.console.print()
        tui.console.print("[yellow]Failed Topics:[/yellow]")
        for failure in failure_details[:max_failures_to_show]:
            error_msg = failure.get("error", "Unknown error")
            # Truncate long error messages
            if len(error_msg) > max_error_length:
                error_msg = error_msg[: max_error_length - 3] + "..."
            tui.console.print(f"  - {error_msg}")
        if len(failure_details) > max_failures_to_show:
            remaining = len(failure_details) - max_failures_to_show
            tui.console.print(f"  ... and {remaining} more failures")

    if metadata.get("version") != CHECKPOINT_VERSION:
        tui.warning(version_error(metadata.get("version"), metadata_path))
        return

    # Resume instructions
    tui.console.print()
    checkpoint_interval_arg = metadata.get("checkpoint_interval", 10)
    tui.console.print("[green]Resume with:[/green]")
    tui.console.print(
        f"  deepfabric generate {config_file} --checkpoint-interval {checkpoint_interval_arg} --resume --num-samples {total_target}"
    )
    if metadata.get("total_failures", 0) > 0:
        tui.console.print("[green]Retry failed:[/green]")
        tui.console.print(
            f"  deepfabric generate {config_file} --checkpoint-interval {checkpoint_interval_arg} --resume --retry-failed --num-samples {total_target}"
        )


# Topic inspection command group
@click.group()
def topic() -> None:
    """Topic management commands."""
    pass


@topic.command("inspect")
@click.argument("file", type=click.Path(exists=True))
@click.option(
    "--level",
    "-l",
    type=int,
    default=None,
    help="Show topics at a specific depth level (0=root, 1=first children, etc.)",
)
@click.option(
    "--expand",
    "-e",
    type=int,
    default=None,
    is_flag=False,
    flag_value=-1,  # -1 means expand all levels
    help="Show subtopics in tree format. Use alone for all levels, or specify depth (e.g., --expand 2)",
)
@click.option(
    "--all",
    "-a",
    "show_all",
    is_flag=True,
    help="Show the entire tree structure with indentation",
)
@click.option(
    "--format",
    "-f",
    "output_format",
    type=click.Choice(["tree", "table", "json"]),
    default="tree",
    help="Output format (default: tree)",
)
@click.option(
    "--uuid",
    "-u",
    "show_uuid",
    is_flag=True,
    help="Show UUID/topic_id for each leaf node",
)
def topic_inspect(
    file: str,
    level: int | None,
    expand: int | None,
    show_all: bool,
    output_format: str,
    show_uuid: bool,
) -> None:
    """Inspect a topic tree or graph file.

    Displays metadata and structure of topic files generated by DeepFabric.
    Supports both Tree (JSONL) and Graph (JSON) formats with auto-detection.

    Examples:

    \b
        # Show file metadata and summary
        deepfabric topic inspect topic_tree.jsonl

    \b
        # Show topics at depth level 2 (just topic names)
        deepfabric topic inspect topic_tree.jsonl --level 2

    \b
        # Show level 2 topics and all subtopics (tree format)
        deepfabric topic inspect topic_tree.jsonl --level 2 --expand

    \b
        # Show level 2 topics and 1 sublevel only (tree format)
        deepfabric topic inspect topic_tree.jsonl --level 2 --expand 1

    \b
        # Show entire tree with indentation
        deepfabric topic inspect topic_graph.json --all

    \b
        # Output as JSON for scripting
        deepfabric topic inspect topic_tree.jsonl --format json

    \b
        # Show UUIDs for each leaf node
        deepfabric topic inspect topic_tree.jsonl --all --uuid
    """
    from .topic_inspector import inspect_topic_file  # noqa: PLC0415

    tui = get_tui()

    try:
        # Perform inspection
        result = inspect_topic_file(file, level=level, expand_depth=expand, show_all=show_all)

        # Handle JSON output format
        if output_format == "json":
            output = {
                "format": result.format,
                "source_file": result.source_file,
                "total_paths": result.total_paths,
                "max_depth": result.max_depth,
                "metadata": result.metadata,
            }
            if result.paths_at_level is not None:
                output["paths_at_level"] = result.paths_at_level
            if result.expanded_paths is not None:
                output["expanded_paths"] = result.expanded_paths
            if result.all_paths is not None:
                output["all_paths"] = result.all_paths
            tui.console.print_json(json.dumps(output))
            return

        # Rich output (tree or table format)
        _display_inspection_result(tui, result, output_format, level, expand, show_all, show_uuid)

    except FileNotFoundError as e:
        tui.error(str(e))
        sys.exit(1)
    except ValueError as e:
        tui.error(f"Invalid file: {e}")
        sys.exit(1)
    except Exception as e:
        tui.error(f"Error inspecting file: {e}")
        sys.exit(1)


def _display_inspection_result(
    tui: "DeepFabricTUI",
    result: "TopicInspectionResult",
    output_format: str,
    level: int | None,
    expand: int | None,
    show_all: bool,
    show_uuid: bool = False,
) -> None:
    """Display inspection result using rich formatting."""
    from rich.panel import Panel  # noqa: PLC0415
    from rich.table import Table  # noqa: PLC0415

    # Header with file info
    format_label = "Graph (JSON)" if result.format == "graph" else "Tree (JSONL)"

    tui.console.print()
    tui.console.print("[bold cyan]Topic Inspector[/bold cyan]")
    tui.console.print(f"[dim]{result.source_file}[/dim]")
    tui.console.print()

    # Statistics panel
    stats_table = Table(show_header=False, box=None, padding=(0, 1))
    stats_table.add_column(style="cyan", no_wrap=True)
    stats_table.add_column(style="white")

    stats_table.add_row("Format:", format_label)
    stats_table.add_row("Total Paths:", str(result.total_paths))
    stats_table.add_row("Max Depth:", str(result.max_depth))

    if result.metadata.get("root_topic"):
        root = result.metadata["root_topic"]
        if len(root) > 60:  # noqa: PLR2004
            root = root[:57] + "..."
        stats_table.add_row("Root Topic:", root)

    if result.metadata.get("total_nodes"):
        stats_table.add_row("Total Nodes:", str(result.metadata["total_nodes"]))

    if result.metadata.get("has_cycles") is not None:
        has_cycles = "Yes" if result.metadata["has_cycles"] else "No"
        stats_table.add_row("Has Cycles:", has_cycles)

    if result.metadata.get("provider"):
        stats_table.add_row("Provider:", result.metadata["provider"])

    if result.metadata.get("model"):
        stats_table.add_row("Model:", result.metadata["model"])

    if result.metadata.get("created_at"):
        stats_table.add_row("Created:", result.metadata["created_at"])

    tui.console.print(Panel(stats_table, title="Statistics", border_style="dim"))

    # Show level-specific topics (without expand) - simple list of topic names
    if level is not None and expand is None and result.paths_at_level is not None:
        tui.console.print()
        tui.console.print(f"[cyan bold]Topics at Level {level}:[/cyan bold]")

        if not result.paths_at_level:
            tui.console.print(f"  [dim]No topics at level {level}[/dim]")
        else:
            # Display as simple list of topic names (with UUIDs)
            for topic_path in result.paths_at_level:
                topic_name = topic_path[0] if topic_path else ""
                if show_uuid:
                    # For graph format, use topic_to_uuid (node UUIDs)
                    # For tree format, use path_to_uuid (leaf UUIDs only)
                    uuid = ""
                    if result.topic_to_uuid:
                        uuid = result.topic_to_uuid.get(topic_name, "")
                    if not uuid and result.path_to_uuid:
                        uuid = result.path_to_uuid.get(tuple(topic_path), "")
                    if uuid:
                        tui.console.print(
                            f"  • {topic_name} [dim](UUID: {uuid})[/dim]", highlight=False
                        )
                    else:
                        tui.console.print(f"  • {topic_name}")
                else:
                    tui.console.print(f"  • {topic_name}")

    # Show expanded subtree from level (with --expand)
    if level is not None and expand is not None and result.expanded_paths is not None:
        tui.console.print()
        depth_info = "all sublevels" if expand == -1 else f"{expand} sublevel(s)"
        tui.console.print(f"[cyan bold]Subtree from Level {level} ({depth_info}):[/cyan bold]")

        if not result.expanded_paths:
            tui.console.print(f"  [dim]No topics at or below level {level}[/dim]")
        elif output_format == "table":
            _display_paths_as_table(tui, result.expanded_paths)
        else:
            _display_paths_as_tree(
                tui,
                result.expanded_paths,
                result.path_to_uuid if show_uuid else None,
                result.topic_to_uuid if show_uuid else None,
            )

    # Show all paths with tree structure
    if show_all and result.all_paths:
        tui.console.print()
        tui.console.print("[cyan bold]Full Tree Structure:[/cyan bold]")

        if output_format == "table":
            _display_paths_as_table(tui, result.all_paths)
        else:
            _display_paths_as_tree(
                tui,
                result.all_paths,
                result.path_to_uuid if show_uuid else None,
                result.topic_to_uuid if show_uuid else None,
            )


def _display_paths_as_table(tui: "DeepFabricTUI", paths: list[list[str]]) -> None:
    """Display paths in a table format."""
    from rich.table import Table  # noqa: PLC0415

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("#", style="dim")
    table.add_column("Path", style="white")
    table.add_column("Depth", style="green")

    for i, path in enumerate(paths[:100], 1):
        path_str = " > ".join(path)
        if len(path_str) > 80:  # noqa: PLR2004
            path_str = path_str[:77] + "..."
        table.add_row(str(i), path_str, str(len(path)))

    if len(paths) > 100:  # noqa: PLR2004
        table.add_row("...", f"[dim]{len(paths) - 100} more paths[/dim]", "")

    tui.console.print(table)


def _display_paths_as_tree(
    tui: "DeepFabricTUI",
    paths: list[list[str]],
    path_to_uuid: dict[tuple[str, ...], str] | None = None,
    topic_to_uuid: dict[str, str] | None = None,
) -> None:
    """Display paths in an indented tree format."""
    from rich.tree import Tree as RichTree  # noqa: PLC0415

    if not paths:
        return

    # Build a tree structure from paths
    # Group paths by their root topic
    root_groups: dict[str, list[list[str]]] = {}
    for path in paths:
        if path:
            root = path[0]
            if root not in root_groups:
                root_groups[root] = []
            root_groups[root].append(path)

    if len(root_groups) == 1:
        # Single root - show directly
        root_topic = paths[0][0]
        # Show UUID for root if available (graph format)
        root_label = f"[bold]{root_topic}[/bold]"
        if topic_to_uuid and root_topic in topic_to_uuid:
            root_label += f" [dim](UUID: {topic_to_uuid[root_topic]})[/dim]"
        tree = RichTree(root_label)
        _add_children_to_tree(
            tree, paths, 1, path_to_uuid=path_to_uuid, topic_to_uuid=topic_to_uuid
        )
        tui.console.print(tree)
    else:
        # Multiple roots - show each as a separate tree
        for root_topic, root_paths in list(root_groups.items())[:20]:
            root_label = f"[bold]{root_topic}[/bold]"
            if topic_to_uuid and root_topic in topic_to_uuid:
                root_label += f" [dim](UUID: {topic_to_uuid[root_topic]})[/dim]"
            tree = RichTree(root_label)
            _add_children_to_tree(
                tree, root_paths, 1, path_to_uuid=path_to_uuid, topic_to_uuid=topic_to_uuid
            )
            tui.console.print(tree)
        if len(root_groups) > 20:  # noqa: PLR2004
            tui.console.print(f"[dim]... and {len(root_groups) - 20} more topics[/dim]")


def _add_children_to_tree(
    parent: "RichTree",
    paths: list[list[str]],
    depth: int,
    max_depth: int = 5,
    path_to_uuid: dict[tuple[str, ...], str] | None = None,
    topic_to_uuid: dict[str, str] | None = None,
) -> None:
    """Recursively add children to a rich tree (limited depth for display)."""
    if depth > max_depth:
        remaining = len([p for p in paths if len(p) > depth])
        if remaining > 0:
            parent.add(f"[dim]... {remaining} more levels[/dim]")
        return

    # Group paths by their element at current depth
    children: dict[str, list[list[str]]] = {}
    for path in paths:
        if len(path) > depth:
            child_topic = path[depth]
            if child_topic not in children:
                children[child_topic] = []
            children[child_topic].append(path)

    # Add children to tree
    for child_topic, child_paths in list(children.items())[:20]:
        # Check for UUID: first try topic_to_uuid (graph nodes), then path_to_uuid (leaves)
        uuid = ""
        if topic_to_uuid and child_topic in topic_to_uuid:
            uuid = topic_to_uuid[child_topic]
        elif path_to_uuid:
            # Check if this child is a leaf (path ends at depth + 1)
            is_leaf = any(len(p) == depth + 1 for p in child_paths)
            if is_leaf:
                leaf_path = next((p for p in child_paths if len(p) == depth + 1), None)
                if leaf_path:
                    uuid = path_to_uuid.get(tuple(leaf_path), "")

        if uuid:
            child_node = parent.add(f"{child_topic} [dim](UUID: {uuid})[/dim]")
        else:
            child_node = parent.add(child_topic)
        _add_children_to_tree(
            child_node, child_paths, depth + 1, max_depth, path_to_uuid, topic_to_uuid
        )

    if len(children) > 20:  # noqa: PLR2004
        parent.add(f"[dim]... and {len(children) - 20} more siblings[/dim]")


@topic.command("prune")
@click.argument("file", type=click.Path(exists=True))
@click.option(
    "--level",
    "-l",
    type=int,
    default=None,
    help="Prune all nodes below this depth level (0=root, 1=children, etc.)",
)
@click.option(
    "--uuid",
    "-u",
    type=str,
    default=None,
    help="Remove the node with this UUID and its entire subtree",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    default=None,
    help="Output file path (default: auto-generated from input filename)",
)
@click.option(
    "--force",
    "-f",
    is_flag=True,
    help="Overwrite the input file instead of creating a new one",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Show what would be removed without making changes",
)
def topic_prune(
    file: str,
    level: int | None,
    uuid: str | None,
    output: str | None,
    force: bool,
    dry_run: bool,
) -> None:
    """Prune a topic graph by removing nodes.

    Supports two modes:

    \b
        # Remove all nodes below depth level 2
        deepfabric topic prune topic_graph.json --level 2

    \b
        # Remove a specific node and its subtree by UUID
        deepfabric topic prune topic_graph.json --uuid abc-123-def

    \b
        # Preview what would be removed (no file written)
        deepfabric topic prune topic_graph.json --level 1 --dry-run

    \b
        # Overwrite the original file
        deepfabric topic prune topic_graph.json --uuid abc-123 --force
    """
    from .graph_pruner import (  # noqa: PLC0415
        load_graph_for_pruning,
        prune_graph_at_level,
        prune_graph_by_uuid,
    )

    tui = get_tui()

    # Validate: exactly one mode must be specified
    if level is None and uuid is None:
        tui.error("Specify either --level or --uuid")
        sys.exit(1)
    if level is not None and uuid is not None:
        tui.error("Cannot use --level and --uuid together")
        sys.exit(1)

    try:
        if dry_run:
            graph = load_graph_for_pruning(file)
            total_nodes = len(graph.nodes)

            tui.console.print()
            tui.console.print("[bold]DRY RUN[/bold] — no changes will be made")
            tui.console.print()

            if level is not None:
                # BFS to compute node depths
                node_depths: dict[int, int] = {}
                queue: list[tuple] = [(graph.root, 0)]
                visited: set[int] = set()
                while queue:
                    current, d = queue.pop(0)
                    if current.id in visited:
                        continue
                    visited.add(current.id)
                    node_depths[current.id] = d
                    for child in current.children:
                        if child.id not in visited:
                            queue.append((child, d + 1))

                to_remove = {nid for nid, d in node_depths.items() if d > level}
                tui.console.print(f"  Graph:         {total_nodes} unique nodes")
                tui.console.print(f"  Would remove:  {len(to_remove)} nodes below level {level}")
                tui.console.print(f"  Would keep:    {total_nodes - len(to_remove)} nodes")
            else:
                target = graph.find_node_by_uuid(uuid)
                if target is None:
                    tui.error(f"No node found with UUID: {uuid}")
                    sys.exit(1)

                # BFS to count subtree
                subtree_count = 0
                bfs_queue = [target]
                visited_ids: set[int] = set()
                while bfs_queue:
                    current = bfs_queue.pop(0)
                    if current.id in visited_ids:
                        continue
                    visited_ids.add(current.id)
                    subtree_count += 1
                    for child in current.children:
                        if child.id not in visited_ids:
                            bfs_queue.append(child)

                tui.console.print(f"  Graph:         {total_nodes} unique nodes")
                tui.console.print(
                    f"  Target:        {target.topic}",
                    highlight=False,
                )
                tui.console.print(f"  Would remove:  {subtree_count} nodes (including subtree)")
                tui.console.print(f"  Would keep:    {total_nodes - subtree_count} nodes")
            return

        # Determine output path
        output_path = file if force else output

        if level is not None:
            result = prune_graph_at_level(file, level, output_path)
        else:
            result = prune_graph_by_uuid(file, uuid, output_path)

        tui.console.print()
        tui.success("Graph pruned successfully")
        tui.console.print(f"  Removed:   {result.removed_count} nodes")
        tui.console.print(
            f"  Remaining: {result.remaining_nodes} nodes, {result.remaining_paths} paths"
        )
        tui.console.print(f"  Saved to:  {result.output_path}")

    except FileNotFoundError as e:
        tui.error(str(e))
        sys.exit(1)
    except ValueError as e:
        tui.error(str(e))
        sys.exit(1)


# Register the topic command group
cli.add_command(topic)


if __name__ == "__main__":
    cli()
