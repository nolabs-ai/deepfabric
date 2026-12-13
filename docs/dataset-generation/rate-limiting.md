# Rate Limiting

DeepFabric includes intelligent retry handling for API rate limits across all LLM providers.

## Overview

The system provides:

- **Provider-aware defaults** for OpenAI, Anthropic, Gemini, Ollama, OpenRouter
- **Exponential backoff with jitter** to prevent thundering herd
- **Retry-after header support** when providers specify wait times
- **Workflow stops** for confirmed provider access, credit, or spending blockers

## Provider Defaults

Each provider has optimized defaults:

| Provider | Max Retries | Base Delay | Max Delay |
|----------|-------------|------------|-----------|
| OpenAI | 5 | 1.0s | 60s |
| Anthropic | 5 | 1.0s | 60s |
| Gemini | 5 | 2.0s | 120s |
| Ollama | 2 | 0.5s | 5s |
| OpenRouter | 5 | 1.0s | 60s |

## Configuration

### Using Defaults

Omit rate limiting config to use provider defaults:

```yaml title="config.yaml"
generation:
  llm:
    provider: "gemini"
    model: "gemini-2.0-flash-exp"
  # Rate limiting uses defaults automatically
```

### Custom Configuration

```yaml title="config.yaml"
generation:
  llm:
    provider: "gemini"
    model: "gemini-2.0-flash-exp"

  rate_limit:
    max_retries: 7
    base_delay: 3.0
    max_delay: 180.0
    backoff_strategy: "exponential_jitter"
    exponential_base: 2.0
    jitter: true
    respect_retry_after: true
```

## Options Reference

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `max_retries` | int | 5 | Maximum retry attempts (0-20) |
| `base_delay` | float | 1.0 | Initial delay in seconds (0.1-60) |
| `max_delay` | float | 60.0 | Maximum delay cap in seconds (1-300) |
| `backoff_strategy` | string | exponential_jitter | See strategies below |
| `exponential_base` | float | 2.0 | Multiplier for exponential backoff (1.1-10) |
| `jitter` | bool | true | Add randomization to prevent synchronized retries |
| `respect_retry_after` | bool | true | Honor server-specified wait times |

### Backoff Strategies

| Strategy | Formula | Use Case |
|----------|---------|----------|
| `exponential_jitter` | `delay = base * (exp_base ^ attempt) +/- 25%` | Recommended default |
| `exponential` | `delay = base * (exp_base ^ attempt)` | Predictable timing |
| `linear` | `delay = base * attempt` | Gentle increase |
| `constant` | Always use `base_delay` | Fixed intervals |

## Provider-Specific Behavior

=== "OpenAI"

    Monitors `x-ratelimit-*` headers and respects `retry-after`:

    ```yaml title="config.yaml"
    rate_limit:
      max_retries: 5
      respect_retry_after: true
    ```

=== "Anthropic"

    Uses token bucket algorithm with RPM/ITPM/OTPM limits:

    ```yaml title="config.yaml"
    rate_limit:
      max_retries: 5
      base_delay: 1.0
    ```

=== "Gemini"

    Uses bounded retries for `429` errors, including ambiguous quota errors:

    ```yaml title="config.yaml"
    rate_limit:
      max_retries: 5
      base_delay: 2.0      # Higher default
      max_delay: 120.0     # Maximum backoff delay
    ```

    !!! info "Quota classification"
        Gemini quota/spend message fragments are not treated as verified immediate-stop signals. A `429` uses the configured API retry budget, then stops the workflow if it continues. This includes daily quota and rolling spend-window errors when no verified distinguishing signal is available.

=== "Ollama"

    Minimal retries for local deployment:

    ```yaml title="config.yaml"
    rate_limit:
      max_retries: 2
      base_delay: 0.5
      max_delay: 5.0
    ```

## Python API

```python title="rate_limit_example.py"
from deepfabric import DataSetGenerator

generator = DataSetGenerator(
    generation_system_prompt="You are a helpful assistant.",
    provider="gemini",
    model_name="gemini-2.0-flash-exp",
    rate_limit={
        "max_retries": 7,
        "base_delay": 3.0,
        "max_delay": 180.0,
        "backoff_strategy": "exponential_jitter",
    }
)
```

## Retry Behavior

!!! success "Retries with backoff"
    - Temporary or ambiguous `429` errors, unless identified as a credit or spending blocker
    - `408` (timeout), `409` (conflict), and `5xx` server errors
    - Timeout, connection, and network errors
    - OpenRouter's temporary in-flight-budget `402` errors

!!! failure "Does not retry"
    - Authentication failures
    - Confirmed credit, spending, billing, or access blockers, even when reported as `429`
    - Other request-specific `4xx` errors

### Workflow stops and provider coverage

For OpenAI, Anthropic, Gemini, OpenRouter, and Ollama,
`generation.rate_limit.max_retries` allows that many retries after the initial
API request. `sample_retries` separately handles invalid generated output.

Authentication/access failures, missing configured models, and confirmed
credit or spending limits stop generation immediately. Temporary or ambiguous
`429` errors retry with backoff, then stop the run if the retry budget is exhausted.
Request-specific errors, including content restrictions, remain sample failures.

| Provider | Credit and quota behavior |
| --- | --- |
| OpenAI / Anthropic | Confirmed credit, spending, or billing failures stop immediately. |
| Gemini | Quota and spend-related `429` errors use the configured retry budget; the message alone does not establish an immediate stop. |
| OpenRouter | Non-temporary `402` failures and `403` errors with a recognized budget `limit_source` stop immediately. Temporary `openrouter_in_flight_budget` failures retry before stopping. |

The stop message includes available provider status, error, and retry details.
Resolve the reported issue before resuming. Accepted samples are retained and
unfinished slots remain pending: with checkpointing enabled, rerun the same
command with `--resume`; these slots do not need `--retry-failed`.
See [Checkpoint and Resume](../cli/generate.md#checkpoint-and-resume) and
[Python Generator Reuse and Resume](configuration.md#python-generator-reuse-and-resume)
for recovery options, including partial results without checkpointing.

The CLI exits with status 1, and a requested run report records `stopped`.

### Retry-After handling and long reset windows

With `respect_retry_after: true`, OpenAI, Anthropic, OpenRouter, and Ollama use
numeric `Retry-After` values, capped at `max_delay`. HTTP-date values are ignored.
Gemini uses configured backoff. The progress display and run report show the actual
wait for each request; other workers are not globally paused.

`max_delay` caps each retry wait. It does not stop a run because a reset window
is too long: a larger provider delay is shortened to the cap, and requests may
retry before that window expires. Automatic stopping based on long delays is
not implemented. For long quota resets, stop and resume after the provider's
stated reset time.

## Best Practices

=== "High Volume (Paid Tier)"

    ```yaml title="Paid tier config"
    rate_limit:
      max_retries: 3
      base_delay: 0.5
      max_delay: 10.0
    ```

=== "Free Tier (Aggressive Limits)"

    ```yaml title="Free tier config"
    rate_limit:
      max_retries: 10
      base_delay: 5.0
      max_delay: 300.0
    ```

=== "Combined with Batch Size"

    ```yaml title="Batch size optimization"
    output:
      batch_size: 2    # Smaller batches reduce rate limit pressure
      num_samples: 20

    generation:
      rate_limit:
        max_retries: 5
        base_delay: 2.0
    ```

## Troubleshooting

### Still Hitting Rate Limits

!!! tip "Solutions"
    1. Reduce `batch_size` in dataset creation
    2. Increase `base_delay`
    3. Check your provider tier/quota

### Daily Quota Exhausted (Gemini)

Gemini returns `429 RESOURCE_EXHAUSTED` for several different limits. DeepFabric
uses the configured API retry budget, then stops the workflow if the error continues.
It does not infer daily exhaustion from a generic quota message alone.

!!! info "Options"
    - Wait until midnight Pacific time
    - Upgrade Gemini tier
    - Switch providers temporarily

### Too Many Retries

Reduce `max_retries` to fail faster:

```yaml
rate_limit:
  max_retries: 3
```
