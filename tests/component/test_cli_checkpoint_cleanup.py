"""Checkpoint cleanup after a completed run keeps failed slots retryable."""
# ruff: noqa: PLR2004

import json

from unittest.mock import patch

import pytest
import yaml

from click.testing import CliRunner

from deepfabric.cli import cli
from deepfabric.dataset_manager import DatasetSaveResult
from deepfabric.exceptions import ProviderBlockedError
from deepfabric.llm.token_usage import record_usage
from deepfabric.run_report import RunReport
from tests.component.test_run_report import make_engine, topics


class FakeEngine:
    def __init__(self, failures):
        self.stop_requested = False
        self.failures = [{"error": "quota exceeded"}] * failures
        self.cleared = False

    def has_checkpoint(self):
        return False

    def get_all_failures(self):
        return list(self.failures)

    def clear_checkpoint(self):
        self.cleared = True

    def record_dataset_export(self, requested, saved):
        pass


def config_file(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "llm": {"provider": "gemini", "model": "test"},
                "topics": {"prompt": "test", "mode": "tree", "depth": 2, "degree": 2},
                "generation": {"system_prompt": "test"},
                "output": {
                    "save_as": str(tmp_path / "dataset.jsonl"),
                    "num_samples": 2,
                    "batch_size": 1,
                    "checkpoint": {"interval": 1, "path": str(tmp_path / "checkpoints")},
                },
            }
        )
    )
    return path


@pytest.mark.parametrize("failures", [0, 3])
def test_checkpoint_cleared_only_when_no_samples_failed(tmp_path, failures):
    engine = FakeEngine(failures)
    with (
        patch("deepfabric.cli.check_for_updates"),
        patch("deepfabric.cli._validate_api_keys"),
        patch("deepfabric.cli._initialize_topic_model", return_value=object()),
        patch("deepfabric.cli.DataSetGenerator", return_value=engine),
        patch("deepfabric.cli.create_dataset", return_value=[{"messages": []}] * 2),
        patch(
            "deepfabric.cli.save_dataset",
            side_effect=lambda _dataset, path, *_args, **_kwargs: DatasetSaveResult(path),
        ),
        patch("deepfabric.cli.trace"),
        patch("deepfabric.cli._trigger_cloud_upload"),
    ):
        result = CliRunner().invoke(cli, ["generate", str(config_file(tmp_path))])

    assert result.exit_code == 0, result.output
    assert engine.cleared is (failures == 0)


@pytest.mark.parametrize("report_mode", ["disabled", "saved", "failure"])
def test_real_checkpoint_accounting_report_handoff(tmp_path, report_mode):
    engine, _ = make_engine(tmp_path / "checkpoints", "independent", checkpoint_interval=1)
    tracker_snapshots = []
    report_path = tmp_path / "report.json"

    def initialize(**_kwargs):
        record_usage("gemini", "topics", {"prompt_token_count": 20, "candidates_token_count": 5})
        return topics()

    def create(**_kwargs):
        return engine.create_data(num_samples=4, batch_size=2, topic_model=topics())

    original_write = RunReport.write

    def write(report, path, usage, status):
        assert engine._checkpoint_metadata_path.exists()  # Handoff before cleanup.
        tracker_snapshots.append(usage)
        if report_mode == "failure":
            raise OSError("report disk error")
        return original_write(report, path, usage, status)

    args = ["generate", str(config_file(tmp_path))]
    if report_mode != "disabled":
        args.extend(["--run-report", str(report_path)])
    with (
        patch("deepfabric.cli.check_for_updates"),
        patch("deepfabric.cli._validate_api_keys"),
        patch("deepfabric.cli._initialize_topic_model", side_effect=initialize),
        patch("deepfabric.cli.DataSetGenerator", return_value=engine),
        patch("deepfabric.cli.create_dataset", side_effect=create),
        patch(
            "deepfabric.cli.save_dataset",
            side_effect=lambda _dataset, path, *_args, **_kwargs: DatasetSaveResult(path),
        ),
        patch("deepfabric.cli.trace"),
        patch("deepfabric.cli._trigger_cloud_upload"),
        patch.object(RunReport, "write", write),
    ):
        result = CliRunner().invoke(cli, args)
    assert result.exit_code == (1 if report_mode == "failure" else 0), result.output
    assert "Cumulative recorded token usage" in result.output
    assert "total=48" in result.output
    assert "total=25" in result.output
    assert engine._checkpoint_metadata_path.exists() is (report_mode == "failure")
    if report_mode == "saved":
        usage = json.loads(report_path.read_text())["token_usage"]
        assert usage["requests"] == usage["cumulative"]["requests"] == 5
        assert usage["cumulative"]["tokens"]["total_tokens"] == 73
    elif report_mode == "failure":
        assert "Keeping checkpoint" in result.output
        assert tracker_snapshots[0]["cumulative"]["requests"] == 5
    else:
        assert not report_path.exists()


def test_provider_stop_is_nonzero_retains_checkpoint_and_reports_stopped(tmp_path):
    engine = FakeEngine(0)
    report_path = tmp_path / "run-report.json"
    error = ProviderBlockedError(
        "Generation stopped: openai HTTP 429: Credit balance exhausted. "
        "Check the provider error, then rerun the same command with --resume."
    )
    with (
        patch("deepfabric.cli.check_for_updates"),
        patch("deepfabric.cli._validate_api_keys"),
        patch("deepfabric.cli._initialize_topic_model", return_value=object()),
        patch("deepfabric.cli.DataSetGenerator", return_value=engine),
        patch("deepfabric.cli.create_dataset", side_effect=error),
        patch("deepfabric.cli.save_dataset") as save,
        patch("deepfabric.cli.trace"),
        patch("deepfabric.cli._trigger_cloud_upload") as upload,
    ):
        result = CliRunner().invoke(
            cli, ["generate", str(config_file(tmp_path)), "--run-report", str(report_path)]
        )
    assert result.exit_code == 1, result.output
    assert "Credit balance exhausted" in result.output
    assert "--resume" in result.output
    assert "Unexpected error" not in result.output
    assert not engine.cleared
    save.assert_not_called()
    upload.assert_not_called()
    assert json.loads(report_path.read_text())["status"] == "stopped"
