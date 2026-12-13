"""A graph-mode `generate` run without terminal input saves its outputs and exits 0."""

import json

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import yaml

from click.testing import CliRunner
from datasets import Dataset

from deepfabric.cli import cli
from deepfabric.graph import Graph


@pytest.fixture
def graph_run(tmp_path, monkeypatch):
    """Graph-mode config with generation and every cloud call mocked."""
    monkeypatch.setenv("EXPERIMENTAL_DF", "1")
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "llm": {"provider": "openai", "model": "test"},
                "topics": {
                    "prompt": "test",
                    "mode": "graph",
                    "save_as": str(tmp_path / "topics.json"),
                },
                "generation": {"system_prompt": "test"},
                "output": {
                    "save_as": str(tmp_path / "dataset.jsonl"),
                    "num_samples": 1,
                    "batch_size": 1,
                },
            }
        )
    )
    graph = Mock(spec=Graph)
    graph.to_json.return_value = "{}"
    graph.failed_generations = []
    engine = Mock()
    engine.stop_requested = False
    engine.get_all_failures.return_value = []
    with (
        patch("deepfabric.cli.check_for_updates"),
        patch("deepfabric.cli._validate_api_keys"),
        patch("deepfabric.cli.load_or_build_topic_model", return_value=graph),
        patch("deepfabric.cli.DataSetGenerator", return_value=engine),
        patch("deepfabric.cli.create_dataset", return_value=Dataset.from_list([{"answer": "yes"}])),
        patch("deepfabric.cloud_upload.ensure_authenticated", return_value=True) as auth,
        patch("deepfabric.cloud_upload.upload_dataset") as upload_dataset,
        patch("deepfabric.cloud_upload.upload_topic_graph") as upload_graph,
    ):
        yield SimpleNamespace(
            config_file=str(config_file),
            dataset=tmp_path / "dataset.jsonl",
            topics=tmp_path / "topics.json",
            cloud_calls=[auth, upload_dataset, upload_graph],
        )


@pytest.mark.parametrize("topic_only", [False, True])
def test_generate_without_terminal_input_skips_cloud_upload(graph_run, topic_only):
    args = ["generate", graph_run.config_file, *(["--topic-only"] if topic_only else [])]

    result = CliRunner().invoke(cli, args)

    assert graph_run.topics.read_text() == "{}"
    if not topic_only:
        assert json.loads(graph_run.dataset.read_text())["answer"] == "yes"
    assert result.exit_code == 0, result.output
    assert "Aborted!" not in result.output
    assert "Skipping cloud upload" in result.output
    for cloud_call in graph_run.cloud_calls:
        cloud_call.assert_not_called()
