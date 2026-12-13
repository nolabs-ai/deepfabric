"""Interactive cloud upload is skipped, without uploading, when stdin is not a terminal."""

import io
import sys

from unittest.mock import patch

import click
import pytest

from click.testing import CliRunner

from deepfabric.cloud_upload import handle_cloud_upload


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    """Saved dataset and graph files with the experimental upload feature enabled."""
    monkeypatch.setenv("EXPERIMENTAL_DF", "1")
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text('{"messages": []}\n')
    graph = tmp_path / "graph.json"
    graph.write_text("{}")
    return {"dataset": str(dataset), "graph": str(graph)}


@click.command()
@click.option("--dataset")
@click.option("--graph")
def upload_after_save(dataset, graph):
    """Stand-in for the end of `deepfabric generate`, after the outputs are saved."""
    result = handle_cloud_upload(dataset_path=dataset, graph_path=graph, cloud_upload_flag=None)
    click.echo(f"upload result: {result}")


@click.command()
@click.option("--dataset")
@click.option("--graph")
@click.pass_context
def upload_after_save_with_host_stdin(ctx, dataset, graph):
    """The same step in a host that replaced sys.stdin with its own object (ctx.obj)."""
    with patch.object(sys, "stdin", ctx.obj):
        ctx.invoke(upload_after_save, dataset=dataset, graph=graph)


def closed_stream():
    stream = io.StringIO()
    stream.close()
    return stream


class StreamWithoutIsatty:
    """Minimal host stream that only supports reading."""

    def readline(self):
        return ""


class StreamWithFailingIsatty(StreamWithoutIsatty):
    """Host stream whose descriptor is unusable."""

    def isatty(self):
        raise OSError(9, "Bad file descriptor")


class TestHandleCloudUploadWithoutTerminal:
    """Tests for handle_cloud_upload in interactive mode with no terminal on stdin."""

    @pytest.mark.parametrize("kinds", [("dataset", "graph"), ("dataset",), ("graph",)])
    def test_end_of_input_skips_upload_and_exits_zero(self, outputs, kinds):
        """Test that end-of-input no longer aborts a run that already saved its outputs."""
        args = [arg for kind in kinds for arg in (f"--{kind}", outputs[kind])]

        with (
            patch("deepfabric.cloud_upload.ensure_authenticated", return_value=True) as auth,
            patch("deepfabric.cloud_upload.upload_dataset") as upload_dataset,
            patch("deepfabric.cloud_upload.upload_topic_graph") as upload_graph,
        ):
            result = CliRunner().invoke(upload_after_save, args)

        assert result.exit_code == 0, result.output
        assert "Aborted!" not in result.output
        assert "Skipping cloud upload" in result.output
        assert "upload result: None" in result.output
        auth.assert_not_called()
        upload_dataset.assert_not_called()
        upload_graph.assert_not_called()

    @pytest.mark.parametrize(
        "stdin",
        [None, closed_stream(), io.StringIO("Y\n")],
        ids=["missing", "closed", "piped"],
    )
    def test_stdin_that_is_not_a_terminal_is_never_prompted(self, outputs, monkeypatch, stdin):
        """Test that a missing, closed or piped stdin gets no prompt and no default upload."""
        monkeypatch.setattr(sys, "stdin", stdin)

        with (
            patch("deepfabric.cloud_upload.click.prompt", return_value="Y") as prompt,
            patch("deepfabric.cloud_upload.click.confirm", return_value=True) as confirm,
            patch("deepfabric.cloud_upload.ensure_authenticated", return_value=False) as auth,
        ):
            result = handle_cloud_upload(
                dataset_path=outputs["dataset"],
                graph_path=outputs["graph"],
                cloud_upload_flag=None,
            )

        assert result is None
        prompt.assert_not_called()
        confirm.assert_not_called()
        auth.assert_not_called()

    @pytest.mark.parametrize(
        "stdin",
        [StreamWithoutIsatty(), StreamWithFailingIsatty()],
        ids=["no-isatty", "isatty-raises-oserror"],
    )
    def test_stdin_that_cannot_report_a_terminal_skips_upload(self, outputs, stdin):
        """Test that a host stream with no usable isatty() counts as no terminal."""
        args = ["--dataset", outputs["dataset"], "--graph", outputs["graph"]]

        with (
            patch("deepfabric.cloud_upload.ensure_authenticated", return_value=True) as auth,
            patch("deepfabric.cloud_upload.upload_dataset") as upload_dataset,
            patch("deepfabric.cloud_upload.upload_topic_graph") as upload_graph,
        ):
            result = CliRunner().invoke(upload_after_save_with_host_stdin, args, obj=stdin)

        assert result.exit_code == 0, f"{result.exception!r}\n{result.output}"
        assert "Skipping cloud upload" in result.output
        assert "Choice" not in result.output
        assert "upload result: None" in result.output
        auth.assert_not_called()
        upload_dataset.assert_not_called()
        upload_graph.assert_not_called()
