"""CLI parsing, README rendering rules and a headless run of the Streamlit dashboard."""

from __future__ import annotations

import pytest

from beladynet import cli, paths
from beladynet.report import render


def test_cli_parses_every_command() -> None:
    p = cli.build_parser()
    for cmd in (
        "trace",
        "simulate",
        "dataset",
        "train",
        "eval",
        "explore",
        "figures",
        "readme",
        "all",
    ):
        assert p.parse_args([cmd]).command == cmd
    args = p.parse_args(["simulate", "--workload", "bfs", "--policy", "belady"])
    assert (args.workload, args.policy) == ("bfs", "belady")


def test_readme_render_rejects_unknown_placeholders() -> None:
    assert render("gap {{x}} and {{ y }}", {"x": "1.0%", "y": "2"}) == "gap 1.0% and 2"
    with pytest.raises(KeyError, match="missing_number"):
        render("{{missing_number}}", {})


def test_readme_template_has_no_hand_typed_results() -> None:
    """Percentages and decimals in the template must come from placeholders."""
    import re

    text = (paths.ROOT / "docs" / "README.template.md").read_text(encoding="utf-8")
    prose = re.sub(r"\{\{\s*\w+\s*\}\}", "", text)
    prose = re.sub(r"```.*?```", "", prose, flags=re.S)  # code blocks hold commands
    prose = re.sub(r"https?://\S+", "", prose)  # URLs (badges) may contain %-escapes
    found = [m.group(0) for m in re.finditer(r"\b\d+(\.\d+)?\s*%", prose)]
    assert set(found) <= {"0%", "100%"}, found  # only the definition of the gap-closed scale


def test_dashboard_runs_headless() -> None:
    testing = pytest.importorskip("streamlit.testing.v1")
    if not (paths.RESULTS / "dse_summary.json").exists():
        pytest.skip("results not generated")
    at = testing.AppTest.from_file(str(paths.ROOT / "dashboard" / "app.py"))
    at.run(timeout=180)
    assert not at.exception
