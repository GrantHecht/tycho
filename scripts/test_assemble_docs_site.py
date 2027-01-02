"""Tests for scripts/assemble_docs_site.py.

Run from the repo root with ``pytest scripts/test_assemble_docs_site.py``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).parent / "assemble_docs_site.py"


def _release(tag: str, *, draft=False, prerelease=False, docs=True) -> dict:
    assets = [{"name": "tycho_oc-wheel.whl"}]
    if docs:
        assets.append({"name": f"tycho-docs-{tag.removeprefix('v')}.tar.gz"})
    return {
        "tag_name": tag,
        "draft": draft,
        "prerelease": prerelease,
        "assets": assets,
    }


def _pages(folder: Path, marker: str) -> None:
    folder.mkdir(parents=True)
    (folder / "index.html").write_text(marker)


def _run(tmp_path: Path, command: str, releases: list[dict]):
    listing = tmp_path / "releases.json"
    lines = (json.dumps(r, ensure_ascii=False) + "\n" for r in releases)
    listing.write_text("".join(lines), encoding="utf-8")
    args = [sys.executable, str(SCRIPT), command, "--releases", str(listing)]
    if command == "build":
        args += ["--docs", str(tmp_path / "docs"), "--dev", str(tmp_path / "dev")]
        args += ["--output", str(tmp_path / "site")]
    return subprocess.run(args, capture_output=True, text=True)


def _switcher(site: Path) -> list[dict]:
    return json.loads((site / "switcher.json").read_text())


def test_list_compares_numbers_and_skips_what_does_not_belong(tmp_path):
    releases = [
        _release("v0.9.0"),
        _release("v0.10.0"),
        _release("v0.2.1"),
        _release("v0.2.0", docs=False),
        _release("v0.11.0", draft=True),
        _release("v0.12.0", prerelease=True),
        _release("v0.13.0-rc1"),
    ]
    result = _run(tmp_path, "list", releases)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["v0.10.0", "v0.9.0", "v0.2.1"]


def test_list_reads_one_release_per_newline_only(tmp_path):
    release = _release("v0.2.1") | {"body": "next\u0085line\u2028separator"}
    result = _run(tmp_path, "list", [release])
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["v0.2.1"]


def test_build_puts_the_latest_release_at_the_root(tmp_path):
    _pages(tmp_path / "dev", "dev")
    _pages(tmp_path / "docs" / "v0.9.0", "0.9.0")
    _pages(tmp_path / "docs" / "v0.10.0", "0.10.0")
    result = _run(tmp_path, "build", [_release("v0.9.0"), _release("v0.10.0")])
    assert result.returncode == 0, result.stderr

    site = tmp_path / "site"
    assert (site / "index.html").read_text() == "0.10.0"
    assert (site / "v0.10.0" / "index.html").read_text() == "0.10.0"
    assert (site / "v0.9.0" / "index.html").read_text() == "0.9.0"
    assert (site / "dev" / "index.html").read_text() == "dev"
    assert _switcher(site) == [
        {
            "name": "0.10.0 (latest)",
            "version": "0.10.0",
            "url": "/tycho/",
            "preferred": True,
        },
        {"version": "0.9.0", "url": "/tycho/v0.9.0/"},
        {"version": "dev", "url": "/tycho/dev/"},
    ]


def test_build_without_releases_keeps_main_at_the_root(tmp_path):
    _pages(tmp_path / "dev", "dev")
    result = _run(tmp_path, "build", [_release("v0.2.0", docs=False)])
    assert result.returncode == 0, result.stderr

    site = tmp_path / "site"
    assert (site / "index.html").read_text() == "dev"
    assert (site / "dev" / "index.html").read_text() == "dev"
    # Nothing is preferred, so no page shows the banner.
    assert _switcher(site) == [{"version": "dev", "url": "/tycho/dev/"}]


def test_build_fails_when_the_docs_of_a_release_are_missing(tmp_path):
    _pages(tmp_path / "dev", "dev")
    result = _run(tmp_path, "build", [_release("v0.2.1")])
    assert result.returncode == 1
    assert "v0.2.1" in result.stderr
    assert not (tmp_path / "site").exists()


def test_build_fails_without_dev_docs(tmp_path):
    _pages(tmp_path / "docs" / "v0.2.1", "0.2.1")
    result = _run(tmp_path, "build", [_release("v0.2.1")])
    assert result.returncode == 1
    assert "dev" in result.stderr
    assert not (tmp_path / "site").exists()


def test_build_fails_when_a_page_folder_has_the_name_of_a_version(tmp_path):
    _pages(tmp_path / "dev", "dev")
    _pages(tmp_path / "docs" / "v0.2.1", "0.2.1")
    (tmp_path / "docs" / "v0.2.1" / "dev").mkdir()
    result = _run(tmp_path, "build", [_release("v0.2.1")])
    assert result.returncode == 1
    assert "already contains dev" in result.stderr


def test_build_leaves_an_existing_output_folder_alone(tmp_path):
    _pages(tmp_path / "dev", "dev")
    _pages(tmp_path / "site", "old")
    result = _run(tmp_path, "build", [])
    assert result.returncode != 0
    assert (tmp_path / "site" / "index.html").read_text() == "old"
