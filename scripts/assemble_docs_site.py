#!/usr/bin/env python3
"""Put the documentation site together from the built docs of each version.

The site has the latest release at its root, every release under ``vX.Y.Z/``,
the docs of main under ``dev/``, and ``switcher.json``, which the version menu
of the pages reads. Until a release has a docs file, the docs of main are at
the root.

A release takes part if it is neither a draft nor a prerelease, its tag is
``vX.Y.Z``, and it has the file ``tycho-docs-X.Y.Z.tar.gz`` attached.

``list`` prints the tags of those releases. ``build`` writes the site from a
folder holding the unpacked file of each of them under ``vX.Y.Z/``.

Both read the releases from a file with one JSON object per line, as written by
``gh api --paginate repos/OWNER/REPO/releases --jq '.[]'``. Only ``tag_name``,
``draft``, ``prerelease`` and the ``name`` of each of the ``assets`` are used.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

TAG = re.compile(r"v(\d+)\.(\d+)\.(\d+)")


class SiteError(Exception):
    pass


def asset_name(tag: str) -> str:
    return f"tycho-docs-{tag.removeprefix('v')}.tar.gz"


def documented_tags(releases: list[dict]) -> list[str]:
    """Tags of the releases that take part in the site, newest first."""
    found: dict[str, tuple[int, ...]] = {}
    for release in releases:
        tag = release["tag_name"]
        match = TAG.fullmatch(tag)
        if not match or release["draft"] or release["prerelease"]:
            continue
        if asset_name(tag) in (asset["name"] for asset in release["assets"]):
            found[tag] = tuple(int(part) for part in match.groups())
    return sorted(found, key=found.__getitem__, reverse=True)


def read_releases(path: Path) -> list[dict]:
    # Not splitlines(): JSON strings may hold other line separators as they are.
    lines = path.read_text(encoding="utf-8").split("\n")
    return [json.loads(line) for line in lines if line.strip()]


def check_docs(folder: Path) -> None:
    if not (folder / "index.html").is_file():
        raise SiteError(f"{folder} has no index.html")


def build_site(
    releases: list[dict], docs: Path, dev: Path, output: Path, base_url: str
) -> None:
    tags = documented_tags(releases)
    for folder in [dev, *(docs / tag for tag in tags)]:
        check_docs(folder)
    if output.exists():
        raise SiteError(f"{output} exists already")

    root = docs / tags[0] if tags else dev
    # A page folder of the root version must not be mixed with another version.
    taken = [name for name in ["dev", "switcher.json", *tags] if (root / name).exists()]
    if taken:
        raise SiteError(f"{root} already contains {', '.join(taken)}")

    shutil.copytree(root, output)
    shutil.copytree(dev, output / "dev")
    entries = []
    for tag in tags:
        shutil.copytree(docs / tag, output / tag)
        version = tag.removeprefix("v")
        if tag == tags[0]:
            entries.append(
                {
                    "name": f"{version} (latest)",
                    "version": version,
                    "url": base_url,
                    "preferred": True,
                }
            )
        else:
            entries.append({"version": version, "url": f"{base_url}{tag}/"})
    entries.append({"version": "dev", "url": f"{base_url}dev/"})
    (output / "switcher.json").write_text(
        json.dumps(entries, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="print the tags to download")
    build = commands.add_parser("build", help="write the site folder")
    for command in (listing, build):
        command.add_argument("--releases", type=Path, required=True)
    build.add_argument("--docs", type=Path, required=True)
    build.add_argument("--dev", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--base-url", default="/tycho/", help="path of the site")
    args = parser.parse_args(argv)

    try:
        releases = read_releases(args.releases)
        if args.command == "list":
            for tag in documented_tags(releases):
                print(tag)
        else:
            build_site(releases, args.docs, args.dev, args.output, args.base_url)
    except SiteError as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
