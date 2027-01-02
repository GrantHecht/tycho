# Documentation pipeline — one-time GitHub setup

This note documents the manual GitHub configuration of the docs pipeline and
how the published site is put together. The workflows are in
`.github/workflows/`: `docs-build.yml`, `docs-release.yml`, `docs-deploy.yml`
and `docs-linkcheck.yml`.

## The published site

| Address | Content |
|---|---|
| `https://granthecht.github.io/tycho/` | the latest release |
| `.../tycho/vX.Y.Z/` | each release |
| `.../tycho/dev/` | the current `main` |
| `.../tycho/switcher.json` | the list the version menu reads |

Until a release has a docs file, the root shows `main`.

The finished pages of a release are a file on its GitHub release,
`tycho-docs-X.Y.Z.tar.gz`. A release takes part if it has that file and is
neither a draft nor a prerelease. The pages are not built again later, so a
fix to them means replacing that file (see below).

`scripts/assemble_docs_site.py` puts the site together. It compares versions
as numbers; the highest one is the latest release.

The version of a build is the CMake cache variable `TYCHO_DOCS_VERSION`:
`dev`, `X.Y.Z`, or empty (the default, for local builds), which leaves out the
version menu. The menu and the banner on old and dev pages are those of
`pydata_sphinx_theme`. The addresses contain `/tycho/`; `conf.py`, the
assembly script (`BASE_URL`) and this table have to change together if the
site moves.

## The version in the install commands

`docs/source/getting_started/install.md` is written with `X.Y.Z`, which `conf.py`
replaces. Nothing has to be changed by hand at a release:

- The docs of a release show its own version, `TYCHO_DOCS_VERSION`.
- The docs of `main` and local builds show the version in `pyproject.toml`. That is
  the newest release, as long as `main` gets a new version only for a release.
  Between that commit and the release, the commands on `/dev/` do not work yet.
- For v0.2.1 and older, which have no wheels, `X.Y.Z` stays and the page says that
  wheels begin with the next release. After that release, the two `{only}` blocks of
  the page, the comparison with 0.2.1 in `conf.py`, and the sentence about v0.2.1 in
  the README can go.

## Publishing the docs of a release

Publishing a release (not a prerelease) starts `docs-release.yml`, which builds
the tag, attaches the file and lets `docs-deploy.yml` put the site together.

To build a file again, or to build one from a branch:

```bash
gh workflow run docs-release.yml --ref main -f ref=<tag or branch> -f version=X.Y.Z
```

This replaces only the docs file of the release `vX.Y.Z`, which must exist.
The build takes the workflow steps from `main` and the sources, including
`docs/source/conf.py`, from `ref`. A `ref` from before the version menu needs
the current `conf.py`.

To take a release off the site, delete its docs file from the release and run
`gh workflow run docs-deploy.yml --ref main`.

## Things to know when running the site

- Merge a change to how the site is deployed only when no `docs-build` of `main`
  is queued or running. Re-running a run from before the version menu (GitHub
  allows this for 30 days) deploys the one-version site over this one;
  `gh workflow run docs-deploy.yml --ref main` repairs that.
- Replacing a docs file deletes the old one before the upload. If the upload
  fails, the next deployment leaves that release out without an error; re-run
  the failed `attach` job.
- A prerelease that is later marked as a full release sends no new `published`
  event. Run `docs-release.yml` by hand.
- Immutable releases must stay off: they do not allow attaching a file after
  publication.

## GitHub Pages: source = "GitHub Actions"

The job in `docs-deploy.yml` uses
[`actions/deploy-pages@v4`](https://github.com/actions/deploy-pages),
which requires the repository's Pages source to be set to **GitHub
Actions** (NOT "Deploy from a branch").

**Manual configuration (one-time):**

1. Go to the repository's **Settings** → **Pages**.
2. Under **Source**, select **GitHub Actions**.
3. Custom domain: leave empty initially. The default URL is
   `https://<owner>.github.io/<repo>/`.

If the first deploy run fails with a "Pages site not found" error, this
setting is the most likely cause.

## Permissions and the `github-pages` environment

Only the job of `docs-deploy.yml` has `pages: write` and `id-token: write`.
Only the `attach` job of `docs-release.yml` has `contents: write`.

The `github-pages` environment accepts deployments from `main` only. This is
why a release, which runs for its tag, does not deploy itself: `docs-deploy.yml`
is started by `workflow_run` and runs on `main`.

## CI matrix

- **`docs-build.yml`** — single heavy binding-CI lane. Runs on PRs that touch
  the docs or what they are built from, on every push to `main`, and by hand.
  It builds `_tychopy`, asserts that the stub snapshot has not drifted, tests
  the assembly script, builds the site, runs the doctests and the Doxygen
  strict gate of each subsystem, and uploads the pages. A push to `main` keeps
  them for 90 days as the `docs-html-dev` artifact. `docs-release.yml` calls
  this workflow to build a release, which skips the checks.
- **`docs-release.yml`** — runs when a release is published, and by hand.
- **`docs-deploy.yml`** — runs after `docs-build` on `main` and after
  `docs-release`, and by hand. One deployment at a time. If no `docs-html-dev`
  artifact is left (no push to `main` for 90 days), it fails and leaves the
  site as it is; run `gh workflow run docs-build.yml --ref main`.
- **`wheel-layout.yml`** — Linux wheel build via `pip wheel .`,
  asserts the `wheel.exclude` rules. Independent of `docs-build`
  because it tests the scikit-build-core path specifically.
- **`wheels.yml`** — the wheels for users: Linux, macOS and Windows, tested on
  clean runners. Runs for `v*` tags, by hand, and on PRs that change it or its
  scripts. For a tag it attaches the wheels to the GitHub release. See
  `pypi-wheel-redistributability.md`.
- **`docs-linkcheck.yml`** — weekly cron (Mondays 06:00 UTC) plus
  manual dispatch. Opens a GitHub issue on failure so silent cron
  rot is visible.

## Local validation

Before opening a PR that touches bindings or headers:

```bash
cd build
ninja -j6 _tychopy
ninja tycho_docs                  # build the site locally
ninja tychopy_stubs_snapshot      # regenerate committed snapshot
cd ..
git status tychopy/_stubs/        # commit any changes
```

## Nitpicky mode + content authoring

`docs/source/conf.py` sets `nitpicky = True` and CI invokes Sphinx with
`-W --keep-going -n`, so every unresolved cross-reference is a build failure.
Signature references that cannot resolve (external libraries, internal names
outside the curated reference pages) are listed, with their reasons, in
`nitpick_ignore_regex`.
