<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/source/_static/tycho_transfer_named_horizontal_dark.svg">
    <img alt="Tycho" src="https://raw.githubusercontent.com/GrantHecht/tycho/main/docs/source/_static/tycho_transfer_named_horizontal_light.svg" width="380">
  </picture>
</p>

<p align="center">
  <a href="https://granthecht.github.io/tycho/"><strong>📖 Documentation</strong></a>
  &nbsp;·&nbsp;
  <a href="https://granthecht.github.io/tycho/getting_started/">Getting Started</a>
  &nbsp;·&nbsp;
  <a href="https://granthecht.github.io/tycho/getting_started/install.html">Install</a>
</p>

Tycho is a modular, extensible library for trajectory design and optimal control.
It uses a custom implementation of vector math formalisms to enable rapid 
implementation of dynamical systems and automatic differentiation. The phase object 
is the core of the optimal control functionality, and by linking multiple phases 
together, the user can construct scenarios of arbitrary complexity. Tycho is built on 
[hven](https://github.com/GrantHecht/hven), which provides its sparse, high-performance 
interior-point and sequential quadratic programming (SQP) solvers.

## Origin

Tycho is an independently maintained fork of 
[ASSET (Astrodynamics Software and Science Enabling Toolkit)](https://github.com/AlabamaASRL/asset_asrl), 
originally developed by the Astrodynamics and Space Research Laboratory at the 
University of Alabama. Full credit and thanks are owed to the original authors 
for building the foundation this project is built upon.

Original ASSET development was funded by NASA under Grant No. 80NSSC19K1643.

## Installation

Releases after v0.2.1 have compiled packages for Linux (x86-64), macOS (Apple Silicon),
and Windows (x86-64). If v0.2.1 is still the newest
[release](https://github.com/GrantHecht/tycho/releases),
[build Tycho from source](https://granthecht.github.io/tycho/contributing/building.html).
Otherwise, install the package with [uv](https://docs.astral.sh/uv/) in a new folder,
with the version of the release in place of `X.Y.Z`:

```bash
uv venv --python 3.13
uv pip install tycho-oc==X.Y.Z --find-links https://github.com/GrantHecht/tycho/releases/expanded_assets/vX.Y.Z
```

The package is called `tycho-oc`; in Python you `import tychopy`.

- **[Installing Tycho](https://granthecht.github.io/tycho/getting_started/install.html)** — the full guide for the newest release
- **[Building from Source](https://granthecht.github.io/tycho/contributing/building.html)** — for developers and other systems
- **[Getting Started](https://granthecht.github.io/tycho/getting_started/)** — first steps after the installation

## Documentation

The full documentation — guides, tutorials, and the API reference — is hosted at
**[granthecht.github.io/tycho](https://granthecht.github.io/tycho/)**.

## Citation

If you use Tycho in a published work, please cite the original ASSET paper that 
this project is based upon:
```bibtex
@inproceedings{Pezent2022,
        author = {James B. Pezent and Jared Sikes and William Ledbetter and Rohan Sood and Kathleen C. Howell and Jeffrey R. Stuart},
        title = {ASSET: Astrodynamics Software and Science Enabling Toolkit},
        booktitle = {AIAA SCITECH 2022 Forum},
        pages = {AIAA 2022-1131},
        year={2022},
        doi = {10.2514/6.2022-1131}
}
```