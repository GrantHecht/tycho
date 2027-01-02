(getting-started-install)=
# Installing Tycho

% docs/source/conf.py replaces X.Y.Z on this page by the newest version with wheels.

Tycho comes as a compiled Python package, a *wheel*, so you need no compiler.
The package is called `tycho-oc`; in Python you import `tychopy`. The wheels are
attached to the [releases on GitHub](https://github.com/GrantHecht/tycho/releases).
Tycho is not on PyPI.

:::{only} has_wheels
The commands on this page install version X.Y.Z.
:::

::::{only} not has_wheels
:::{important}
No release has wheels yet: they begin with the release after v0.2.1. Until then,
{doc}`build Tycho from source </contributing/building>`. When that release is on
the [releases page](https://github.com/GrantHecht/tycho/releases), put its version
in place of `X.Y.Z` in the commands below.
:::
::::

## What you need

|           | Linux                                                  | macOS                       | Windows                                        |
| --------- | ------------------------------------------------------ | --------------------------- | ---------------------------------------------- |
| System    | Ubuntu 20.04, Debian 11, RHEL 8, or newer (glibc 2.28) | macOS 14 or newer           | 64-bit; tested on Windows Server 2022 and 2025 |
| Processor | x86-64 with AVX2                                       | Apple Silicon (M1 or newer) | x86-64 with AVX2                               |
| Python    | 3.10 or newer                                          | 3.10 or newer               | 3.10 or newer                                  |

Most Intel processors since 2013 and AMD processors since 2015 have AVX2. WSL2
counts as Linux.

## Install with uv

We recommend [uv](https://docs.astral.sh/uv/) to manage the environment that you
use Tycho in. Its documentation shows
[how to install it](https://docs.astral.sh/uv/getting-started/installation/).

Then make a folder with an environment and install Tycho into it. The commands
are the same on Linux, macOS, and Windows:

```bash
mkdir my-project
cd my-project
uv venv --python 3.13
uv pip install tycho-oc==X.Y.Z --find-links https://github.com/GrantHecht/tycho/releases/expanded_assets/vX.Y.Z
```

uv downloads Python 3.13 if you do not have it, picks the wheel for your system,
and takes the other packages, such as NumPy, from PyPI. Always give the version:
without it, uv could take a package of this name from PyPI, which would not be
ours.

To check the installation, start Python with `uv run python` and enter two lines:

```python
import tychopy
tychopy.software_info()
```

This prints the version of Tycho and how it was compiled.

## Run a first example

Save this program as `brachistochrone.py` in the same folder. It finds the path
on which a bead slides from one point to another in the shortest time.

::::{dropdown} Show the program
```{literalinclude} ../../../examples/python_examples/Brachistochrone.py
:language: python
:start-at: import matplotlib.pyplot
```
::::

```bash
uv run python brachistochrone.py
```

The solver prints one line per iteration. Near the end you see:

```text
exit        Optimal (none) -- converged: optimality and feasibility tolerances met
...
objective   1.80129548e+00
```

So the fastest path takes 1.80 s. A window then shows the path; close it to see
the second plot, the angle of the path over time.

## Keep Tycho in a project

For work that you keep or share, write the packages you need into a
`pyproject.toml`. This is a complete one:

```toml
[project]
name = "my-project"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = ["tycho-oc==X.Y.Z"]

[tool.uv.sources]
tycho-oc = { index = "tycho" }

[[tool.uv.index]]
name = "tycho"
url = "https://github.com/GrantHecht/tycho/releases/expanded_assets/vX.Y.Z"
format = "flat"
explicit = true
```

Then run this in the same folder:

```bash
uv sync
```

uv makes the environment and writes the version of every package into `uv.lock`.
Share both files: with them, `uv sync` gives a colleague the same packages, also
on another of the three systems.

## Install with pip

In a virtual environment:

```bash
python3 -m venv .venv            # Windows: py -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install tycho-oc==X.Y.Z --find-links https://github.com/GrantHecht/tycho/releases/expanded_assets/vX.Y.Z
```

In a new conda environment:

```bash
conda create -n my-project python=3.13
conda activate my-project
python -m pip install tycho-oc==X.Y.Z --find-links https://github.com/GrantHecht/tycho/releases/expanded_assets/vX.Y.Z
```

If you want to add Tycho to a conda environment that already has other packages,
read [](#a-second-openmp-library) first.

## Update or remove

To update, run the install command again with the new version, which appears in
it twice. In a project, change the version in both places of `pyproject.toml` and
run `uv sync`.

To remove Tycho, delete the folder of the environment, `.venv`, or remove only the
package:

```bash
uv pip uninstall tycho-oc        # in a project: uv remove tycho-oc
```

With pip, it is `python -m pip uninstall tycho-oc`.

## If something goes wrong

### No matching version is found

uv says `No solution found` and names the reason, for example
`no wheels with a matching platform tag`. pip says
`No matching distribution found for tycho-oc`.

- Compare your system, processor, and Python with the [table](#what-you-need).
  There are no wheels for Macs with an Intel processor, for Linux and Windows on
  ARM, and for free-threaded Python.
- On a Mac with Apple Silicon, Python itself must be made for it. An Intel version
  of Python also runs there, but finds no wheel.
- Look at the [releases page](https://github.com/GrantHecht/tycho/releases) to see
  whether the version has wheels (files ending in `.whl`).

### Python stops with "Illegal instruction"

Your processor does not have AVX2. Python ends at `import tychopy` without a Python
error. Linux prints `Illegal instruction (core dumped)`; on Windows there may be no
message at all. In a virtual machine, the processor may have AVX2 while the machine
is set up not to show it.

On Linux, you can build Tycho from source on that computer instead. On Windows,
Tycho always needs AVX2.

### An older Tycho is in the same environment

Up to version 0.2.1, the package itself was called `tychopy`. It uses the same
folders as `tycho-oc`, so the two must not be in one environment. With both, Python
loads the old one. If you then remove only the old one, you see errors such as
`module 'tychopy' has no attribute 'software_info'`. Remove both, and then install
again:

```bash
uv pip uninstall tychopy tycho-oc
```

If you have built Tycho from source before, Python may still load that build in a
conda environment. This shows which file it loads:

```bash
python -c "import tychopy; print(tychopy._tychopy.__file__)"
```

### A second OpenMP library

On Linux and Windows, Tycho uses Intel's OpenMP library, from the package
`intel-openmp`. Two such libraries in one program do not work: Python stops with
`OMP: Error #15`, or hangs when it ends.

This mostly happens in conda environments whose NumPy uses Intel MKL, because they
have their own copy, `lib/libiomp5.so`. The simplest way out is a new environment for
Tycho. To add Tycho to such an environment, take the other packages from conda and
install Tycho without its dependencies:

```bash
conda install numpy matplotlib seaborn
python -m pip install --no-deps tycho-oc==X.Y.Z nanobind-backend spiceypy --find-links https://github.com/GrantHecht/tycho/releases/expanded_assets/vX.Y.Z
```

If Python then says `libiomp5.so: cannot open shared object file`, the environment
has no copy of its own. Run the last command again without `--no-deps`.

## Build from source

Build Tycho yourself if you want to change it, if there is no wheel for your
system, or if you need an option that the wheels do not have, such as the Ipopt
solver. {doc}`Building from Source </contributing/building>` shows how. This takes a
compiler, conda, and between half an hour and two hours for the first build.

## Next steps

- {doc}`Your first Tycho program <first_program>` — five minutes to a
  self-differentiating dynamics model.
- {doc}`The first-VectorFunction tutorial </tutorials/basics/your_first_vectorfunction>`
  — build and evaluate VectorFunctions in depth, working up to real dynamics.
- {doc}`Worked examples </tutorials/examples/index>` — complete optimal control
  problems to start from.
