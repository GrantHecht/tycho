# Configured by CMake; usable directly by sphinx-build with fallback defaults
# when CMake variables are not yet substituted.
import re
import sys
from pathlib import Path


def _resolve(value: str, default: str) -> str:
    """Return default if value is an unsubstituted @CMake_VAR@ placeholder."""
    return default if value.startswith("@") and value.endswith("@") else value


# -- Project information -----------------------------------------------------
project = _resolve("@PROJECT_NAME@", "Tycho")
copyright = "2026, Grant Hecht"
author = "Grant Hecht"
release = _resolve("@PROJECT_VERSION@", "0.1.dev")

# The version of the published site that this build belongs to: "dev" for main,
# "X.Y.Z" for a release, or empty for a build that is not published (no version
# menu). CMake sets it from the TYCHO_DOCS_VERSION cache variable.
docs_version = _resolve("@TYCHO_DOCS_VERSION@", "")
if docs_version:
    if docs_version != "dev" and not re.fullmatch(r"\d+\.\d+\.\d+", docs_version):
        raise ValueError(
            f'TYCHO_DOCS_VERSION must be "dev" or "X.Y.Z", not "{docs_version}"'
        )
    # The theme compares this with the preferred entry of the version list to
    # decide whether a page shows the "not the latest release" banner.
    release = docs_version

# -- General configuration ---------------------------------------------------
extensions = [
    "myst_parser",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinx_togglebutton",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.doctest",
    "matplotlib.sphinxext.plot_directive",
    "breathe",
]

# matplotlib plot_directive: render figures from executable snippets inline.
plot_html_show_source_link = False
plot_html_show_formats = False
plot_formats = [("png", 110)]
plot_include_source = False

# Resolve to absolute paths so Sphinx finds _templates/_static whether
# conf.py is loaded from the source tree or the CMake build dir.
_DOCS_SOURCE_DIR = _resolve("@DOCS_SOURCE_DIR@", str(Path(__file__).parent.resolve()))

# Brand every matplotlib figure. Put _plots/ on sys.path so any plot block can
# ``import _brand``, and run the shared style before each figure: transparent
# background + steel text/grid + amber-and-steel data (see _plots/_brand.py).
# This brands inline ``.. plot::`` blocks and file-based scripts alike, and the
# ``_brand`` module is then in scope inside each block for per-artist colors.
sys.path.insert(0, str(Path(_DOCS_SOURCE_DIR) / "_plots"))
plot_pre_code = (
    "import numpy as np\n"
    "from matplotlib import pyplot as plt\n"
    "import _brand\n"
    "_brand.apply()\n"
)

templates_path = [str(Path(_DOCS_SOURCE_DIR) / "_templates")]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# MyST configuration
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "attrs_inline",
    "substitution",
    "tasklist",
    "dollarmath",
]
myst_heading_anchors = 3

# Napoleon (NumPy-style docstrings)
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_preprocess_types = True

# Autodoc / autosummary
autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
autodoc_typehints = "description"

# Intersphinx
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "spiceypy": ("https://spiceypy.readthedocs.io/en/main/", None),
}

# doi.org (cited in index.md's ASSET paper reference) 403s automated linkcheck
# bots while resolving fine for a real browser — a known publisher-DOI-host
# false positive, not a broken link. Ignored rather than chased.
# www.intel.com (cited in building.md's oneAPI MKL install link) refuses
# automated linkcheck bots with a 403 while resolving fine for a real browser.
linkcheck_ignore = [r"^https://doi\.org/", r"^https://www\.intel\.com/"]

# Strict mode (enabled in CI; relaxed locally if desired)
nitpicky = True
# Breathe renders qualified C++ symbol names as chains of cpp:identifier
# cross-references; nitpicky mode warns when a namespace component or a
# template parameter is undocumented. These are auto-generated signature
# xrefs (not authored links), so they are absorbed by the regex list below
# rather than enumerated one-by-one.
nitpick_ignore = []
# External libraries that appear in our function signatures — Doxygen is
# deliberately scoped to include/tycho/, so xrefs into these namespaces
# will never resolve. Extend as new external-lib xrefs surface from
# Breathe-rendered signatures; do not pre-populate.
nitpick_ignore_regex = [
    # C++: Breathe renders qualified internal symbol names and template
    # instantiations (e.g. ``tycho::vf::Norm``,
    # ``DenseFunctionBase<Func, IR, OR>``) and bare template-parameter names
    # (``Derived``, ``Scalar``) as cpp:identifier xrefs in member signatures.
    # Doxygen coverage of the VF subsystem is curated, not exhaustive, so many
    # never resolve. Absorb the whole class rather than chase each one.
    # NOTE: nitpick_ignore_regex patterns are full-matched against the target,
    # so trailing context must be absorbed (use ``.*<.*`` not ``.*<.*>``).
    ("cpp:identifier", r"tycho(::.*)?"),
    ("cpp:identifier", r"Eigen(::.*)?"),
    ("cpp:identifier", r"hven(::.*)?"),
    ("cpp:identifier", r".*<.*"),  # any template instantiation, incl. ``::value`` tails
    ("cpp:identifier", r".*::.*"),  # any unqualified-rendered nested name (Base::IRC, …)
    ("cpp:identifier", r"Dense(First|Second)Derivatives.*"),
    ("cpp:identifier", r"DenseDerivativeMode.*"),
    ("cpp:identifier", r"DenseVectorFunction"),
    ("cpp:identifier", r"Kepler_Impl.*"),
    ("cpp:identifier", r"SZ_\w+.*"),
    ("cpp:identifier", r"return_type_t.*"),
    ("cpp:identifier", r"(Derived|Scalar|Func\d*|IR\d*|OR\d*|ST\d*|JMode)"),
    # ``DomainMatrix`` (a ``tycho`` typedef for Eigen::Matrix<int,2,-1>) is
    # rendered bare as the return type of the ``input_domain()`` members on the
    # erased predicate wrappers (GenericConditional/GenericComparative); it is
    # not a documented cross-reference target under the VF page's Doxygen subset.
    ("cpp:identifier", r"DomainMatrix"),
    # C++ optimal-control reference page: Breathe renders the member signatures
    # of the ``tycho::oc`` phase/problem types with bare (unqualified) internal
    # typedef names and prose references that Doxygen's curated scope does not
    # document as resolvable cross-reference targets. These are auto-generated
    # signature xrefs, not authored links, so they are absorbed by class rather
    # than enumerated. ``ScaleType``/``RegionType``/``VarIndexType`` are
    # phase-internal index typedefs; ``MeshIterateInfo`` and ``IpmSolver`` are
    # cross-subsystem types not documented under the OC page's Doxygen subset;
    # a lone ``vf`` is a bare namespace fragment from a return-type signature.
    ("cpp:identifier", r"(ScaleType|RegionType|VarIndexType|MeshIterateInfo|IpmSolver|vf)"),
    # Python: autodoc'ing the compiled tychopy.vector_functions module surfaces
    # the nanobind-bound VF expression types and the NumPy-style docstring prose
    # pseudo-types (``shape (n,)``, ``tuple[numpy.ndarray, ...]``, ``(int, int)``,
    # ``array_like``, descriptive Returns phrases, etc.) as py:class
    # cross-references that never resolve. A valid Python cross-reference target
    # is a pure dotted identifier (``module.ClassName``) — it can never contain
    # whitespace, a paren, a comma, or a bracket. So any target containing one of
    # those characters is necessarily docstring prose (often a comma-split type
    # fragment), and ignoring the whole character class is SAFE: it cannot mask a
    # real broken reference, which would still be a bare dotted identifier.
    ("py:class", r".*[\s(),\[\]].*"),
    # Identifier-shaped pseudo-types that slip past the character-class rule
    # (bare words autodoc emits from nanobind signatures / NumPy "type" lines).
    ("py:class", r"_tychopy\.vector_functions\..*"),
    ("py:class", r"(VectorFunction|ScalarFunction|GenericFunction|Segment\d*|Element|Arguments)"),
    ("py:class", r"array_like"),
    ("py:class", r"ndarray"),
    ("py:class", r"callable"),  # NumPy "type" line on Py/Numba function bindings
    ("py:class", r"dtype.*"),
    ("py:class", r"Sign"),  # docstring Returns-prose pseudo-type (sign())
    # Python optimal-control reference page: autodoc'ing the compiled
    # tychopy.optimal_control module surfaces the same class of NumPy-style
    # docstring prose pseudo-types as the VF page, plus a cross-module base.
    # ``np.ndarray`` is the abbreviated NumPy alias used in a Returns line;
    # ``sequence``, ``shape``, ``numsegs``, and ``Integrator`` are bare-word
    # prose pseudo-types (no whitespace, so the character-class rule above does
    # not catch them); ``_tychopy.solvers.OptimizationProblemBase`` is the
    # nanobind base class, documented under the solvers subsystem rather than
    # this page's Doxygen subset.
    ("py:class", r"np\.ndarray"),
    ("py:class", r"(sequence|shape|numsegs|Integrator)"),
    ("py:class", r"_tychopy\.solvers\..*"),
    # Dunder/method names mentioned in docstring prose (e.g. a class blurb that
    # references ``__and__``/``__or__``, or ``eval``) are not autodoc targets.
    # ``solve``/``optimize`` are prose method mentions in OC docstrings that
    # point at methods not exposed on the documented class.
    ("py:meth", r"(__\w+__|eval|solve|optimize)"),
    # Python astrodynamics reference page: autodoc'ing the compiled
    # tychopy.astro (and tychopy.astro.kepler) modules surfaces cross-module
    # class references in docstrings that Sphinx cannot resolve from this page's
    # current-module context.
    # ``astro.kepler.phase`` / ``astro.kepler.KeplerPropagator`` /
    # ``astro.kepler.ode.phase`` — short relative references used in :class:
    # roles inside the kepler sub-module docstrings; they are not fully qualified
    # relative to any documented currentmodule.  ``TranscriptionModes`` is an
    # enum from the optimal_control module mentioned in the kepler.ode.phase()
    # method signature docstring.  ``writeable`` is a prose pseudo-type in the
    # vectorized lambert_izzo overload docstring (not a real Python class).
    ("py:class", r"astro\.kepler\.(phase|KeplerPropagator|ode\.phase|integrator)"),
    ("py:class", r"TranscriptionModes"),
    ("py:class", r"writeable"),
    # ``astro.kepler.ode.phase`` appears as a :meth: target in the kepler.phase
    # docstring cross-reference (pointing to the ode factory method); the method
    # lives on ode, not on the class being documented.
    ("py:meth", r"astro\.kepler\.ode\.phase"),
    # Python integrators reference page: integrator method docstrings use
    # bare :class: references to ``IVPController``, ``ErrorNormType``, and
    # ``EventPack`` without a module qualifier; Sphinx cannot resolve them from
    # the ``tychopy.optimal_control.ode_x`` currentmodule context because they
    # live at ``tychopy.optimal_control.*``.  These are docstring cross-reference
    # shorthand, not broken authored links.
    ("py:class", r"(IVPController|ErrorNormType|EventPack)"),
    # C++ integrators reference page: Breathe renders member signatures of
    # ``Integrator``, ``AdaptiveDriver``, and ``ParallelDriver`` with internal
    # typedef names (``ControllerVariant``, ``AdaptiveConfig``, ``ScalarState``,
    # ``ScalarDeriv``, ``LGLInterpTable``) and standard-library types
    # (``int64_t``) as cpp:identifier xrefs.  These are auto-generated signature
    # xrefs, not authored links; they are absorbed here.
    ("cpp:identifier", r"(ControllerVariant|AdaptiveConfig|ScalarState|ScalarDeriv|LGLInterpTable|int64_t)"),
]

# -- Version in the install commands -----------------------------------------
# The installation page is written with X.Y.Z as the version. A release shows its
# own version. The docs of main show the one in pyproject.toml: the newest
# release, or for a short time the one that is about to be tagged. wheels.yml
# refuses a tag that differs from pyproject.toml. Releases up to v0.2.1 have no
# wheels; for those, X.Y.Z stays and the page says that there are none yet.
def _find_wheel_version() -> str:
    version = docs_version
    if version in ("", "dev"):
        pyproject = Path(_DOCS_SOURCE_DIR).parents[1] / "pyproject.toml"
        found = re.search(r'^version = "(.+)"$', pyproject.read_text("utf-8"), re.M)
        if not found:
            raise ValueError(f"no version in {pyproject}")
        version = found[1]
    numbers = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    if not numbers:
        raise ValueError(f'the version "{version}" does not begin with X.Y.Z')
    return version if tuple(map(int, numbers.groups())) > (0, 2, 1) else ""


wheel_version = _find_wheel_version()
if wheel_version:
    tags.add("has_wheels")  # noqa: F821 (Sphinx defines tags)


def _insert_wheel_version(app, docname, source):
    if docname == "getting_started/install" and app.config.wheel_version:
        source[0] = source[0].replace("X.Y.Z", app.config.wheel_version)


def setup(app):
    # "env": a new version makes Sphinx read the pages again, also when it starts
    # from saved doctrees, as docs-build.yml does.
    app.add_config_value("wheel_version", "", "env")
    app.connect("source-read", _insert_wheel_version)


# -- HTML output -------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_title = "Tycho"
# Every version names the page at the root of the site as its canonical address,
# so that search engines prefer the latest release to old and dev copies.
html_baseurl = "https://granthecht.github.io/tycho/"
html_static_path = [str(Path(_DOCS_SOURCE_DIR) / "_static")]
html_css_files = ["custom.css"]
# Icon-only mark for the browser tab. The wordmark logo (which embeds "Tycho")
# is set as the navbar brand below, so html_title is used only for the HTML
# <title> and accessibility text, not rendered alongside the logo.
# Absolute path: the docs build runs ``sphinx -c <build-dir>`` so html_favicon
# (resolved against the config dir) must point at the source _static directly.
html_favicon = str(Path(_DOCS_SOURCE_DIR) / "_static" / "tycho_transfer_icononly_light.svg")

html_theme_options = {
    # Navbar brand: outlined-path SVG wordmark, light/dark variants. The font
    # (Poppins-Medium) is baked in as paths, so no webfont is required. pydata
    # checks existence relative to the source dir and renders ``_static/<name>``.
    "logo": {
        "image_light": "_static/tycho_transfer_named_horizontal_light.svg",
        "image_dark": "_static/tycho_transfer_named_horizontal_dark.svg",
        "alt_text": "Tycho documentation — home",
    },
    "github_url": "https://github.com/GrantHecht/tycho",
    # The button edits the file on main. The pages of a release stay as they
    # were built, so they do not offer it.
    "use_edit_page_button": docs_version in ("", "dev"),
    "show_toc_level": 2,
    "navigation_depth": 3,
    "header_links_before_dropdown": 6,
    "icon_links": [],
    "footer_start": ["copyright"],
    "footer_end": ["theme-version"],
    "navbar_align": "left",
    "show_prev_next": True,
}

if docs_version:
    html_theme_options.update(
        {
            # Written by scripts/assemble_docs_site.py. The path starts at the
            # host so that every version of the site reads the same list.
            "switcher": {
                "json_url": "/tycho/switcher.json",
                "version_match": docs_version,
            },
            "navbar_end": [
                "version-switcher",
                "theme-switcher",
                "navbar-icon-links",
            ],
            "show_version_warning_banner": True,
            # Do not fetch the version list while building.
            "check_switcher": False,
        }
    )

html_context = {
    "github_user": "GrantHecht",
    "github_repo": "tycho",
    "github_version": "main",
    "doc_path": "docs/source",
}

# -- Copy button -------------------------------------------------------------
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# -- Doctest -----------------------------------------------------------------
doctest_global_setup = """
import numpy as np
from tychopy import vector_functions as vf
from tychopy import optimal_control as oc
from tychopy import astro
from tychopy import utils
"""

# -- Breathe (Doxygen XML → Sphinx) -----------------------------------------
# breathe_projects.tycho resolves to the CMake-substituted XML output dir;
# falls back to ../build/doxygen/xml for direct sphinx-build invocations.
breathe_projects = {
    "tycho": _resolve("@CMAKE_CURRENT_BINARY_DIR@/doxygen/xml", "../build/doxygen/xml")
}
breathe_default_project = "tycho"
# Opt-in member rendering: a bare ``doxygenstruct`` renders the class brief and
# signature only. Reference pages add ``:members:`` explicitly on the headline
# types whose method surface is worth documenting. This keeps the curated
# expression/scaling catalog compact and avoids the nested-member duplicate
# declarations that full ``undoc-members`` expansion produces across the deeply
# inherited VF hierarchy.
breathe_default_members = ()
breathe_show_define_initializer = True
breathe_show_enumvalue_initializer = True

# Breathe renders Doxygen inheritance graphs ("Subclassed by …"), ``@ref``
# links, and member back-references as Sphinx ``:ref:`` cross-references to
# auto-generated Doxygen labels (e.g. ``structtycho_1_1vf_1_1VectorFunction``).
# Those labels only exist when *every* referenced compound — including types in
# other subsystems (``tycho::oc``, ``tycho::astro``) and undocumented ``_Impl``
# helpers — is itself rendered on a page, which a curated reference never does.
# The resulting "undefined label" warnings are unavoidable noise from Breathe's
# rendering, so the ``ref.ref`` category is suppressed.
#
# TRADE-OFF: ``ref.ref`` is also the category of a broken *authored* MyST
# ``{ref}`` label link, so those are NOT validated while this suppression is in
# place. To keep authored cross-references checked, this project deliberately
# avoids the ``{ref}`` role: page-to-page links use ``{doc}`` (validated under
# ``ref.doc``) and API links use ``:py:...:`` / ``:cpp:...:`` roles (validated
# under ``ref.class``/``ref.cpp``). Prefer those roles over ``{ref}`` in new
# pages so the suppression cannot mask a real authored-link error.
suppress_warnings = [
    "ref.ref",
    # Breathe renders the same Doxygen enum (tycho::integrators::ErrorNormType)
    # on both smoke_test.md (pipeline verification) and the integrators reference
    # page.  The resulting duplicate C++ declaration warning is an unavoidable
    # artefact of the smoke_test page; it cannot mask a real authored duplicate.
    "duplicate_declaration.cpp",
]
