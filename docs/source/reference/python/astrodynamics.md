(astrodynamics-python)=
# Astrodynamics

The Python API for Tycho's astrodynamics subsystem, exposed through the
`tychopy.astro` module. The subsystem covers three element sets — Cartesian,
classical (Keplerian), and Modified Equinoctial Elements (MEE) — and provides
both numeric conversion/propagation routines (operating on ``numpy`` arrays)
and differentiable {py:class}`~tychopy.vector_functions.VectorFunction`
expressions (for embedding inside optimal-control problem graphs). Dynamics
models ({py:func}`~tychopy.astro.cartesian_dynamics`,
{py:func}`~tychopy.astro.modified_dynamics`,
{py:func}`~tychopy.astro.crtbp_dynamics`) return VectorFunctions with input
`[state(6), a(3)]`; wrap one in an
{py:class}`~tychopy.optimal_control.ODEBase` with input
`[state(6), t, a(3)]` to use it as the ODE of a
{py:class}`~tychopy.optimal_control.PhaseInterface` (see
{doc}`How to use astrodynamics dynamics in a phase </how_to/astro_dynamics_in_a_phase>`).

For the conceptual model — state representations, propagation, and the dynamics
models as phase ODEs — see {doc}`Astrodynamics in Tycho </explanation/astrodynamics>`.

For hands-on examples see the {doc}`astrodynamics tutorials </tutorials/astrodynamics/index>`.

```{eval-rst}
.. currentmodule:: tychopy.astro
```

## Conversions

Numeric conversion routines that operate on ``numpy`` arrays (shape ``(6,)``).
`cartesian_to_classic`, `cartesian_to_modified`, and `modified_to_cartesian`
also accept a {py:class}`~tychopy.vector_functions.VectorFunction` as their
first argument and return a VectorFunction expression. The dedicated classes
({py:class}`CartesianToClassic`, {py:class}`ModifiedToCartesian`,
{py:class}`CartesianToMEE`) are the same conversions for expression graphs;
the other conversion routines are numeric only.

```{eval-rst}
.. autofunction:: cartesian_to_classic

.. autofunction:: cartesian_to_classic_true

.. autofunction:: cartesian_to_modified

.. autofunction:: classic_to_cartesian

.. autofunction:: classic_to_modified

.. autofunction:: modified_to_cartesian

.. autofunction:: modified_to_classic
```

## Propagation

Analytic (two-body) propagators that advance a state vector by a given
time-of-flight. `propagate_cartesian` uses the universal-variable LCD kernel;
`propagate_classic` advances the mean anomaly analytically, and
`propagate_modified` round-trips MEE through classical elements to do the same.

```{eval-rst}
.. autofunction:: propagate_cartesian

.. autofunction:: propagate_classic

.. autofunction:: propagate_modified
```

## Lambert

Boundary-value solvers for two-body Lambert's problem via Izzo's algorithm.

```{eval-rst}
.. autofunction:: lambert_izzo

.. autofunction:: lambert_izzo_multirev
```

## Dynamics models

Factory functions that return differentiable
{py:class}`~tychopy.vector_functions.VectorFunction` types.  The three
dynamics models (`cartesian_dynamics`, `modified_dynamics`, `crtbp_dynamics`)
have input `[state(6), a(3)]` and encode equations of motion; they are not a
phase ODE directly, so wrap one in an
{py:class}`~tychopy.optimal_control.ODEBase` whose input is
`[state(6), t, a(3)]` and build the
{py:class}`~tychopy.optimal_control.PhaseInterface` from that.  `j2_cartesian`
and `non_ideal_solar_sail` take a Cartesian position and a direction and return a
Cartesian acceleration, which you can add to the acceleration input of
`cartesian_dynamics`; `modified_dynamics` takes its acceleration in the RSW frame.

```{eval-rst}
.. autofunction:: cartesian_dynamics

.. autofunction:: modified_dynamics

.. autofunction:: crtbp_dynamics

.. autofunction:: j2_cartesian

.. autofunction:: non_ideal_solar_sail
```

## VectorFunction conversions

Differentiable {py:class}`~tychopy.vector_functions.VectorFunction` types for
embedding element-set conversions inside optimal-control expression graphs.
Unlike the numeric routines above, these propagate analytic Jacobians and
Hessians through the conversion.

```{eval-rst}
.. autoclass:: CartesianToClassic
   :members:

.. autoclass:: ModifiedToCartesian
   :members:

.. autoclass:: CartesianToMEE
   :members:
```

## Kepler propagator

The `tychopy.astro.kepler` sub-module (aliased as ``tychopy.astro.Kepler``)
provides the universal-variable Kepler propagator as a VectorFunction, plus
a specialised ODE and phase type for Keplerian two-body problems.

```{eval-rst}
.. currentmodule:: tychopy.astro.kepler

.. autoclass:: KeplerPropagator
   :no-members:

.. autoclass:: ode
   :no-members:

.. autoclass:: phase
   :no-members:
```
