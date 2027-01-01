// =============================================================================
// Originally from ASSET (AlabamaASRL/asset_asrl)
// Copyright 2020-present The University of Alabama-Astrodynamics and Space
//   Research Lab. Licensed under the Apache License, Version 2.0
// License: notices/asset-apache2.txt.
// Source: https://github.com/AlabamaASRL/asset_asrl
// Original Developer: James B. Pezent
//
// Modifications in Tycho (Copyright 2026-present Grant R. Hecht,
//   Apache 2.0 — see LICENSE.txt):
//   - Binding code extracted from ASSET source and reorganized (PR 2 — binding decoupling)
//   - Migrated pybind11 -> nanobind (PR 3)
//   - Migrated to tycho:: sub-namespaces (PR #35)
// =============================================================================

#pragma once

#ifdef TYCHO_PYTHON_BINDINGS

#include "dense_function_base_bind.h"
#include "tycho/detail/vf/core/vector_function.h"

#include <fmt/format.h>

namespace tycho {

using namespace tycho::vf;

template <int IRR, int ORR>
struct PyVectorFunction
    : VectorFunction<PyVectorFunction<IRR, ORR>, IRR, ORR, DenseDerivativeMode::FDiffFwd,
                     DenseDerivativeMode::FDiffFwd> {
    using Base = VectorFunction<PyVectorFunction<IRR, ORR>, IRR, ORR, DenseDerivativeMode::FDiffFwd,
                                DenseDerivativeMode::FDiffFwd>;

    template <class Scalar> using Output = typename Base::template Output<Scalar>;
    template <class Scalar> using Input = typename Base::template Input<Scalar>;

    bool thread_safe_ = false;
    nb::object pyfun;
    nb::tuple pyargs;

    PyVectorFunction(int irr, int orr, nb::object f, Input<double> js, Input<double> hs,
                     nb::tuple p) {
        this->set_io_rows(irr, orr);
        this->pyfun = f;
        this->pyargs = p;

        if (irr != js.size() || irr != hs.size()) {
            throw std::invalid_argument("Incorrectly sized FD Step Sizes");
        }

        this->set_jac_fd_steps(js);
        this->set_hess_fd_steps(hs);
    }

    PyVectorFunction(int irr, int orr, nb::object f, double js, double hs, nb::tuple p) {
        this->set_io_rows(irr, orr);
        this->pyfun = f;
        this->pyargs = p;
        this->set_jac_fd_steps(js);
        this->set_hess_fd_steps(hs);
    }

    PyVectorFunction(int irr, nb::object f, Input<double> js, Input<double> hs, nb::tuple p)
        : PyVectorFunction(irr, ORR, f, js, hs, p) {}
    PyVectorFunction(int irr, nb::object f, double js, double hs, nb::tuple p)
        : PyVectorFunction(irr, ORR, f, js, hs, p) {}

    template <class InType, class OutType>
    inline void compute_impl(const Eigen::MatrixBase<InType> &x,
                             Eigen::MatrixBase<OutType> const &fx_) const {
        nb::gil_scoped_acquire acquire; // safe no-op if GIL already held
        if (!acquire.is_valid()) {
            throw std::runtime_error(
                "PyVectorFunction: Python is shutting down, the callable can no longer be called");
        }
        Eigen::MatrixBase<OutType> &fx = fx_.const_cast_derived();
        auto result = pyfun(Input<double>(x), *pyargs);
        const Py_ssize_t n = PyObject_Length(result.ptr());
        if (n < 0) {
            PyErr_Clear();
            throw std::invalid_argument(fmt::format(
                "PyVectorFunction: callable returned an object with no length; expected a "
                "sequence of {} floats",
                this->output_rows()));
        }
        if (n != this->output_rows()) {
            throw std::invalid_argument(fmt::format(
                "PyVectorFunction: callable returned {} values, expected {}", n,
                this->output_rows()));
        }
        fx = nb::cast<Output<double>>(result);
    }

    bool thread_safe() const { return thread_safe_; }
};

template <int IRR, int ORR>
struct NumbaVectorFunction
    : VectorFunction<NumbaVectorFunction<IRR, ORR>, IRR, ORR, DenseDerivativeMode::FDiffFwd,
                     DenseDerivativeMode::FDiffFwd> {
    using Base = VectorFunction<NumbaVectorFunction<IRR, ORR>, IRR, ORR,
                                DenseDerivativeMode::FDiffFwd, DenseDerivativeMode::FDiffFwd>;

    template <class Scalar> using Output = typename Base::template Output<Scalar>;
    template <class Scalar> using Input = typename Base::template Input<Scalar>;

    using FType = long long unsigned int;
    typedef void (*FPtr)(double *, double *, int, int);

    bool thread_safe_ = false;
    bool dojac = false;
    FPtr fun;

    template <class InType, class OutType>
    inline void compute_impl(const Eigen::MatrixBase<InType> &x,
                             Eigen::MatrixBase<OutType> const &fx_) const {
        Eigen::MatrixBase<OutType> &fx = fx_.const_cast_derived();

        Input<double> xt = x;
        Output<double> fxt;
        fxt.resize(this->output_rows()); // allocate before passing pointer to Numba

        this->fun(xt.data(), fxt.data(), this->input_rows(), this->output_rows());
        fx = fxt;
    }
    NumbaVectorFunction(int irr, int orr, const FType &f, double js, double hs) {
        this->set_io_rows(irr, orr);
        this->fun = (FPtr)f;
        this->set_jac_fd_steps(js);
        this->set_hess_fd_steps(hs);
    }
    NumbaVectorFunction(int irr, int orr, const FType &f)
        : NumbaVectorFunction(irr, orr, f, 1.0e-6, 5.0e-6) {}
    NumbaVectorFunction(const FType &f) : NumbaVectorFunction(IRR, ORR, f) {}
    NumbaVectorFunction(const FType &f, double js, double hs)
        : NumbaVectorFunction(IRR, ORR, f, js, hs) {}
    NumbaVectorFunction(int irr, const FType &f, double js, double hs)
        : NumbaVectorFunction(irr, ORR, f, js, hs) {}
    NumbaVectorFunction(int irr, const FType &f) : NumbaVectorFunction(irr, ORR, f) {}

    bool thread_safe() const { return thread_safe_; }
};

// ── TychoBind<PyVectorFunction>
// ───────────────────────────────────────────────────────────────────
template <int IRR, int ORR> struct TychoBind<PyVectorFunction<IRR, ORR>> {
    static void build(nb::module_ &m, const char *name) {
        auto obj = nb::class_<PyVectorFunction<IRR, ORR>>(
            m, name,
            R"doc(VectorFunction defined by an arbitrary Python callable, with finite-difference derivatives.

Wrap any Python function ``f(x, *args)`` as a first-class VectorFunction that can
be used anywhere in the Tycho optimal-control and trajectory-design API.  The
callable receives a 1-D NumPy array ``x`` of length ``i_rows`` (plus any extra
positional arguments supplied via ``args``) and must return a 1-D array-like of
length ``o_rows``.  Jacobians and Hessians are approximated automatically using
forward finite differences.

Because the Python GIL must be acquired on every evaluation, ``PyVectorFunction``
cannot execute in parallel across evaluation threads — calls are serialized by
the GIL.  For parallel-safe evaluation, use ``NumbaVectorFunction`` instead.

Parameters
----------
i_rows : int
    Number of input components (length of the input vector passed to ``func``).
o_rows : int
    Number of output components (length of the array returned by ``func``).
    Omitted for the scalar-output variant; fixed to 1.
func : callable
    Python function ``f(x, *args) -> array_like`` implementing the VectorFunction.
jstepsize : float, optional
    Relative forward finite-difference step for Jacobian approximation (default 1e-6).
    The effective step for input ``i`` is ``jstepsize * max(1, |x_i|)``.
hstepsize : float, optional
    Relative forward finite-difference step for Hessian approximation (default 5e-6).
    The effective step for input ``i`` is ``hstepsize * max(1, |x_i|)``.
args : tuple, optional
    Extra positional arguments forwarded to ``func`` after the input vector.
)doc");

        if constexpr (ORR != 1) {
            obj.def(nb::init<int, int, nb::object, double, double, nb::tuple>(), nb::arg("i_rows"),
                    nb::arg("o_rows"), nb::arg("func"), nb::arg("jstepsize") = 1.0e-6,
                    nb::arg("hstepsize") = 5.0e-6, nb::arg("args") = nb::tuple(),
                    R"doc(Wrap a Python callable as a VectorFunction using finite-difference derivatives.

The callable is invoked with a 1-D NumPy array of length ``i_rows`` (plus any
extra positional arguments in ``args``) and must return a 1-D array of length
``o_rows``.  Jacobians and Hessians are approximated by forward finite differences
with step sizes ``jstepsize`` and ``hstepsize`` respectively.

Note: ``PyVectorFunction`` always acquires the Python GIL and cannot execute in
parallel.  Use ``NumbaVectorFunction`` for thread-safe (GIL-free) evaluation.

Parameters
----------
i_rows : int
    Number of input components (input vector length).
o_rows : int
    Number of output components (output vector length).
func : callable
    Python function ``f(x, *args) -> array_like`` implementing the VectorFunction.
jstepsize : float, optional
    Relative finite-difference step used for Jacobian approximation (default 1e-6).
    The effective step for input ``i`` is ``jstepsize * max(1, |x_i|)``.
hstepsize : float, optional
    Relative finite-difference step used for Hessian approximation (default 5e-6).
    The effective step for input ``i`` is ``hstepsize * max(1, |x_i|)``.
args : tuple, optional
    Extra positional arguments forwarded to ``func`` after the input vector.
)doc");
        } else {
            obj.def(nb::init<int, nb::object, double, double, nb::tuple>(), nb::arg("i_rows"),
                    nb::arg("func"), nb::arg("jstepsize") = 1.0e-6, nb::arg("hstepsize") = 5.0e-6,
                    nb::arg("args") = nb::tuple(),
                    R"doc(Scalar-output variant: ``o_rows`` is fixed to 1 and may be omitted.

Parameters
----------
i_rows : int
    Number of input components (length of the input vector passed to ``func``).
func : callable
    Python function ``f(x, *args) -> float`` implementing the scalar VectorFunction.
jstepsize : float, optional
    Relative forward finite-difference step for Jacobian approximation (default 1e-6).
    The effective step for input ``i`` is ``jstepsize * max(1, |x_i|)``.
hstepsize : float, optional
    Relative forward finite-difference step for Hessian approximation (default 5e-6).
    The effective step for input ``i`` is ``hstepsize * max(1, |x_i|)``.
args : tuple, optional
    Extra positional arguments forwarded to ``func`` after the input vector.
)doc");
        }

        bind::DenseBaseBuild<PyVectorFunction<IRR, ORR>>(obj);
        obj.def_prop_rw(
            "thread_safe", [](const PyVectorFunction<IRR, ORR> &self) { return self.thread_safe_; },
            [](PyVectorFunction<IRR, ORR> &, bool val) {
                if (val)
                    throw std::invalid_argument(
                        "PyVectorFunction always acquires the GIL and cannot execute in "
                        "parallel. Setting thread_safe=True provides no benefit. Use "
                        "NumbaVectorFunction for parallel-safe functions.");
            },
            R"doc(Whether this function is safe to call from multiple threads simultaneously.

Always ``False`` for ``PyVectorFunction`` — every evaluation acquires the Python
GIL, so parallel calls are serialized.  Attempting to set this to ``True`` raises
``ValueError``.  Use ``NumbaVectorFunction`` for genuinely thread-safe evaluation.
)doc");
    }
};

// ── TychoBind<NumbaVectorFunction> ───────────────────────────────────────────────────────────────
template <int IRR, int ORR> struct TychoBind<NumbaVectorFunction<IRR, ORR>> {
    static void build(nb::module_ &m, const char *name) {
        auto obj = nb::class_<NumbaVectorFunction<IRR, ORR>>(
            m, name,
            R"doc(VectorFunction defined by a Numba JIT-compiled C callback, with finite-difference derivatives.

Wrap a Numba ``@cfunc``-decorated (or any compatible C-ABI) function as a
first-class VectorFunction that can be used anywhere in the Tycho
optimal-control and trajectory-design API.  The function pointer must have
the C signature ``void f(double* x, double* fx, int i_rows, int o_rows)`` and
is passed as the integer address returned by, for example, the ``.address``
attribute of a Numba ``@cfunc`` object.

Unlike ``PyVectorFunction``, evaluation does NOT hold the Python GIL, so
``NumbaVectorFunction`` instances can safely be evaluated in parallel across
evaluation threads once ``thread_safe`` is set to ``True``.  Jacobians and
Hessians are approximated automatically using forward finite differences.

Parameters
----------
i_rows : int
    Number of input components (length of the ``x`` buffer passed to the callback).
o_rows : int
    Number of output components (length of the ``fx`` buffer filled by the callback).
    Omitted for the scalar-output (``ORR == 1``) and fully-static variants.
func : int
    Integer address of a C function with signature
    ``void(double*, double*, int, int)``.
jstepsize : float, optional
    Relative forward finite-difference step for Jacobian approximation (default 1e-6).
    The effective step for input ``i`` is ``jstepsize * max(1, |x_i|)``.
hstepsize : float, optional
    Relative forward finite-difference step for Hessian approximation (default 5e-6).
    The effective step for input ``i`` is ``hstepsize * max(1, |x_i|)``.
)doc");
        obj.def(nb::init<int, int, const typename NumbaVectorFunction<IRR, ORR>::FType &, double,
                         double>(),
                R"doc(Wrap a Numba JIT-compiled function pointer as a VectorFunction.

The function pointer must have the C signature
``void f(double* x, double* fx, int i_rows, int o_rows)`` and is passed as an
integer holding its address (e.g. the ``.address`` attribute of a Numba
``@cfunc``-decorated function).  Derivatives are approximated by forward finite
differences with the given step sizes.  Unlike ``PyVectorFunction``, evaluation
does not hold the Python GIL and is safe to call from multiple threads in parallel
once ``thread_safe`` is set to ``True`` (default ``False``).

Parameters
----------
i_rows : int
    Number of input components (input vector length).
o_rows : int
    Number of output components (output vector length).
func : int
    Integer address of a C function with signature
    ``void(double*, double*, int, int)``.
jstepsize : float
    Relative finite-difference step used for Jacobian approximation.
    The effective step for input ``i`` is ``jstepsize * max(1, |x_i|)``.
hstepsize : float
    Relative finite-difference step used for Hessian approximation.
    The effective step for input ``i`` is ``hstepsize * max(1, |x_i|)``.
)doc");
        obj.def(nb::init<int, int, const typename NumbaVectorFunction<IRR, ORR>::FType &>());

        if constexpr (ORR == 1) {
            obj.def(nb::init<int, const typename NumbaVectorFunction<IRR, ORR>::FType &, double,
                             double>());
            obj.def(nb::init<int, const typename NumbaVectorFunction<IRR, ORR>::FType &>());
        }

        if constexpr (IRR > 0 && ORR > 0) {
            obj.def(
                nb::init<const typename NumbaVectorFunction<IRR, ORR>::FType &, double, double>());
            obj.def(nb::init<const typename NumbaVectorFunction<IRR, ORR>::FType &>());
        }
        obj.def_rw("thread_safe", &NumbaVectorFunction<IRR, ORR>::thread_safe_,
                   R"doc(Whether this function is safe to call from multiple threads simultaneously.

Set to ``True`` to allow several threads to evaluate this function in
parallel without acquiring the Python GIL.  The underlying C callback must
itself be thread-safe (i.e., it must not use shared mutable state).
Defaults to ``False``.
)doc");
        bind::DenseBaseBuild<NumbaVectorFunction<IRR, ORR>>(obj);
    }
};

} // namespace tycho

#endif // TYCHO_PYTHON_BINDINGS
