#pragma once

#include "tycho/detail/optimal_control/core/interface_types.h"
#include <nanobind/ndarray.h>
#include <unsupported/Eigen/CXX11/Tensor>

// These must be included before any type_caster body that references
// make_caster<std::string> or make_caster<std::vector<T>>, to prevent the
// compiler from implicitly instantiating those specializations from the primary
// template before our explicit specializations are defined.
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <limits>
#include <string>
#include <variant>

// ============================================================================
// nanobind type casters for Tycho interface types.
//
// Include this header in any binding .cpp that registers functions whose
// signatures contain these types, so that nanobind can automatically convert
// Python objects to/from the corresponding C++ variants.
// ============================================================================

namespace nanobind {
namespace detail {

// ---------------------------------------------------------------------------
// A Python object can satisfy the sequence/iteration protocol without being
// a sensible numeric-vector payload: str parses digit-strings element-wise,
// bytes/bytearray yield code points, dict iterates keys. Reject these
// before any PySequence_Fast fallback (CODEBASE_REVIEW 1.1).
// ---------------------------------------------------------------------------
inline bool rejected_sequence_payload(PyObject *obj) {
    return PyUnicode_Check(obj) || PyBytes_Check(obj) || PyByteArray_Check(obj) ||
           PyDict_Check(obj);
}

// ---------------------------------------------------------------------------
// Convert a Python int to int32, rejecting (instead of silently truncating)
// values that do not fit — a wrapped index passes downstream bounds checks
// while pointing at the wrong variable (CODEBASE_REVIEW 1.1b).
// ---------------------------------------------------------------------------
inline bool py_long_to_int32(PyObject *obj, int &out) {
    long v = PyLong_AsLong(obj);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    if (v < static_cast<long>(std::numeric_limits<int>::min()) ||
        v > static_cast<long>(std::numeric_limits<int>::max())) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

// ---------------------------------------------------------------------------
// Eigen::Tensor<Scalar, N>  (ColMajor — Eigen's default storage)
//
// numpy ndarrays are C-contiguous (row-major) with shape (d0, d1, …). The
// Eigen::Tensor types used inside tycho's interp tables are ColMajor for
// cache-friendly inner-loop access. This caster does the layout conversion at
// the binding boundary so the algorithm can stay layout-natural.
//
// Conversion idiom (Eigen Tensor docs): map numpy bytes as a RowMajor view,
// then `swap_layout()` reinterprets the same data as ColMajor with reversed
// dimensions (e.g. shape (nx, ny, nz) becomes (nz, ny, nx)). Apply
// `shuffle({N-1, …, 1, 0})` to reverse the dimension order back to (nx, ny, nz)
// while preserving the (i, j, k) → numpy[i, j, k] index semantics.
//
// Cost: one O(N) copy on construction (same as the prior — broken — flat
// memcpy). The interp inner loops then run on a layout the algorithm prefers.
//
// Future bindings for ColMajor-array languages (Julia, Fortran) can specialize
// their own caster: they would fill the tensor without the swap_layout dance,
// since their source layout already matches Eigen::Tensor's default.
// ---------------------------------------------------------------------------
template <typename Scalar, int N> struct type_caster<Eigen::Tensor<Scalar, N>> {
    using TensorType = Eigen::Tensor<Scalar, N>;
    NB_TYPE_CASTER(TensorType, const_name("numpy.ndarray"))

    bool from_python(handle src, uint32_t flags, cleanup_list *cleanup) noexcept {
        using Array = nb::ndarray<Scalar, nb::c_contig, nb::device::cpu>;
        auto caster = make_caster<Array>();
        if (!caster.from_python(src, flags, cleanup))
            return false;
        Array arr = (Array &&)caster.value;
        if ((int)arr.ndim() != N)
            return false;

        Eigen::array<Eigen::Index, N> dims;
        for (int i = 0; i < N; ++i)
            dims[i] = (Eigen::Index)arr.shape(i);

        Eigen::array<Eigen::Index, N> reverse_perm;
        for (int i = 0; i < N; ++i)
            reverse_perm[i] = N - 1 - i;

        Eigen::TensorMap<const Eigen::Tensor<Scalar, N, Eigen::RowMajor>> rowmajor_view(
            const_cast<const Scalar *>(arr.data()), dims);
        value = rowmajor_view.swap_layout().shuffle(reverse_perm);
        return true;
    }

    static handle from_cpp(const TensorType &tensor, rv_policy policy, cleanup_list *cleanup) {
        size_t shape[N];
        Eigen::array<Eigen::Index, N> dims;
        Eigen::array<Eigen::Index, N> reverse_perm;
        for (int i = 0; i < N; ++i) {
            shape[i] = (size_t)tensor.dimension(i);
            dims[i] = tensor.dimension(i);
            reverse_perm[i] = N - 1 - i;
        }

        // ColMajor tensor → RowMajor (C-contiguous) numpy buffer.
        // swap_layout() + shuffle() inverts the from_python conversion.
        Eigen::Tensor<Scalar, N, Eigen::RowMajor> rowmajor_buf =
            tensor.swap_layout().shuffle(reverse_perm);
        Scalar *data = new Scalar[rowmajor_buf.size()];
        std::memcpy(data, rowmajor_buf.data(), rowmajor_buf.size() * sizeof(Scalar));
        nb::capsule deleter(data, [](void *p) noexcept { delete[] (Scalar *)p; });
        return nb::ndarray<nb::numpy, Scalar>(data, N, shape, deleter).release();
    }
};

// ---------------------------------------------------------------------------
// Eigen::VectorXd  (= Eigen::Matrix<double, -1, 1>)
//
// Explicit full specialization: takes priority over nanobind's partial Eigen
// specialization.  Accepts numpy arrays (existing behaviour) AND any Python
// sequence of numeric scalars (list, tuple, range-valued, …).
//
// IMPORTANT: this must appear before any type_caster body that calls
// make_caster<Eigen::VectorXd> (e.g. VarIndexType, ScaleType), to prevent an
// implicit instantiation from the Eigen partial spec preceding this definition.
// ---------------------------------------------------------------------------
template <> struct type_caster<Eigen::VectorXd> {
    NB_TYPE_CASTER(Eigen::VectorXd, const_name("numpy.ndarray"))

    bool from_python(handle src, uint32_t flags, cleanup_list *cleanup) noexcept {
        // First: try nanobind's ndarray caster (numpy arrays).
        using Array = nb::ndarray<double, nb::c_contig, nb::device::cpu>;
        auto caster = make_caster<Array>();
        if (caster.from_python(src, flags & ~(uint32_t)nb::detail::cast_flags::accepts_none,
                               cleanup)) {
            const Array &arr = caster.value;
            if (arr.ndim() != 1)
                return false;
            value.resize((Eigen::Index)arr.shape(0));
            std::memcpy(value.data(), arr.data(), arr.shape(0) * sizeof(double));
            return true;
        }
        // Fallback: Python sequence of numeric scalars (list, tuple, …).
        PyErr_Clear();
        if (rejected_sequence_payload(src.ptr())) {
            return false;
        }
        PyObject *seq = PySequence_Fast(src.ptr(), "");
        if (!seq) {
            PyErr_Clear();
            return false;
        }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
        value.resize(n);
        bool ok = true;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject *f = PyNumber_Float(PySequence_Fast_GET_ITEM(seq, i));
            if (!f) {
                PyErr_Clear();
                ok = false;
                break;
            }
            value[i] = PyFloat_AS_DOUBLE(f);
            Py_DECREF(f);
        }
        Py_DECREF(seq);
        return ok;
    }

    static handle from_cpp(const Eigen::VectorXd &src, rv_policy /*policy*/,
                           cleanup_list *cleanup) {
        // rv_policy is intentionally ignored: nanobind cannot safely share an
        // Eigen::VectorXd's internal buffer with Python's GC (no owner object).
        // We always copy. Use Eigen::Ref<> parameters on the C++ side to avoid
        // the copy on the input path instead.
        using Array = nb::ndarray<nb::numpy, double>;
        size_t shape[1] = {(size_t)src.size()};
        double *data = new double[src.size()];
        std::memcpy(data, src.data(), src.size() * sizeof(double));
        nb::capsule deleter(data, [](void *p) noexcept { delete[] (double *)p; });
        Array arr(data, 1, shape, deleter);
        return make_caster<Array>::from_cpp(arr, rv_policy::take_ownership, cleanup);
    }
};

// ---------------------------------------------------------------------------
// Eigen::VectorXi  (= Eigen::Matrix<int, -1, 1>)
//
// Explicit full specialization: accepts numpy int32 arrays (existing behaviour)
// AND any Python sequence of integers (list, tuple, range, …).
//
// IMPORTANT: this must appear before VarIndexType (which calls
// make_caster<Eigen::VectorXi> in its from_cpp std::visit body).
// ---------------------------------------------------------------------------
template <> struct type_caster<Eigen::VectorXi> {
    NB_TYPE_CASTER(Eigen::VectorXi, const_name("numpy.ndarray"))

    bool from_python(handle src, uint32_t flags, cleanup_list *cleanup) noexcept {
        // First: try nanobind's ndarray caster (numpy int32 arrays).
        using Scalar = Eigen::VectorXi::Scalar;
        using Array = nb::ndarray<Scalar, nb::c_contig, nb::device::cpu>;
        auto caster = make_caster<Array>();
        if (caster.from_python(src, flags & ~(uint32_t)nb::detail::cast_flags::accepts_none,
                               cleanup)) {
            const Array &arr = caster.value;
            if (arr.ndim() != 1)
                return false;
            value.resize((Eigen::Index)arr.shape(0));
            std::memcpy(value.data(), arr.data(), arr.shape(0) * sizeof(Scalar));
            return true;
        }
        // Fallback: Python sequence of integers (list, tuple, range, …).
        PyErr_Clear();
        if (rejected_sequence_payload(src.ptr())) {
            return false;
        }
        PyObject *seq = PySequence_Fast(src.ptr(), "");
        if (!seq) {
            PyErr_Clear();
            return false;
        }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
        value.resize(n);
        bool ok = true;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject *as_long = PyNumber_Long(PySequence_Fast_GET_ITEM(seq, i));
            if (!as_long) {
                PyErr_Clear();
                ok = false;
                break;
            }
            int converted;
            bool fits = py_long_to_int32(as_long, converted);
            Py_DECREF(as_long);
            if (!fits) {
                ok = false;
                break;
            }
            value[i] = converted;
        }
        Py_DECREF(seq);
        return ok;
    }

    static handle from_cpp(const Eigen::VectorXi &src, rv_policy /*policy*/,
                           cleanup_list *cleanup) {
        // rv_policy is intentionally ignored: nanobind cannot safely share an
        // Eigen::VectorXi's internal buffer with Python's GC (no owner object).
        // We always copy. Use Eigen::Ref<> parameters on the C++ side to avoid
        // the copy on the input path instead.
        using Scalar = Eigen::VectorXi::Scalar;
        static_assert(sizeof(Scalar) == sizeof(int32_t),
                      "VectorXi::Scalar must be 32-bit on this platform");
        using Array = nb::ndarray<nb::numpy, int32_t>; // int32_t guarantees np.int32 dtype
        size_t shape[1] = {(size_t)src.size()};
        // Always allocate >= 1 so the returned pointer is valid (src.size() can
        // be 0 for empty phase regions); memcpy is skipped in that case to
        // avoid a UBSan "nonnull-attribute" diagnostic from memcpy's src arg.
        int32_t *data = new int32_t[src.size() > 0 ? static_cast<size_t>(src.size()) : 1];
        if (src.size() > 0) {
            std::memcpy(data, src.data(), static_cast<size_t>(src.size()) * sizeof(int32_t));
        }
        nb::capsule deleter(data, [](void *p) noexcept { delete[] (int32_t *)p; });
        Array arr(data, 1, shape, deleter);
        return make_caster<Array>::from_cpp(arr, rv_policy::take_ownership, cleanup);
    }
};

// ---------------------------------------------------------------------------
// VarIndexType  =  std::variant<int, Eigen::VectorXi, std::string, std::vector<std::string>>
//
// Python int    -> int
// Python str    -> std::string
// Python list of str -> std::vector<std::string>
// Python sequence of int (list, range, tuple, numpy int array) -> Eigen::VectorXi
// ---------------------------------------------------------------------------
template <> struct type_caster<tycho::oc::VarIndexType> {
    NB_TYPE_CASTER(tycho::oc::VarIndexType, const_name("int | Sequence[int] | str | list[str]"))

    bool from_python(handle src, uint32_t flags, cleanup_list *cleanup) noexcept {
        // int
        if (PyLong_Check(src.ptr())) {
            int converted;
            if (py_long_to_int32(src.ptr(), converted)) {
                value = converted;
                return true;
            }
        }
        // string
        if (PyUnicode_Check(src.ptr())) {
            Py_ssize_t sz;
            const char *s = PyUnicode_AsUTF8AndSize(src.ptr(), &sz);
            if (s) {
                value = std::string(s, sz);
                return true;
            }
            PyErr_Clear();
        }
        // Try any iterable (list, tuple, range, numpy array) via PySequence_Fast.
        // Note: PySequence_Check returns 0 for range objects (they use mp_subscript
        // rather than sq_item), so we skip that check and call PySequence_Fast directly.
        PyErr_Clear(); // clear any pending error before C API calls
        if (rejected_sequence_payload(src.ptr())) {
            return false;
        }
        PyObject *seq = PySequence_Fast(src.ptr(), "");
        if (!seq) {
            PyErr_Clear();
            return false;
        }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
        if (n == 0) {
            Py_DECREF(seq);
            value = Eigen::VectorXi(0);
            return true;
        }
        PyObject *first = PySequence_Fast_GET_ITEM(seq, 0); // borrowed
        // List of strings?
        if (PyUnicode_Check(first)) {
            std::vector<std::string> vs;
            bool ok = true;
            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject *item = PySequence_Fast_GET_ITEM(seq, i);
                if (!PyUnicode_Check(item)) {
                    ok = false;
                    break;
                }
                Py_ssize_t ssz;
                const char *ss = PyUnicode_AsUTF8AndSize(item, &ssz);
                if (!ss) {
                    PyErr_Clear();
                    ok = false;
                    break;
                }
                vs.emplace_back(ss, ssz);
            }
            Py_DECREF(seq);
            if (ok) {
                value = std::move(vs);
                return true;
            }
            return false;
        }
        // Sequence of ints -> VectorXi
        {
            Eigen::VectorXi v(n);
            bool ok = true;
            for (Py_ssize_t i = 0; i < n; ++i) {
                PyObject *item = PySequence_Fast_GET_ITEM(seq, i);
                PyObject *as_long = PyNumber_Long(item);
                if (!as_long) {
                    PyErr_Clear();
                    ok = false;
                    break;
                }
                int converted;
                bool fits = py_long_to_int32(as_long, converted);
                Py_DECREF(as_long);
                if (!fits) {
                    ok = false;
                    break;
                }
                v[i] = converted;
            }
            Py_DECREF(seq);
            if (ok) {
                value = std::move(v);
                return true;
            }
        }
        return false;
    }

    static handle from_cpp(const tycho::oc::VarIndexType &src, rv_policy policy,
                           cleanup_list *cleanup) {
        return std::visit(
            [&](const auto &v) -> handle {
                return make_caster<std::decay_t<decltype(v)>>::from_cpp(v, policy, cleanup);
            },
            src);
    }
};

// ---------------------------------------------------------------------------
// std::vector<Eigen::VectorXd>
//
// Python list of numpy arrays OR list of sequences (list-of-lists, list-of-tuples)
// -> std::vector<Eigen::VectorXd>.
// Returned from C++ as a Python list of 1-D numpy arrays.
// ---------------------------------------------------------------------------
template <> struct type_caster<std::vector<Eigen::VectorXd>> {
    using T = std::vector<Eigen::VectorXd>;
    NB_TYPE_CASTER(T, const_name("list[numpy.ndarray]"))

    bool from_python(handle src, uint32_t flags, cleanup_list *cleanup) noexcept {
        PyObject *seq = PySequence_Fast(src.ptr(), "");
        if (!seq) {
            PyErr_Clear();
            return false;
        }
        Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
        value.resize((size_t)n);
        for (Py_ssize_t i = 0; i < n; ++i) {
            handle item(PySequence_Fast_GET_ITEM(seq, i)); // borrowed ref
            // First: try nanobind's Eigen VectorXd caster (handles numpy arrays).
            auto caster = make_caster<Eigen::VectorXd>();
            if (caster.from_python(item, flags, cleanup)) {
                value[i] = std::move(caster.value);
                continue;
            }
            // Fallback: treat element as a Python sequence of scalars.
            PyErr_Clear();
            if (rejected_sequence_payload(item.ptr())) {
                Py_DECREF(seq);
                return false;
            }
            PyObject *sub = PySequence_Fast(item.ptr(), "");
            if (!sub) {
                PyErr_Clear();
                Py_DECREF(seq);
                return false;
            }
            Py_ssize_t m = PySequence_Fast_GET_SIZE(sub);
            value[i].resize(m);
            bool ok = true;
            for (Py_ssize_t j = 0; j < m; ++j) {
                PyObject *f = PyNumber_Float(PySequence_Fast_GET_ITEM(sub, j));
                if (!f) {
                    PyErr_Clear();
                    ok = false;
                    break;
                }
                value[i][j] = PyFloat_AS_DOUBLE(f);
                Py_DECREF(f);
            }
            Py_DECREF(sub);
            if (!ok) {
                Py_DECREF(seq);
                return false;
            }
        }
        Py_DECREF(seq);
        return true;
    }

    static handle from_cpp(const T &src, rv_policy /*policy*/, cleanup_list *cleanup) {
        // Each element is an independent Python object in a new list; always copy.
        PyObject *list = PyList_New((Py_ssize_t)src.size());
        if (!list)
            return handle();
        for (Py_ssize_t i = 0; i < (Py_ssize_t)src.size(); ++i) {
            handle h =
                make_caster<Eigen::VectorXd>::from_cpp(src[i], rv_policy::take_ownership, cleanup);
            if (!h) {
                Py_DECREF(list);
                return handle();
            }
            PyList_SET_ITEM(list, i, h.ptr()); // steals reference
        }
        return handle(list);
    }
};

// ---------------------------------------------------------------------------
// std::variant<double, Eigen::VectorXd>  (inline value type for boundary values)
//
// Python float/int -> double
// Python numpy array -> Eigen::VectorXd
// Python sequence of float (list, tuple) -> Eigen::VectorXd
// ---------------------------------------------------------------------------
template <> struct type_caster<std::variant<double, Eigen::VectorXd>> {
    using T = std::variant<double, Eigen::VectorXd>;
    NB_TYPE_CASTER(T, const_name("float | numpy.ndarray | Sequence[float]"))

    bool from_python(handle src, uint32_t flags, cleanup_list *cleanup) noexcept {
        // float
        if (PyFloat_Check(src.ptr())) {
            value = PyFloat_AS_DOUBLE(src.ptr());
            return true;
        }
        // int -> double
        if (PyLong_Check(src.ptr())) {
            long v = PyLong_AsLong(src.ptr());
            if (!PyErr_Occurred()) {
                value = (double)v;
                return true;
            }
            PyErr_Clear();
        }
        // numpy array -> VectorXd (fast path via no-throw make_caster API)
        {
            auto vc = make_caster<Eigen::VectorXd>();
            if (vc.from_python(src, flags, cleanup)) {
                value = std::move(vc.value);
                return true;
            }
        }
        // Python sequence (list, tuple, range, numpy array) -> VectorXd
        {
            if (rejected_sequence_payload(src.ptr())) {
                return false;
            }
            PyObject *seq = PySequence_Fast(src.ptr(), "");
            if (seq) {
                Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
                Eigen::VectorXd v(n);
                bool ok = true;
                for (Py_ssize_t i = 0; i < n; ++i) {
                    PyObject *item = PySequence_Fast_GET_ITEM(seq, i);
                    PyObject *f = PyNumber_Float(item);
                    if (!f) {
                        PyErr_Clear();
                        ok = false;
                        break;
                    }
                    v[i] = PyFloat_AS_DOUBLE(f);
                    Py_DECREF(f);
                }
                Py_DECREF(seq);
                if (ok) {
                    value = std::move(v);
                    return true;
                }
            } else {
                PyErr_Clear();
            }
        }
        return false;
    }

    static handle from_cpp(const T &src, rv_policy policy, cleanup_list *cleanup) {
        return std::visit(
            [&](const auto &v) -> handle {
                return make_caster<std::decay_t<decltype(v)>>::from_cpp(v, policy, cleanup);
            },
            src);
    }
};

// ---------------------------------------------------------------------------
// ScaleType  =  std::variant<double, Eigen::VectorXd, tycho::ScaleModes, std::string>
//
// Python  None         -> tycho::ScaleModes::NONE
// Python  ScaleModes   -> tycho::ScaleModes (enum value)
// Python  str          -> std::string
// Python  float        -> double
// Python  array        -> Eigen::VectorXd
// ---------------------------------------------------------------------------
template <> struct type_caster<tycho::oc::ScaleType> {
    NB_TYPE_CASTER(tycho::oc::ScaleType,
                   const_name("Union[float, numpy.ndarray, optimal_control.ScaleModes, str, None]"))

    bool from_python(handle src, uint32_t flags, cleanup_list *cleanup) noexcept {
        if (src.is_none()) {
            value = tycho::ScaleModes::NONE;
            return true;
        }
        // ScaleModes enum (nb::enum_<ScaleModes>)
        {
            auto sc = make_caster<tycho::ScaleModes>();
            if (sc.from_python(src, flags, cleanup)) {
                value = sc.value;
                return true;
            }
        }
        if (PyUnicode_Check(src.ptr())) {
            Py_ssize_t sz;
            const char *s = PyUnicode_AsUTF8AndSize(src.ptr(), &sz);
            if (!s) {
                PyErr_Clear();
                return false;
            }
            value = std::string(s, static_cast<size_t>(sz));
            return true;
        }
        if (PyFloat_Check(src.ptr())) {
            value = PyFloat_AS_DOUBLE(src.ptr());
            return true;
        }
        if (PyLong_Check(src.ptr())) {
            double d = PyLong_AsDouble(src.ptr());
            if (PyErr_Occurred()) {
                PyErr_Clear();
                return false;
            }
            value = d;
            return true;
        }
        {
            auto vc = make_caster<Eigen::VectorXd>();
            if (vc.from_python(src, flags, cleanup)) {
                value = std::move(vc.value);
                return true;
            }
        }
        return false;
    }

    static handle from_cpp(tycho::oc::ScaleType src, rv_policy policy, cleanup_list *cleanup) {
        return std::visit(
            [&](auto &&v) -> handle {
                using T = std::decay_t<decltype(v)>;
                return make_caster<T>::from_cpp(std::forward<decltype(v)>(v), policy, cleanup);
            },
            src);
    }
};

} // namespace detail
} // namespace nanobind
