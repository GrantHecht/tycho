// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================
//
// This file includes hven's detail headers because hven has no public setter by
// name; the options field tables are the only generic access to fields.

#include "hven_options_bind.h"
#include "tycho/detail/solvers/engines.h"

#include <hven/detail/ipm/ipm_options_fields.h>
#include <hven/detail/sqp/sqp_options_fields.h>
#include <hven/solver/options_reference.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <fmt/format.h>
#include <nanobind/stl/string.h>

namespace tycho {
namespace {

constexpr std::string_view kExperimentalPrefix = "experimental.";

/// The interior-point engine's phase sequence. Each stage of a solve sets it from its mode.
constexpr std::string_view kPhasesName = "phases";

inline const std::vector<hven::OptionInfo> &option_info(const hven::IpmOptions &) {
    return hven::ipm_option_info();
}

inline const std::vector<hven::OptionInfo> &option_info(const hven::SqpOptions &) {
    return hven::sqp_option_info();
}

inline const char *engine_name(const hven::IpmOptions &) { return "IpmSolver"; }
inline const char *engine_name(const hven::SqpOptions &) { return "SqpSolver"; }

std::string python_type_name(nb::handle value) {
    nb::object name = nb::getattr(value.type(), "__name__");
    return nb::cast<std::string>(name);
}

[[noreturn]] void throw_wrong_type(const std::string &name, const std::string &expected,
                                   nb::handle value) {
    const std::string msg =
        fmt::format("option '{}': expected {}, got {}", name, expected, python_type_name(value));
    throw nb::type_error(msg.c_str());
}

[[noreturn]] void throw_range_error(const std::string &name, nb::handle value,
                                    const std::string &expected) {
    const std::string rendered = nb::cast<std::string>(nb::str(value));
    const std::string msg =
        fmt::format("option '{}': value {} is out of range for {}", name, rendered, expected);
    throw nb::value_error(msg.c_str());
}

[[noreturn]] void throw_callback(const std::string &name) {
    const std::string msg =
        fmt::format("option '{}' is a callback and can only be set from C++", name);
    throw nb::type_error(msg.c_str());
}

/// A Python integer as a 64-bit one. Accepts what has __index__ (numpy's
/// integers do), but not a bool.
long long convert_integer(nb::handle value, const std::string &name, const std::string &expected) {
    if (nb::isinstance<nb::bool_>(value) || !PyIndex_Check(value.ptr()))
        throw_wrong_type(name, expected, value);
    nb::object index = nb::steal<nb::object>(PyNumber_Index(value.ptr()));
    if (!index.is_valid()) {
        PyErr_Clear();
        throw_wrong_type(name, expected, value);
    }
    int overflow = 0;
    const long long number = PyLong_AsLongLongAndOverflow(index.ptr(), &overflow);
    if (overflow != 0)
        throw_range_error(name, value, expected);
    return number;
}

/// A Python real number as a double: float, int and numpy's scalars, but not a
/// bool, a str or a complex number.
double convert_real(nb::handle value, const std::string &name, const std::string &expected) {
    if (nb::isinstance<nb::bool_>(value) || PyComplex_Check(value.ptr()) ||
        !PyNumber_Check(value.ptr()))
        throw_wrong_type(name, expected, value);
    nb::object real = nb::steal<nb::object>(PyNumber_Float(value.ptr()));
    if (!real.is_valid()) {
        const bool too_large = PyErr_ExceptionMatches(PyExc_OverflowError) != 0;
        PyErr_Clear();
        if (too_large)
            throw_range_error(name, value, expected);
        throw_wrong_type(name, expected, value);
    }
    return PyFloat_AS_DOUBLE(real.ptr());
}

template <class T>
T convert_value(nb::handle value, const std::string &name, const std::string &expected) {
    if constexpr (std::is_same_v<T, bool>) {
        if (!nb::isinstance<nb::bool_>(value))
            throw_wrong_type(name, expected, value);
        return nb::cast<bool>(value);
    } else if constexpr (std::is_same_v<T, std::string>) {
        if (!nb::isinstance<nb::str>(value))
            throw_wrong_type(name, expected, value);
        return nb::cast<std::string>(value);
    } else if constexpr (std::is_enum_v<T>) {
        if (!nb::isinstance<nb::str>(value))
            throw_wrong_type(name, expected, value);
        const std::string text = nb::cast<std::string>(value);
        std::string valid;
        for (const auto &entry : hven::detail::enumerators<T>()) {
            if (text == entry.name)
                return entry.value;
            if (!valid.empty())
                valid += ", ";
            valid += entry.name;
        }
        const std::string msg =
            fmt::format("option '{}': '{}' is not one of {}", name, text, valid);
        throw nb::value_error(msg.c_str());
    } else if constexpr (std::is_integral_v<T>) {
        const long long number = convert_integer(value, name, expected);
        if (number < static_cast<long long>(std::numeric_limits<T>::min()) ||
            number > static_cast<long long>(std::numeric_limits<T>::max()))
            throw_range_error(name, value, expected);
        return static_cast<T>(number);
    } else if constexpr (std::is_floating_point_v<T>) {
        return static_cast<T>(convert_real(value, name, expected));
    } else if constexpr (hven::detail::IsOptional<T>::value) {
        using U = typename T::value_type;
        if (value.is_none())
            return std::nullopt;
        return convert_value<U>(value, name, hven::detail::option_type_name<U>());
    } else if constexpr (hven::detail::IsStdVector<T>::value) {
        using U = typename T::value_type;
        if (!(nb::isinstance<nb::list>(value) || nb::isinstance<nb::tuple>(value)))
            throw_wrong_type(name, expected, value);
        nb::object seq_object = nb::steal<nb::object>(PySequence_Fast(value.ptr(), ""));
        PyObject *seq = seq_object.ptr();
        const Py_ssize_t count = PySequence_Fast_GET_SIZE(seq);
        T result;
        result.reserve(static_cast<std::size_t>(count));
        for (Py_ssize_t i = 0; i < count; ++i) {
            nb::handle item = PySequence_Fast_GET_ITEM(seq, i);
            result.push_back(convert_value<U>(item, name, hven::detail::option_type_name<U>()));
        }
        return result;
    } else {
        static_assert(sizeof(T) == 0, "unsupported option field type");
    }
}

template <class T> nb::object to_python_value(const T &value) {
    if constexpr (std::is_same_v<T, bool>) {
        return nb::cast(value);
    } else if constexpr (std::is_enum_v<T>) {
        return nb::str(hven::detail::EnumTraits<T>::name(value));
    } else if constexpr (std::is_integral_v<T>) {
        return nb::cast(static_cast<long long>(value));
    } else if constexpr (std::is_floating_point_v<T>) {
        return nb::cast(static_cast<double>(value));
    } else if constexpr (std::is_same_v<T, std::string>) {
        return nb::str(value.c_str(), value.size());
    } else if constexpr (hven::detail::IsOptional<T>::value) {
        if (!value)
            return nb::none();
        return to_python_value(*value);
    } else if constexpr (hven::detail::IsStdVector<T>::value) {
        nb::list result;
        for (const auto &entry : value)
            result.append(to_python_value(entry));
        return result;
    } else {
        static_assert(sizeof(T) == 0, "unsupported option field type");
    }
}

bool meta_matches(const hven::detail::OptionMeta &meta, std::string_view name) {
    return name.size() == meta.prefix.size() + meta.member.size() &&
           name.substr(0, meta.prefix.size()) == meta.prefix &&
           name.substr(meta.prefix.size()) == meta.member;
}

const hven::OptionInfo *find_info(const std::vector<hven::OptionInfo> &infos,
                                  const std::string &name) {
    for (const hven::OptionInfo &info : infos)
        if (info.name == name)
            return &info;
    return nullptr;
}

bool is_experimental(const hven::OptionInfo &info) {
    return info.tier == hven::OptionTier::kExperimental &&
           info.name.starts_with(kExperimentalPrefix);
}

nb::object experimental_to_python(const std::string &text, const hven::OptionInfo &info) {
    if (info.type == "bool")
        return nb::cast(text == "true");
    if (info.type == "int" || info.type == "Index")
        return nb::cast(static_cast<long long>(std::stoll(text)));
    if (info.type == "double")
        return nb::cast(std::stod(text));
    return nb::str(text.c_str(), text.size());
}

void set_experimental(hven::ExperimentalOptions &experimental, std::string_view key,
                      const hven::OptionInfo &info, nb::handle value) {
    if (nb::isinstance<nb::bool_>(value)) {
        experimental.set(key, hven::ExperimentalValue(nb::cast<bool>(value)));
    } else if (nb::isinstance<nb::str>(value)) {
        const std::string text = nb::cast<std::string>(value);
        experimental.set(key, std::string_view(text));
    } else if (PyIndex_Check(value.ptr())) {
        experimental.set(key, hven::ExperimentalValue(static_cast<std::int64_t>(
                                  convert_integer(value, info.name, info.type))));
    } else {
        experimental.set(key, hven::ExperimentalValue(convert_real(value, info.name, info.type)));
    }
}

template <class Options> std::vector<std::string> collect_names(bool include_callbacks) {
    Options options{};
    std::vector<std::string> names;
    hven::detail::for_each_option(options,
                                  [&](const hven::detail::OptionMeta &meta, const auto &field) {
                                      using V = std::remove_cvref_t<decltype(field)>;
                                      if constexpr (std::is_same_v<V, hven::ExperimentalOptions>) {
                                          return;
                                      } else if constexpr (hven::detail::IsStdFunction<V>::value) {
                                          if (include_callbacks)
                                              names.push_back(meta.name());
                                      } else if (!meta_matches(meta, kPhasesName)) {
                                          names.push_back(meta.name());
                                      }
                                  });
    for (const hven::OptionInfo &info : option_info(options))
        if (is_experimental(info))
            names.push_back(info.name);
    return names;
}

template <class Options> const std::vector<std::string> &option_names() {
    static const std::vector<std::string> names = collect_names<Options>(false);
    return names;
}

template <class Options> const std::vector<std::string> &all_option_names() {
    static const std::vector<std::string> names = collect_names<Options>(true);
    return names;
}

template <class Options> [[noreturn]] void throw_unknown_option(const std::string &name) {
    const std::size_t dot = name.rfind('.');
    const std::string suffix = dot == std::string::npos ? name : name.substr(dot + 1);
    std::string msg = fmt::format("'{}' is not an option of {}", name, engine_name(Options{}));
    if (!suffix.empty()) {
        std::string suggestions;
        int count = 0;
        for (const std::string &candidate : all_option_names<Options>()) {
            if (candidate.find(suffix) == std::string::npos)
                continue;
            if (count == 0)
                suggestions = " (did you mean ";
            else
                suggestions += ", ";
            suggestions += candidate;
            if (++count == 5)
                break;
        }
        if (count != 0) {
            suggestions += "?)";
            msg += suggestions;
        }
    }
    throw nb::key_error(msg.c_str());
}

template <class Options> nb::object read_option(const Options &options, const std::string &name) {
    bool found = false;
    nb::object result;
    hven::detail::for_each_option(options,
                                  [&](const hven::detail::OptionMeta &meta, const auto &field) {
                                      if (found)
                                          return;
                                      using V = std::remove_cvref_t<decltype(field)>;
                                      if constexpr (std::is_same_v<V, hven::ExperimentalOptions>) {
                                          return;
                                      } else if (!meta_matches(meta, name)) {
                                          return;
                                      } else {
                                          found = true;
                                          if constexpr (hven::detail::IsStdFunction<V>::value)
                                              throw_callback(name);
                                          else
                                              result = to_python_value(field);
                                      }
                                  });
    if (found)
        return result;
    const hven::OptionInfo *info = find_info(option_info(options), name);
    if (info == nullptr || !is_experimental(*info))
        throw_unknown_option<Options>(name);
    // hven treats an unset key differently from one set to its default, so show which it is.
    const std::string_view key = std::string_view(name).substr(kExperimentalPrefix.size());
    if (!options.experimental.is_set(key))
        return nb::none();
    return experimental_to_python(options.experimental.get(key), *info);
}

template <class Options>
void assign_option(Options &options, const std::string &name, nb::handle value) {
    if constexpr (std::is_same_v<Options, hven::IpmOptions>) {
        if (name == kPhasesName)
            throw nb::value_error("option 'phases' is set by each solve: use solve(mode=...) to "
                                  "choose between optimality and feasibility, and "
                                  "solve(presolve=True) for a feasibility stage first");
    }
    bool found = false;
    hven::detail::for_each_option(options, [&](const hven::detail::OptionMeta &meta, auto &field) {
        if (found)
            return;
        using V = std::remove_cvref_t<decltype(field)>;
        if constexpr (std::is_same_v<V, hven::ExperimentalOptions>) {
            return;
        } else if (!meta_matches(meta, name)) {
            return;
        } else {
            found = true;
            if constexpr (hven::detail::IsStdFunction<V>::value)
                throw_callback(name);
            else
                field = convert_value<V>(value, name, hven::detail::option_type_name<V>());
        }
    });
    if (found)
        return;
    const hven::OptionInfo *info = find_info(option_info(options), name);
    if (info == nullptr || !is_experimental(*info))
        throw_unknown_option<Options>(name);
    const std::string_view key = std::string_view(name).substr(kExperimentalPrefix.size());
    if (value.is_none())
        options.experimental.reset(key);
    else
        set_experimental(options.experimental, key, *info, value);
}

template <class Options>
void set_option_impl(Options &target, const std::string &name, nb::handle value,
                     const void *engine) {
    Options copy = target;
    assign_option(copy, name, value);
    hven::validate(copy);
    solvers::change_idle_engine(engine, [&] { target = copy; });
}

template <class Options>
void update_options_impl(Options &target, nb::handle values, const void *engine) {
    if (!nb::isinstance<nb::dict>(values)) {
        const std::string msg =
            fmt::format("update: expected dict, got {}", python_type_name(values));
        throw nb::type_error(msg.c_str());
    }
    Options copy = target;
    nb::dict mapping = nb::borrow<nb::dict>(values);
    for (auto item : mapping) {
        if (!nb::isinstance<nb::str>(item.first)) {
            const std::string msg = fmt::format("update: option name must be str, got {}",
                                                python_type_name(item.first));
            throw nb::type_error(msg.c_str());
        }
        const std::string name = nb::cast<std::string>(item.first);
        assign_option(copy, name, item.second);
    }
    hven::validate(copy);
    solvers::change_idle_engine(engine, [&] { target = copy; });
}

template <class Options> nb::list names_list() {
    nb::list result;
    for (const std::string &name : option_names<Options>())
        result.append(nb::str(name.c_str(), name.size()));
    return result;
}

template <class Options> bool contains_name(const std::string &name) {
    const std::vector<std::string> &names = option_names<Options>();
    return std::find(names.begin(), names.end(), name) != names.end();
}

template <class Options> nb::list items_for(const Options &options) {
    nb::list result;
    for (const std::string &name : option_names<Options>()) {
        nb::str key(name.c_str(), name.size());
        nb::object value = read_option(options, name);
        result.append(nb::make_tuple(key, value));
    }
    return result;
}

template <class Options> nb::dict to_dict_for(const Options &options) {
    nb::dict result;
    for (const std::string &name : option_names<Options>()) {
        nb::str key(name.c_str(), name.size());
        result[key] = read_option(options, name);
    }
    return result;
}

template <class Options> nb::dict changed_for(const Options &options) {
    const Options defaults{};
    nb::dict changed;
    for (const std::string &name : option_names<Options>()) {
        nb::object current = read_option(options, name);
        nb::object fallback = read_option(defaults, name);
        if (!current.equal(fallback)) {
            nb::str key(name.c_str(), name.size());
            changed[key] = current;
        }
    }
    return changed;
}

const char *tier_word(hven::OptionTier tier) {
    switch (tier) {
    case hven::OptionTier::kUser:
        return "stable";
    case hven::OptionTier::kAdvanced:
        return "advanced";
    case hven::OptionTier::kExperimental:
        return "experimental";
    }
    return "unknown";
}

template <class Options> std::string describe_for(const Options &options, const std::string &name) {
    const hven::OptionInfo *info = find_info(option_info(options), name);
    if (info == nullptr)
        throw_unknown_option<Options>(name);
    return fmt::format("name: {}\ntype: {}\ndefault: {}\naccepted: {}\ntier: {}\n{}", info->name,
                       info->type, info->default_value, info->range, tier_word(info->tier),
                       info->doc);
}

template <class Options> std::string dump_for(const Options &options) {
    std::ostringstream stream;
    hven::dump_options(options, stream);
    return stream.str();
}

template <class F> decltype(auto) visit_view(const EngineOptionsView &view, F &&f) {
    return std::visit([&](const auto *target) -> decltype(auto) { return f(*target); },
                      view.target);
}

template <class F> decltype(auto) visit_view(EngineOptionsView &view, F &&f) {
    return std::visit([&](auto *target) -> decltype(auto) { return f(*target); }, view.target);
}

bool views_equal(const EngineOptionsView &left, const EngineOptionsView &right) {
    if (left.target.index() != right.target.index())
        return false;
    return visit_view(left, [&](const auto &left_options) {
        using Options = std::remove_cvref_t<decltype(left_options)>;
        const Options *right_options = std::get<Options *>(right.target);
        nb::list left_items = items_for(left_options);
        nb::list right_items = items_for(*right_options);
        return left_items.equal(right_items);
    });
}

} // namespace

void update_options(hven::IpmOptions &options, nb::handle values, const void *engine) {
    update_options_impl(options, values, engine);
}

void update_options(hven::SqpOptions &options, nb::handle values, const void *engine) {
    update_options_impl(options, values, engine);
}

std::size_t count_changed(const hven::IpmOptions &options) { return changed_for(options).size(); }

std::size_t count_changed(const hven::SqpOptions &options) { return changed_for(options).size(); }

void TychoBind<EngineOptionsView>::build(nb::module_ &m) {
    nb::class_<EngineOptionsView> cls(
        m, "EngineOptions",
        R"doc(Python's view of one engine's options, addressed by hven's own names::

    ipm.options["common.max_iterations"] = 200
    ipm.options.update({"common.optimality_tol": 1e-8,
                        "advanced.acceptance_mode": "kFunnel"})

Option names, defaults and limits are hven's. Experimental options
(``experimental.``) can change in any hven release. An experimental option that
is not set reads as None: its value then depends on the other options, and
``describe()`` shows its default. At the start of an interior-point solve Tycho
gives hven the value 1.1 for experimental.ipm.violation_limit_factor where it
is unset and the search is not the classic one; describe() shows hven's own
default.)doc");

    cls.def(
        "__getitem__",
        [](const EngineOptionsView &self, const std::string &name) -> nb::object {
            return visit_view(self,
                              [&](const auto &options) { return read_option(options, name); });
        },
        nb::arg("name"),
        R"doc(Read one option by hven's name.

Returns the value as the matching Python type, and None for an experimental
option that is not set. An unknown name raises KeyError, a callback option
TypeError.)doc");

    cls.def(
        "__setitem__",
        [](EngineOptionsView &self, const std::string &name, nb::handle value) {
            visit_view(self,
                       [&](auto &options) { set_option_impl(options, name, value, self.engine); });
        },
        nb::arg("name"), nb::arg("value").none(),
        R"doc(Set one option by hven's name.

The value is applied to a copy, validated, and only then assigned; a rejected
value leaves the options unchanged. None unsets an experimental option. An
unknown name raises KeyError. Raises ValueError while a solve runs on this
engine.)doc");

    cls.def(
        "__contains__",
        [](const EngineOptionsView &self, nb::handle key) {
            if (!nb::isinstance<nb::str>(key))
                return false;
            const std::string name = nb::cast<std::string>(key);
            return visit_view(self, [&](const auto &options) {
                using Options = std::remove_cvref_t<decltype(options)>;
                return contains_name<Options>(name);
            });
        },
        nb::arg("name"), R"doc(Whether ``name`` is one of ``keys()``.)doc");

    cls.def(
        "__len__",
        [](const EngineOptionsView &self) {
            return visit_view(self, [](const auto &options) {
                using Options = std::remove_cvref_t<decltype(options)>;
                return option_names<Options>().size();
            });
        },
        R"doc(Number of named options, excluding callback fields.)doc");

    cls.def(
        "__iter__",
        [](const EngineOptionsView &self) -> nb::object {
            return visit_view(self, [](const auto &options) -> nb::object {
                using Options = std::remove_cvref_t<decltype(options)>;
                nb::object names = names_list<Options>();
                nb::object iterator = nb::steal<nb::object>(PyObject_GetIter(names.ptr()));
                if (!iterator.is_valid())
                    throw nb::python_error();
                return iterator;
            });
        },
        R"doc(Iterate over option names in hven's order, excluding callback fields.)doc");

    cls.def(
        "keys",
        [](const EngineOptionsView &self) -> nb::list {
            return visit_view(self, [](const auto &options) {
                using Options = std::remove_cvref_t<decltype(options)>;
                return names_list<Options>();
            });
        },
        R"doc(List of option names in hven's order.

Left out are the callback fields and ``phases``, which every solve sets from
its ``mode`` and ``presolve`` arguments.)doc");

    cls.def(
        "items",
        [](const EngineOptionsView &self) -> nb::list {
            return visit_view(self, [](const auto &options) { return items_for(options); });
        },
        R"doc(List of ``(name, value)`` pairs in hven's order, without callback fields.)doc");

    cls.def(
        "to_dict",
        [](const EngineOptionsView &self) -> nb::dict {
            return visit_view(self, [](const auto &options) { return to_dict_for(options); });
        },
        R"doc(Dict mapping each option name to its current value; callbacks are omitted.

Passing it to a new engine of the same kind gives that engine the same options.)doc");

    cls.def(
        "update",
        [](EngineOptionsView &self, nb::handle values) {
            visit_view(self,
                       [&](auto &options) { update_options_impl(options, values, self.engine); });
        },
        nb::arg("values"),
        R"doc(Update every entry of a name-to-value dict on a copy and validate once.

Any failure — an unknown name, a bad value, or a failed validation — leaves
the options unchanged.)doc");

    cls.def(
        "describe",
        [](const EngineOptionsView &self, const std::string &name) {
            return visit_view(self,
                              [&](const auto &options) { return describe_for(options, name); });
        },
        nb::arg("name"),
        R"doc(Human-readable OptionInfo for ``name``.

Includes the name, type, default, accepted values, stability tier and full text.)doc");

    cls.def(
        "changed",
        [](const EngineOptionsView &self) -> nb::dict {
            return visit_view(self, [](const auto &options) { return changed_for(options); });
        },
        R"doc(Dict of options whose values differ from hven's defaults.

An experimental option is listed when it is set, also when its value is the
default.)doc");

    cls.def(
        "__repr__",
        [](const EngineOptionsView &self) {
            return visit_view(self, [](const auto &options) { return dump_for(options); });
        },
        R"doc(hven's dump_options text for the current options.)doc");

    cls.def(
        "__eq__",
        [](const EngineOptionsView &left, const EngineOptionsView &right) {
            return views_equal(left, right);
        },
        nb::arg("other"), nb::is_operator(),
        R"doc(Equal to another view of the same engine kind when all items() are equal.)doc");

    m.attr("EngineOptions").attr("__hash__") = nb::none();
}

} // namespace tycho
