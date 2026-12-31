// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

#pragma once
#ifdef TYCHO_PYTHON_BINDINGS

#include "function_registry.h"

#include <cstddef>
#include <variant>

#include <hven/ipm/ipm_options.h>
#include <hven/sqp/sqp_options.h>

namespace tycho {

/// Python's view of one engine's options. It points into the engine it was
/// read from; the binding keeps that engine alive.
struct EngineOptionsView {
    std::variant<hven::IpmOptions *, hven::SqpOptions *> target;
    const void *engine; ///< The engine that owns `target`; a running solve refuses changes to it.
};

/// Sets every entry of `values` (name to value) on `options`, or none of them. `engine` is the
/// engine that owns `options`; leave it null for options no engine holds yet.
void update_options(hven::IpmOptions &options, nb::handle values, const void *engine = nullptr);
void update_options(hven::SqpOptions &options, nb::handle values, const void *engine = nullptr);

/// The number of options that `EngineOptions.changed()` lists.
std::size_t count_changed(const hven::IpmOptions &options);
std::size_t count_changed(const hven::SqpOptions &options);

template <> struct TychoBind<EngineOptionsView> {
    static void build(nb::module_ &m);
};

} // namespace tycho

#endif // TYCHO_PYTHON_BINDINGS
