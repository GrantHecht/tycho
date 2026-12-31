// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================
//
// This header brings hven's piece-interface names into `tycho::solvers`.
// Each name is listed one by one because a using-directive on `hven` would
// also bring in its nested namespaces and every solver type. The Eigen aliases
// are tycho's own (detail/typedefs/eigen_types.h, included here). The thread
// pool and TypeStorage are forwarded by detail/utils/thread_pool.h and
// detail/utils/type_storage.h.

#pragma once

#include <hven/model/constraint_function.h>
#include <hven/model/objective_function.h>
#include <hven/model/parsed_io_flags.h>
#include <hven/model/piece_interfaces.h>
#include <hven/model/sizable_spec.h>
#include <hven/model/solver_indexing_data.h>
#include <hven/model/solver_interface_adapter.h>
#include <hven/model/threading_flags.h>

#include "tycho/detail/typedefs/eigen_types.h"

namespace tycho::solvers {

using ::hven::ConstraintBase;
using ::hven::ConstraintFunction;
using ::hven::ConstraintInterface;
using ::hven::ConstraintModel;
using ::hven::kkt_canonical_lock_col;
using ::hven::ObjectiveBase;
using ::hven::ObjectiveFunction;
using ::hven::ObjectiveInterface;
using ::hven::ObjectiveModel;
using ::hven::ParsedIoFlags;
using ::hven::SizableSpec;
using ::hven::SolverConstraintSpec;
using ::hven::SolverIndexingData;
using ::hven::SolverObjectiveSpec;
using ::hven::ThreadingFlags;

} // namespace tycho::solvers
