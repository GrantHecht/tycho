// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

// The Eigen trait specializations that let Eigen::Array<double, W, 1> serve as
// a Matrix scalar. hven registers them for its own Eigen aliases, and hven's
// headers reach the same translation units tycho's do. A specialization may be
// defined only once in a program, so tycho uses hven's rather than repeating
// them; this is the one tycho file that names hven's header.

#pragma once

#include <hven/detail/interior/typedefs/super_scalar_traits.h>
