// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

// The Eigen trait specializations that let Eigen::Array<double, W, 1> serve as
// a Matrix scalar. hven registers them for its own Eigen aliases, and hven's
// headers reach the same translation units tycho's do, where a second
// definition of a specialization is a redefinition error. So tycho uses hven's
// rather than repeating them; this is the one tycho file that names hven's
// header. Tycho code that uses Eigen::Array<double, W, 1> as a matrix scalar
// must reach this header.

#pragma once

#include <hven/detail/interior/typedefs/super_scalar_traits.h>
