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
//   - Namespace renamed: asset -> tycho::utils
// =============================================================================

#pragma once

namespace tycho::utils {

/// @brief Turn on ANSI escape sequence processing for the standard output console.
///
/// Only the Windows console needs this; the function does nothing elsewhere. A
/// failure to query or set the console mode is printed and otherwise ignored.
void enable_color_console();

} // namespace tycho::utils
