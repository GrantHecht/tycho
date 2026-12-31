///////////////////////////////////////////////////////////////////////////////
// Benchmark runtime initialization — compiled once into bench_all.
// Decoupled from per-TU headers so lightweight benchmarks (utils, kepler)
// don't pay for solver/OC header processing.
///////////////////////////////////////////////////////////////////////////////

#include <tycho/utils.h>

namespace {
const bool g_bench_init = [] {
    tycho::utils::BumpAllocator::resize(256, 256);
    return true;
}();
} // namespace
