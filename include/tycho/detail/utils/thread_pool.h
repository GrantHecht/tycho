// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

// The thread pool is hven's, so that a process running both libraries has
// exactly one. This is the one tycho file that names hven's header; the names
// below are what tycho code reaches the pool through.

#pragma once

#include <hven/detail/util/thread_pool.h>

namespace tycho::utils {

using ::hven::detail::get_num_threads;
using ::hven::detail::is_pool_worker;
using ::hven::detail::parallel_blocks;
using ::hven::detail::parallel_sequence;
using ::hven::detail::parallel_task;
using ::hven::detail::set_num_threads;
using ::hven::detail::task;
using ::hven::detail::thread_pool;
using ::hven::detail::ThreadPool;
using ::hven::detail::ThreadPoolTestAccess;
using ::hven::detail::use_thread_pool;

} // namespace tycho::utils
