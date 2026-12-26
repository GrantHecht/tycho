// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

// The thread pool is hven's, so that a process running both libraries has
// exactly one. This is the one tycho file that names hven's header; the names
// below are what tycho code reaches the pool through.

#pragma once

#include <hven/detail/interior/utils/thread_pool.h>

namespace tycho::utils {

using ::hven::utils::get_num_threads;
using ::hven::utils::is_pool_worker;
using ::hven::utils::parallel_blocks;
using ::hven::utils::parallel_sequence;
using ::hven::utils::parallel_task;
using ::hven::utils::set_num_threads;
using ::hven::utils::task;
using ::hven::utils::thread_pool;
using ::hven::utils::ThreadPool;
using ::hven::utils::ThreadPoolTestAccess;
using ::hven::utils::use_thread_pool;

} // namespace tycho::utils
