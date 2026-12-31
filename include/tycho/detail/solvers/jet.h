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
//   - Namespace renamed: asset -> tycho::solvers
//   - The Accelerate single-thread pin is written out in this header
// =============================================================================

#pragma once

#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <fmt/color.h>
#include <fmt/core.h>
#include <fmt/format.h>

#include <hven/core/solver_status.h>

#include "tycho/detail/hven_namespaces.h"
#include "tycho/detail/utils/thread_pool.h"
#include "tycho/detail/utils/timer.h"
#ifdef USE_ACCELERATE_SPARSE
#include <Accelerate/Accelerate.h>
#include <cstdlib>
#else
#include "mkl_service.h"
#endif

namespace tycho::solvers {

namespace jet_detail {

template <class T, class GenFunc, class Args> struct JetInvoker {
    static std::shared_ptr<T> invoke(const GenFunc &gf, const Args &args) { return gf(args); }
};

#ifndef USE_ACCELERATE_SPARSE
/// Pins MKL to 1 thread on the current thread for the guard's lifetime and
/// restores the previous thread-local setting on destruction (0 = revert to
/// the process-global value). The thread-local value overrides
/// mkl_set_num_threads(); leaving it set after a Jet job that ran on the
/// caller (pool-disabled fallback) would silently single-thread every
/// subsequent Pardiso factorization on that thread.
struct MklLocalPinGuard {
    MklLocalPinGuard() : prev_(mkl_set_num_threads_local(1)) {}
    ~MklLocalPinGuard() { mkl_set_num_threads_local(prev_); }
    MklLocalPinGuard(const MklLocalPinGuard &) = delete;
    MklLocalPinGuard &operator=(const MklLocalPinGuard &) = delete;

  private:
    int prev_;
};
#else
/// Puts Accelerate's BLAS into single-threaded mode: per calling thread on
/// macOS 15 and later, otherwise through VECLIB_MAXIMUM_THREADS, which only
/// takes effect before the first BLAS call.
inline void pin_accelerate_single_threaded() {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    // BLASSetThreading is weak-linked, so the runtime check is what guards a
    // binary with an older deployment target.
    if (__builtin_available(macOS 15.0, *)) {
        BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
        return;
    }
#endif
    setenv("VECLIB_MAXIMUM_THREADS", "1", 1);
}
#endif
} // namespace jet_detail

struct Jet {

    static void print_beginning() {
        constexpr const char *jestr = "          __  ______  ______\n"
                                      "         / / / ____/ /_  __/\n"
                                      "    __  / / / __/     / /   \n"
                                      "   / /_/ / / /___    / /    \n"
                                      "   \\____/ /_____/   /_/     \n\n";

        fmt::print(fmt::fg(fmt::color::white), "{0:=^{1}}\n", "", 79);
        fmt::print(fmt::fg(fmt::color::crimson), jestr);
        fmt::print(fmt::fg(fmt::color::dim_gray), "Beginning");
        fmt::print(": ");
        fmt::print(fmt::fg(fmt::color::royal_blue), "Jet");
        fmt::print("\n");
    }

    static void print_progress(int i, double tsec, int NumJobs, int NumConv, int NumAcc,
                               int NumNoConv, int NumDiv) {
        double prog = 100 * double(i + 1) / double(NumJobs);
        int len = 76 * double(i + 1) / double(NumJobs);
        int wspace = 76 - len;
        double remtime = (tsec / double(i + 1)) * (NumJobs - i - 1);
        auto cyan = fmt::fg(fmt::color::cyan);
        auto green = fmt::fg(fmt::color::green);

        auto sminhrs = [cyan](double ts) {
            if (ts < 60.0) {
                fmt::print(cyan, "{0:>10.2f} s     \n", ts);
            } else if (ts < 3600.0) {
                fmt::print(cyan, "{0:>10.2f} min     \n", ts / 60.0);
            } else {
                fmt::print(cyan, "{0:>10.2f} hr     \n", ts / 3600.0);
            }
        };

        fmt::print("\n");

        fmt::print(" Remaining Time : ");
        sminhrs(remtime);
        fmt::print(" Elapsed Time   : ");
        sminhrs(tsec);
        fmt::print(" Progress       : ");
        fmt::print(cyan, "{0:>10.2f} %  \n", prog);
        fmt::print(" [");
        fmt::print(green, "{0:#^{1}}{0:.^{2}}", "", len, wspace);
        fmt::print("]");
        fmt::print("\n\n");
        fmt::print("  Completed        : ");
        fmt::print(cyan, "{0:>10}/{1:<10}   \n", (i + 1), NumJobs);

        fmt::print("    Optimal        : ");
        fmt::print(cyan, "{0:>10}/{1:<10}   \n", NumConv, NumJobs);
        fmt::print("    Acceptable     : ");
        fmt::print(cyan, "{0:>10}/{1:<10}   \n", NumAcc, NumJobs);
        fmt::print("    Not Converged  : ");
        fmt::print(cyan, "{0:>10}/{1:<10}   \n", NumNoConv, NumJobs);
        fmt::print("    Diverged       : ");
        fmt::print(cyan, "{0:>10}/{1:<10}   \n", NumDiv, NumJobs);

        if (i < (NumJobs - 1))
            fmt::print("\033[11F");
        else
            fmt::print("\n");
    };

    static void print_finished() {

        fmt::print(fmt::fg(fmt::color::dim_gray), "Finished ");
        fmt::print(": ");
        fmt::print(fmt::fg(fmt::color::royal_blue), "Jet");
        fmt::print("\n");
        fmt::print(fmt::fg(fmt::color::white), "{0:=^{1}}\n", "", 79);
    }

    /// @brief Runs genfuncs[genfidxes[i]](args[i]) for every i -- on the
    /// shared thread pool when enabled, sequentially otherwise -- collecting
    /// each job's hven::SolveStatus and printing progress when verbose.
    ///
    /// A nested call, made from a pool worker (from a generator function, for
    /// example), runs its jobs inline on that worker, in order: a worker that
    /// waits on queued work can block the only thread able to run it. Such a
    /// call prints no banner or progress whatever @p verbose says, since cursor
    /// movement from several workers would corrupt the outer call's display.
    /// Jobs run inline, here or because the pool is disabled, stop at the first
    /// one that throws; on the pool every job runs and the first failure in job
    /// order is rethrown.
    ///
    /// @throws std::invalid_argument if @p genfidxes does not have one entry
    /// per job, if a generator function is null, or if it returns a null
    /// problem (including a null entry in a problem list); the message names
    /// the job index.
    ///
    /// Each job runs with its thread's BLAS pinned to single-threaded mode
    /// (scope-guarded under MKL; set-and-leak under Accelerate, which the
    /// solver heals by re-applying its threading at every solve entry -- see
    /// the per-thread note inside).
    template <class T, class Args1, class Args2>
    static std::vector<std::shared_ptr<T>>
    map(const std::vector<std::function<std::shared_ptr<T>(Args1)>> &genfuncs,
        const std::vector<Args2> &args, const Eigen::VectorXi &genfidxes, bool verbose) {

        if (genfidxes.size() != static_cast<Eigen::Index>(args.size())) {
            throw std::invalid_argument(
                fmt::format("Jet.map: genfidxes has {} entries but there are {} jobs",
                            genfidxes.size(), args.size()));
        }

#ifdef USE_ACCELERATE_SPARSE
        jet_detail::pin_accelerate_single_threaded();
#endif

        int NumJobs = args.size();
        int NumConv = 0;
        int NumAcc = 0;
        int NumNoConv = 0;
        int NumDiv = 0;

        const bool on_pool_worker = tycho::utils::is_pool_worker();
        verbose = verbose && !on_pool_worker;

        std::vector<std::shared_ptr<T>> optprobs(NumJobs);
        tycho::utils::Timer t;

        auto Job = [&](int i) {
#ifdef USE_ACCELERATE_SPARSE
            // Per-thread single-threaded mode (BLASSetThreading is
            // thread-local on macOS 15+; env-var fallback on older systems
            // is inert after the first BLAS call). Like the MKL pin, this
            // would leak into reused solves on this thread — the solver
            // applies its own thread setting at every solve to heal any
            // leftover pin.
            jet_detail::pin_accelerate_single_threaded();
#else
            jet_detail::MklLocalPinGuard mkl_pin;
#endif

            int gfidx = genfidxes[i];
            if (gfidx < 0 || gfidx >= static_cast<int>(genfuncs.size()) || !genfuncs[gfidx]) {
                throw std::invalid_argument(fmt::format(
                    "Jet.map: the generator function for job {} is missing or null", i));
            }
            optprobs[i] =
                jet_detail::JetInvoker<T, std::decay_t<decltype(genfuncs[gfidx])>, Args2>::invoke(
                    genfuncs[gfidx], args[i]);
            if (!optprobs[i]) {
                throw std::invalid_argument(fmt::format(
                    "Jet.map: the generator returned no problem for job {} (did the function "
                    "forget to return it?), or the problem list contains an empty entry",
                    i));
            }

            return optprobs[i]->jet_run();
        };

        if (verbose)
            print_beginning();
        t.start();

        auto track = [&](hven::SolveStatus status, int i) {
            if (!verbose)
                return;
            switch (status) {
            case hven::SolveStatus::kOptimal:
                NumConv++;
                break;
            case hven::SolveStatus::kAcceptable:
                NumAcc++;
                break;
            case hven::SolveStatus::kIterationLimit:
                NumNoConv++;
                break;
            case hven::SolveStatus::kInfeasible:
                NumNoConv++;
                break;
            case hven::SolveStatus::kStalled:
                NumNoConv++;
                break;
            case hven::SolveStatus::kDiverging:
                NumDiv++;
                break;
            case hven::SolveStatus::kNumericalError:
                NumDiv++;
                break;
            case hven::SolveStatus::kInterrupted:
                NumNoConv++;
                break;
            case hven::SolveStatus::kWorkLimit:
                NumNoConv++;
                break;
            case hven::SolveStatus::kTimeLimit:
                NumNoConv++;
                break;
            }
            double tsec = double(t.count<std::chrono::microseconds>()) / 1000000.0;
            print_progress(i, tsec, NumJobs, NumConv, NumAcc, NumNoConv, NumDiv);
        };

        if (tycho::utils::use_thread_pool() && !on_pool_worker) {
            std::vector<std::future<hven::SolveStatus>> results;
            results.reserve(NumJobs);
            try {
                for (int i = 0; i < NumJobs; i++)
                    results.push_back(
                        tycho::utils::thread_pool().submit_task([&Job, i] { return Job(i); }));
            } catch (...) {
                // The submitted jobs hold references to locals, so they must
                // finish before those go out of scope.
                for (auto &result : results)
                    result.wait();
                throw;
            }
            // track() mutates local counters — must be called sequentially.
            // If .get() throws, drain remaining futures before rethrowing to
            // prevent use-after-free of stack-captured references (&Job, etc.).
            std::exception_ptr ex;
            for (int i = 0; i < NumJobs; i++) {
                try {
                    track(results[i].get(), i);
                } catch (...) {
                    if (!ex)
                        ex = std::current_exception();
                    int suppressed = 0;
                    for (int j = i + 1; j < NumJobs; j++) {
                        try {
                            results[j].get();
                        } catch (const std::exception &e) {
                            if (suppressed == 0)
                                fmt::print(stderr,
                                           "[tycho] Jet::map: additional job also failed: {}\n",
                                           e.what());
                            ++suppressed;
                        } catch (...) {
                            ++suppressed;
                        }
                    }
                    if (suppressed > 1)
                        fmt::print(stderr,
                                   "[tycho] Jet::map: {} additional exceptions suppressed\n",
                                   suppressed - 1);
                    break;
                }
            }
            if (ex)
                std::rethrow_exception(ex);
        } else {
            for (int i = 0; i < NumJobs; i++)
                track(Job(i), i);
        }
        if (verbose)
            print_finished();
        return optprobs;
    }

    /// @brief Single-generator overload: applies @p genfunc to every element
    /// of @p args.
    /// @throws std::invalid_argument if @p genfunc is null or returns a null
    /// problem; the message names the job index.
    template <class T, class Args1, class Args2>
    static std::vector<std::shared_ptr<T>> map(std::function<std::shared_ptr<T>(Args1)> genfunc,
                                               const std::vector<Args2> &args, bool verbose) {

        std::vector<std::function<std::shared_ptr<T>(Args1)>> genfuncs;
        genfuncs.push_back(genfunc);
        Eigen::VectorXi genfidxes(args.size());

        genfidxes.setConstant(0);

        return Jet::map(genfuncs, args, genfidxes, verbose);
    }

    /// @brief Identity-generator overload: runs the already-constructed
    /// problems' jet_run() in parallel.
    /// @throws std::invalid_argument if @p optprobs contains a null entry;
    /// the message names the job index.
    template <class T>
    static std::vector<std::shared_ptr<T>> map(const std::vector<std::shared_ptr<T>> &optprobs,
                                               bool verbose) {

        std::function<std::shared_ptr<T>(std::shared_ptr<T>)> genfunc =
            [](std::shared_ptr<T> optprob) { return optprob; };

        return Jet::map(genfunc, optprobs, verbose);
    }
};

} // namespace tycho::solvers
