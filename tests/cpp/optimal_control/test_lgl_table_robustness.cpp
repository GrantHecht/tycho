///////////////////////////////////////////////////////////////////////////////
// LGLInterpTable robustness tests (OC review §3.2)
//
// Pre-fix, LGLInterpTable's loaders printed a diagnostic to stdout and called
// exit(1) on malformed input instead of throwing (T6 rule violation);
// load_even_data() never validated monotonic/duplicate times at all;
// num_states_-1 not evenly divisible by block_size_-1 silently truncated
// num_blocks_, dropping trailing nodes; several loaders/ctors indexed
// xtudat[0] without checking for an empty vector; error_integral() read
// ts[1] and called ode_.compute() without guarding num_samps < 2 or
// has_ode_ == false; and the periodic time-wrap used int(frac) truncation.
// last_block_accessed_ (a search-hint cache written by the const find_block())
// was a plain `mutable int`, racy under concurrent const interpolation calls.
//
// This file exercises each rejection/guard path plus copy semantics for the
// new atomic search-hint member and a concurrent-interpolation sanity check.
///////////////////////////////////////////////////////////////////////////////

#include "oc_test_utils.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace tycho;
using namespace TychoTest;

///////////////////////////////////////////////////////////////////////////////
// Step 1 (brief-mandated): load_even_data() rejection paths.
///////////////////////////////////////////////////////////////////////////////

TEST(LGLTableRobustness, DimMismatchThrowsNotExits) {
    EXPECT_THROW(load_even_wrong_dim(), std::invalid_argument);
}

TEST(LGLTableRobustness, DuplicateTimesRejected) {
    EXPECT_THROW(load_even_duplicate_times(), std::invalid_argument);
}

TEST(LGLTableRobustness, MisSizedBlocksRejected) {
    EXPECT_THROW(load_even_missized_blocks(), std::invalid_argument);
}

TEST(LGLTableRobustness, EmptyInputRejected) {
    EXPECT_THROW(load_even_empty(), std::invalid_argument);
}

/// Sanity: well-formed input must NOT throw (guards above aren't over-eager).
TEST(LGLTableRobustness, ValidInputNoThrow) {
    LGLInterpTable tab(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL5);
    std::vector<Eigen::VectorXd> xtudat;
    constexpr int num_nodes = 7; // num_states_-1 == 6, divisible by block_size_-1 == 2
    for (int i = 0; i < num_nodes; ++i) {
        double t = static_cast<double>(i) / (num_nodes - 1);
        Eigen::VectorXd node(2);
        node << std::sin(t), t;
        xtudat.push_back(node);
    }
    EXPECT_NO_THROW(tab.load_even_data(xtudat));
    EXPECT_EQ(tab.num_states_, num_nodes);
    EXPECT_EQ(tab.num_blocks_, 3);
}

///////////////////////////////////////////////////////////////////////////////
// Coverage for the other two exit(1) -> throw sites (load_even_data2,
// load_uneven_data) and the empty-input guards added alongside them.
///////////////////////////////////////////////////////////////////////////////

TEST(LGLTableRobustness, LoadEvenData2WrongDimThrows) {
    LGLInterpTable tab(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL3);
    std::vector<Eigen::VectorXd> xtudat, xdotdat;
    for (int i = 0; i < 3; ++i) {
        Eigen::VectorXd node(1); // wrong: expects xtu_vars_ == 2
        node << double(i);
        xtudat.push_back(node);
        Eigen::VectorXd d(1);
        d << 0.0;
        xdotdat.push_back(d);
    }
    EXPECT_THROW(tab.load_even_data2(xtudat, xdotdat), std::invalid_argument);
}

TEST(LGLTableRobustness, LoadEvenData2EmptyThrows) {
    LGLInterpTable tab(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL3);
    std::vector<Eigen::VectorXd> xtudat, xdotdat;
    EXPECT_THROW(tab.load_even_data2(xtudat, xdotdat), std::invalid_argument);
}

TEST(LGLTableRobustness, LoadUnevenDataWrongDimThrows) {
    LGLInterpTable tab(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL5);
    std::vector<Eigen::VectorXd> xtudat;
    for (int i = 0; i < 5; ++i) {
        Eigen::VectorXd node(1); // wrong: expects xtu_vars_ == 2
        node << double(i);
        xtudat.push_back(node);
    }
    EXPECT_THROW(tab.load_uneven_data(4, xtudat), std::invalid_argument);
}

TEST(LGLTableRobustness, LoadUnevenDataEmptyThrows) {
    LGLInterpTable tab(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL3);
    std::vector<Eigen::VectorXd> xtudat;
    EXPECT_THROW(tab.load_uneven_data(4, xtudat), std::invalid_argument);
}

/// The dimension-inferring constructor (LGLInterpTable(xtudat)) indexes
/// xtudat[0] directly, before any loader runs -- must guard separately.
TEST(LGLTableRobustness, InferringCtorEmptyThrows) {
    std::vector<Eigen::VectorXd> xtudat;
    EXPECT_THROW(LGLInterpTable{xtudat}, std::invalid_argument);
}

///////////////////////////////////////////////////////////////////////////////
// error_integral() guards: has_ode_ and num_samps < 2 (reads ts[1] unguarded
// pre-fix).
///////////////////////////////////////////////////////////////////////////////

TEST(LGLTableRobustness, ErrorIntegralNoOdeThrows) {
    constexpr int num_nodes = 7;
    std::vector<Eigen::VectorXd> xtudat;
    xtudat.reserve(num_nodes);
    for (int i = 0; i < num_nodes; ++i) {
        double t = static_cast<double>(i) / (num_nodes - 1);
        Eigen::VectorXd node(2);
        node << std::sin(t), t;
        xtudat.push_back(node);
    }
    // This ctor never sets has_ode_ -- derivatives come from finite differences.
    LGLInterpTable tab(/*xv=*/1, xtudat, /*dnum=*/num_nodes - 1);
    ASSERT_FALSE(tab.has_ode_);
    EXPECT_THROW(tab.error_integral(5), std::invalid_argument);
}

TEST(LGLTableRobustness, ErrorIntegralTooFewSamplesThrows) {
    auto phase = make_linear_phase();
    LGLInterpTable tab = phase->return_traj_table();
    ASSERT_TRUE(tab.has_ode_);
    EXPECT_THROW(tab.error_integral(0), std::invalid_argument);
    EXPECT_THROW(tab.error_integral(1), std::invalid_argument);
}

TEST(LGLTableRobustness, ErrorIntegralValidInputNoThrow) {
    auto phase = make_linear_phase();
    LGLInterpTable tab = phase->return_traj_table();
    EXPECT_NO_THROW(tab.error_integral(5));
}

///////////////////////////////////////////////////////////////////////////////
// num_states_-1 divisibility guard on the exact-data loaders (brought up to
// the same standard as load_even_data).
///////////////////////////////////////////////////////////////////////////////

TEST(LGLTableRobustness, LoadExactDataMisSizedBlocksRejected) {
    LGLInterpTable tab(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL5);
    std::vector<Eigen::VectorXd> xtudat, xdotdat;
    constexpr int num_nodes = 4; // num_states_-1 == 3, not divisible by block_size_-1 == 2
    for (int i = 0; i < num_nodes; ++i) {
        Eigen::VectorXd node(2);
        node << std::sin(double(i)), double(i);
        xtudat.push_back(node);
        Eigen::VectorXd d(1);
        d << std::cos(double(i));
        xdotdat.push_back(d);
    }
    EXPECT_THROW(tab.load_exact_data(xtudat, xdotdat), std::invalid_argument);
    EXPECT_EQ(tab.num_states_, 0);
    EXPECT_EQ(tab.num_blocks_, 0);
    EXPECT_THROW((void)tab.interpolate(0.5), std::invalid_argument);
}

///////////////////////////////////////////////////////////////////////////////
// last_block_accessed_ atomic search hint: copy semantics + concurrent use.
///////////////////////////////////////////////////////////////////////////////

/// Copy ctor/assignment must compile despite the atomic member and must reset
/// the hint to 0 in the copy while preserving the table's logical data (and
/// therefore identical interpolated values).
TEST(LGLTableRobustness, CopyPreservesDataAndResetsHint) {
    auto tab = make_exact_lgl_table(TranscriptionModes::LGL3);
    // Prime the hint away from 0 via a normal const interpolation call: with 7
    // uniformly-spaced nodes (block_size_ == 2, num_blocks_ == 6) over t in
    // [0, 1], t == 0.9 falls in the last block (index 5), moving the hint off 0.
    tab->interpolate(0.9);
    EXPECT_GT(tab->last_block_accessed_.load(), 0);

    LGLInterpTable copy_ctor_tab(*tab);
    EXPECT_EQ(copy_ctor_tab.last_block_accessed_.load(), 0);
    EXPECT_EQ(copy_ctor_tab.num_states_, tab->num_states_);
    EXPECT_EQ(copy_ctor_tab.x_vars_, tab->x_vars_);

    LGLInterpTable copy_assign_tab;
    copy_assign_tab = *tab;
    EXPECT_EQ(copy_assign_tab.last_block_accessed_.load(), 0);
    EXPECT_EQ(copy_assign_tab.num_states_, tab->num_states_);

    Eigen::VectorXd orig_val = tab->interpolate(0.5);
    Eigen::VectorXd ctor_val = copy_ctor_tab.interpolate(0.5);
    Eigen::VectorXd assign_val = copy_assign_tab.interpolate(0.5);
    EXPECT_NEAR((orig_val - ctor_val).norm(), 0.0, 1e-12);
    EXPECT_NEAR((orig_val - assign_val).norm(), 0.0, 1e-12);
}

/// Copying an ODE-less table (has_ode_ == false, e.g. the FD-derivative
/// constructors / load_exact_data helper path) must work: GenericFunction's
/// copy constructor throws "Attempting to copy null function" on an empty
/// source, so the table's copy ctor gates the ode_ copy on has_ode_.
/// (Pre-existing landmine: the old implicit copy ctor had identical throwing
/// semantics; nothing in production ever copied an ODE-less table.)
TEST(LGLTableRobustness, CopyOdeLessTableWorks) {
    auto tab = make_exact_lgl_table(TranscriptionModes::LGL3);
    ASSERT_FALSE(tab->has_ode_);
    EXPECT_NO_THROW({
        LGLInterpTable c(*tab);
        EXPECT_FALSE(c.has_ode_);
    });
    EXPECT_NO_THROW({
        LGLInterpTable a;
        a = *tab;
        EXPECT_FALSE(a.has_ode_);
    });
}

/// Copying an ODE-bearing table must share the ODE through both copy paths.
TEST(LGLTableRobustness, CopyOdeBearingTablePreservesOde) {
    auto phase = make_linear_phase();
    LGLInterpTable tab = phase->return_traj_table(); // itself a copy-with-ODE
    ASSERT_TRUE(tab.has_ode_);

    LGLInterpTable c(tab);
    EXPECT_TRUE(c.has_ode_);
    EXPECT_NO_THROW(c.error_integral(5)); // uses ode_.compute()

    LGLInterpTable a;
    a = tab;
    EXPECT_TRUE(a.has_ode_);
    EXPECT_NO_THROW(a.error_integral(5));
}

/// Concurrent const interpolate() calls (each internally calling find_block(),
/// which reads/writes last_block_accessed_) must not crash or corrupt results
/// -- the search-hint is only ever a perf hint, so any interleaving of the
/// relaxed load/store must still resolve to the correct containing block.
TEST(LGLTableRobustness, ConcurrentInterpolateNoCrash) {
    // load_exact_data() leaves even_data_ == false, so find_block() takes the
    // last_block_accessed_ search-hint path (the arithmetic even_data_ path
    // never touches the hint).
    auto tab = make_exact_lgl_table(TranscriptionModes::LGL5);
    ASSERT_FALSE(tab->even_data_);

    constexpr int kThreads = 8;
    constexpr int kQueriesPerThread = 2000;
    std::vector<std::thread> threads;
    std::atomic<bool> all_ok{true};

    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            std::mt19937 rng(1000u + static_cast<unsigned>(t));
            std::uniform_real_distribution<double> dist(tab->t0_, tab->tf_);
            for (int i = 0; i < kQueriesPerThread; ++i) {
                double tq = dist(rng);
                Eigen::VectorXd fx = tab->interpolate(tq);
                if (fx.size() != tab->xtu_vars_ || !fx.allFinite()) {
                    all_ok.store(false, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto &th : threads) {
        th.join();
    }
    EXPECT_TRUE(all_ok.load());
}

///////////////////////////////////////////////////////////////////////////////
// Periodic time-wrap sanity (int(frac) -> std::floor(frac)).
///////////////////////////////////////////////////////////////////////////////

/// A periodic, evenly-spaced table must map query times several periods in
/// the future or past back onto the same in-range value.
TEST(LGLTableRobustness, PeriodicWrapMultiPeriodSanity) {
    LGLInterpTable tab(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL3);
    constexpr int num_nodes = 9;
    std::vector<Eigen::VectorXd> xtudat;
    for (int i = 0; i < num_nodes; ++i) {
        double t = static_cast<double>(i) / (num_nodes - 1);
        Eigen::VectorXd node(2);
        node << std::sin(2.0 * std::numbers::pi * t), t;
        xtudat.push_back(node);
    }
    tab.load_even_data(xtudat);
    tab.make_periodic();
    ASSERT_TRUE(tab.periodic_);
    ASSERT_TRUE(tab.even_data_);

    double period = tab.total_t_;
    double query = tab.t0_ + 0.3 * period;
    Eigen::VectorXd baseline = tab.interpolate(query);
    Eigen::VectorXd future = tab.interpolate(query + 5.0 * period);
    Eigen::VectorXd past = tab.interpolate(query - 5.0 * period);

    EXPECT_NEAR((baseline.head(1) - future.head(1)).norm(), 0.0, 1e-8);
    EXPECT_NEAR((baseline.head(1) - past.head(1)).norm(), 0.0, 1e-8);
}

TEST(LGLTableRobustness, EmptyTablePublicEntriesThrow) {
    LGLInterpTable tab(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL3);
    const std::string expected = "LGLInterpTable: table is empty; load trajectory data first.";
    auto expect_empty = [&](auto &&fn) {
        try {
            fn();
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument &e) {
            EXPECT_EQ(std::string(e.what()), expected);
        }
    };

    expect_empty([&] { (void)tab.interpolate(0.5); });
    expect_empty([&] { (void)tab.interpolate_deriv(0.5); });
    expect_empty([&] { tab.make_periodic(); });
    expect_empty([&] { (void)tab.new_error_integral(); });
    Eigen::VectorXd tsnd;
    Eigen::MatrixXd mesh_errors;
    Eigen::MatrixXd mesh_dist;
    expect_empty([&] { tab.deboor_mesh_error(tsnd, mesh_errors, mesh_dist); });
    expect_empty([&] { (void)tab.error_integral(5); });
    expect_empty([&] { (void)tab.interp_range(4, 0.0, 1.0); });
    expect_empty([&] { (void)tab.interp_whole_range(4); });
    expect_empty([&] { (void)tab.nd_equidist(2, 0.0, 1.0); });
    Eigen::VectorXd dbs(2);
    dbs << 0.0, 1.0;
    Eigen::VectorXi dpb(1);
    dpb << 2;
    expect_empty([&] { (void)tab.nd_distribute(dbs, dpb); });
}

TEST(LGLTableRobustness, EmptyTableInterpFunctionThrowsOnEvaluation) {
    auto tab = std::make_shared<LGLInterpTable>(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL3);
    Eigen::VectorXi vars(1);
    vars << 0;
    InterpFunction<-1> fn(tab, vars);
    InterpFunction<1> fn1(tab);
    Eigen::VectorXd x(1);
    x << 0.5;
    Eigen::VectorXd fx(1);
    EXPECT_THROW(fn.compute(x, fx), std::invalid_argument);
    EXPECT_THROW(fn1.compute(x, fx), std::invalid_argument);
}

TEST(LGLTableRobustness, InterpFunctionMadeBeforeTableLoadWorks) {
    auto tab = std::make_shared<LGLInterpTable>(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL3);
    Eigen::VectorXi vars(1);
    vars << 0;
    InterpFunction<-1> fn(tab, vars);
    InterpFunction<1> fn1(tab);

    std::vector<Eigen::VectorXd> xtudat;
    constexpr int num_nodes = 9;
    for (int i = 0; i < num_nodes; ++i) {
        double t = static_cast<double>(i) / (num_nodes - 1);
        Eigen::VectorXd node(2);
        node << std::sin(t), t;
        xtudat.push_back(node);
    }
    tab->load_even_data(xtudat);

    Eigen::VectorXd x(1);
    x << 0.33;
    Eigen::VectorXd fx(1);
    fx.setZero();
    fn.compute(x, fx);
    const Eigen::VectorXd expected = tab->interpolate(0.33);
    EXPECT_NEAR(fx[0], expected[0], 1e-12);
    EXPECT_NEAR(fx[0], std::sin(0.33), 1e-2);

    Eigen::VectorXd fx1(1);
    fx1.setZero();
    fn1.compute(x, fx1);
    EXPECT_NEAR(fx1[0], expected[0], 1e-12);
}

TEST(LGLTableRobustness, LoadersShortRowNamesRowAndLengths) {
    LGLInterpTable tab(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL3);
    Eigen::VectorXd n0(2), n1(1), n2(2);
    n0 << 0.0, 0.0;
    n1 << 0.5;
    n2 << 1.0, 1.0;
    std::vector<Eigen::VectorXd> xtudat{n0, n1, n2};

    auto expect_short_traj = [&](auto &&fn) {
        try {
            fn();
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument &e) {
            const std::string msg = e.what();
            EXPECT_NE(msg.find("row 1"), std::string::npos) << msg;
            EXPECT_NE(msg.find("length 1"), std::string::npos) << msg;
            EXPECT_NE(msg.find("expected 2"), std::string::npos) << msg;
        }
    };

    expect_short_traj([&] { tab.load_even_data(xtudat); });
    expect_short_traj([&] { tab.load_uneven_data(4, xtudat); });
    expect_short_traj([&] { tab.load_regular_data(4, xtudat); });
    expect_short_traj([&] { tab.load_exact_data(xtudat); });
    expect_short_traj([&] {
        LGLInterpTable bad(xtudat);
        (void)bad;
    });

    std::vector<Eigen::VectorXd> good_nodes;
    for (int i = 0; i < 3; ++i) {
        Eigen::VectorXd node(2);
        node << 0.0, double(i);
        good_nodes.push_back(node);
    }
    std::vector<Eigen::VectorXd> derivatives;
    derivatives.push_back(Eigen::VectorXd::Zero(1));
    derivatives.push_back(Eigen::VectorXd::Zero(0));
    derivatives.push_back(Eigen::VectorXd::Zero(1));

    auto expect_short_deriv = [&](auto &&fn) {
        try {
            fn();
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument &e) {
            const std::string msg = e.what();
            EXPECT_NE(msg.find("row 1"), std::string::npos) << msg;
            EXPECT_NE(msg.find("length 0"), std::string::npos) << msg;
            EXPECT_NE(msg.find("expected 1"), std::string::npos) << msg;
        }
    };

    expect_short_deriv([&] { tab.load_even_data2(good_nodes, derivatives); });
    expect_short_deriv([&] { tab.load_exact_data(good_nodes, derivatives); });
}

TEST(LGLTableRobustness, FailedDerivativeLoadLeavesFreshTableEmpty) {
    LGLInterpTable tab(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL3);
    std::vector<Eigen::VectorXd> xtudat;
    for (int i = 0; i < 2; ++i) {
        Eigen::VectorXd node(2);
        node << double(i), double(i);
        xtudat.push_back(node);
    }
    EXPECT_THROW(tab.load_even_data(xtudat), std::invalid_argument);
    EXPECT_EQ(tab.num_states_, 0);
    EXPECT_EQ(tab.num_blocks_, 0);
    EXPECT_THROW((void)tab.interpolate(0.5), std::invalid_argument);
}

TEST(LGLTableRobustness, FailedDerivativeLoadInvalidatesOldData) {
    LGLInterpTable tab(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL3);
    std::vector<Eigen::VectorXd> good;
    for (int i = 0; i < 5; ++i) {
        double t = double(i) / 4.0;
        Eigen::VectorXd node(2);
        node << std::sin(t), t;
        good.push_back(node);
    }
    ASSERT_NO_THROW(tab.load_even_data(good));

    std::vector<Eigen::VectorXd> too_few;
    for (int i = 0; i < 2; ++i) {
        Eigen::VectorXd node(2);
        node << double(i), double(i);
        too_few.push_back(node);
    }
    EXPECT_THROW(tab.load_even_data(too_few), std::invalid_argument);
    EXPECT_EQ(tab.num_states_, 0);
    EXPECT_EQ(tab.num_blocks_, 0);
    EXPECT_THROW((void)tab.interpolate(0.5), std::invalid_argument);
}

TEST(LGLTableRobustness, RefusedLoadPreservesOldData) {
    LGLInterpTable tab(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL3);
    std::vector<Eigen::VectorXd> good;
    for (int i = 0; i < 5; ++i) {
        double t = double(i) / 4.0;
        Eigen::VectorXd node(2);
        node << std::sin(t), t;
        good.push_back(node);
    }
    ASSERT_NO_THROW(tab.load_even_data(good));
    const Eigen::VectorXd before = tab.interpolate(0.5);

    Eigen::VectorXd n0(2), n1(1), n2(2);
    n0 << 0.0, 0.0;
    n1 << 0.5;
    n2 << 1.0, 1.0;
    std::vector<Eigen::VectorXd> short_row{n0, n1, n2};
    EXPECT_THROW(tab.load_even_data(short_row), std::invalid_argument);
    const Eigen::VectorXd after = tab.interpolate(0.5);
    EXPECT_NEAR((after - before).norm(), 0.0, 1e-12);
    EXPECT_EQ(tab.num_states_, 5);
}

///////////////////////////////////////////////////////////////////////////////
// Loads that fail after the old data is gone, and arguments refused before that.
///////////////////////////////////////////////////////////////////////////////

namespace {

// The finite-difference derivatives may call compute_impl with an array as the scalar.
bool table_load_time_above(double t, double limit) { return t > limit; }
template <int W> bool table_load_time_above(const Eigen::Array<double, W, 1> &t, double limit) {
    return (t > limit).any();
}

constexpr double kTableLoadTimeLimit = 2.0;

/// dx/dt = cos(t) with input [x, t]; throws for times above kTableLoadTimeLimit.
struct TimeLimitedTableOde
    : tycho::vf::VectorFunction<TimeLimitedTableOde, 2, 1, tycho::vf::DenseDerivativeMode::FDiffFwd,
                                tycho::vf::DenseDerivativeMode::FDiffFwd> {
    using Base = tycho::vf::VectorFunction<TimeLimitedTableOde, 2, 1,
                                           tycho::vf::DenseDerivativeMode::FDiffFwd,
                                           tycho::vf::DenseDerivativeMode::FDiffFwd>;
    VF_TYPE_ALIASES(Base)

    template <class InType, class OutType>
    inline void compute_impl(CVecRef<InType> x, CVecRef<OutType> fx_) const {
        using std::cos;
        VecRef<OutType> fx = fx_.const_cast_derived();
        if (table_load_time_above(x[1], kTableLoadTimeLimit)) {
            throw std::runtime_error("time outside the range of the ODE");
        }
        fx[0] = cos(x[1]);
    }
};

/// dx/dt = u with input [x, t, u]; throws when x > 1 and u > 0.5.
struct StateLimitedTableOde : tycho::vf::VectorFunction<StateLimitedTableOde, 3, 1,
                                                        tycho::vf::DenseDerivativeMode::FDiffFwd,
                                                        tycho::vf::DenseDerivativeMode::FDiffFwd> {
    using Base = tycho::vf::VectorFunction<StateLimitedTableOde, 3, 1,
                                           tycho::vf::DenseDerivativeMode::FDiffFwd,
                                           tycho::vf::DenseDerivativeMode::FDiffFwd>;
    VF_TYPE_ALIASES(Base)

    template <class InType, class OutType>
    inline void compute_impl(CVecRef<InType> x, CVecRef<OutType> fx_) const {
        VecRef<OutType> fx = fx_.const_cast_derived();
        if (x[0] > 1.0 && x[2] > 0.5) {
            throw std::runtime_error("state outside the range of the ODE");
        }
        fx[0] = x[2];
    }
};

/// Nodes [sin(t), t] at evenly spaced times.
std::vector<Eigen::VectorXd> table_load_sine_nodes(int num_nodes, double t0, double tf) {
    std::vector<Eigen::VectorXd> nodes;
    for (int i = 0; i < num_nodes; ++i) {
        const double t = t0 + (tf - t0) * double(i) / double(std::max(1, num_nodes - 1));
        Eigen::VectorXd node(2);
        node << std::sin(t), t;
        nodes.push_back(node);
    }
    return nodes;
}

/// Derivatives [cos(t)] of the nodes of table_load_sine_nodes().
std::vector<Eigen::VectorXd> table_load_sine_derivs(const std::vector<Eigen::VectorXd> &nodes) {
    std::vector<Eigen::VectorXd> derivs;
    for (const auto &node : nodes) {
        derivs.push_back(Eigen::VectorXd::Constant(1, std::cos(node[1])));
    }
    return derivs;
}

LGLInterpTable make_time_limited_table(TranscriptionModes mode) {
    return LGLInterpTable(GenericFunction<-1, -1>(TimeLimitedTableOde()), /*xv=*/1, /*uv=*/0, mode);
}

struct NamedTableLoader {
    std::string name;
    std::function<void(LGLInterpTable &, const std::vector<Eigen::VectorXd> &)> load;
};

/// The loaders that evaluate the ODE.
std::vector<NamedTableLoader> ode_table_loaders() {
    using Nodes = std::vector<Eigen::VectorXd>;
    return {
        {"load_even_data", [](LGLInterpTable &t, const Nodes &x) { t.load_even_data(x); }},
        {"load_uneven_data", [](LGLInterpTable &t, const Nodes &x) { t.load_uneven_data(4, x); }},
        {"load_regular_data", [](LGLInterpTable &t, const Nodes &x) { t.load_regular_data(4, x); }},
        {"load_exact_data", [](LGLInterpTable &t, const Nodes &x) { t.load_exact_data(x); }},
    };
}

/// All loaders.
std::vector<NamedTableLoader> all_table_loaders() {
    using Nodes = std::vector<Eigen::VectorXd>;
    auto loaders = ode_table_loaders();
    loaders.push_back({"load_even_data2", [](LGLInterpTable &t, const Nodes &x) {
                           t.load_even_data2(x, table_load_sine_derivs(x));
                       }});
    loaders.push_back({"load_exact_data with derivatives", [](LGLInterpTable &t, const Nodes &x) {
                           t.load_exact_data(x, table_load_sine_derivs(x));
                       }});
    return loaders;
}

void expect_table_empty(const LGLInterpTable &tab) {
    EXPECT_EQ(tab.num_states_, 0);
    EXPECT_EQ(tab.num_blocks_, 0);
    EXPECT_EQ(tab.t0_, 0.0);
    EXPECT_EQ(tab.tf_, 0.0);
    EXPECT_EQ(tab.total_t_, 0.0);
    EXPECT_EQ(tab.delta_t_, 0.0);
    EXPECT_THROW((void)tab.interpolate(0.5), std::invalid_argument);
}

} // namespace

TEST(LGLTableRobustness, ThrowingOdeEmptiesTableAndKeepsMethod) {
    // 7 nodes suit the blocks of all three modes; 6 nodes suit only those of LGL3.
    const auto good = table_load_sine_nodes(7, 0.0, 1.0);
    const auto outside = table_load_sine_nodes(7, 1.5, 2.5);
    for (auto mode :
         {TranscriptionModes::LGL3, TranscriptionModes::LGL5, TranscriptionModes::LGL7}) {
        for (const auto &loader : ode_table_loaders()) {
            SCOPED_TRACE(loader.name + ", block size " +
                         std::to_string(make_time_limited_table(mode).block_size_));
            auto tab = make_time_limited_table(mode);
            const int block_size = tab.block_size_;
            ASSERT_NO_THROW(loader.load(tab, good));

            EXPECT_THROW(loader.load(tab, outside), std::runtime_error);
            expect_table_empty(tab);
            EXPECT_EQ(tab.method_, mode);
            EXPECT_EQ(tab.block_size_, block_size);

            if (mode != TranscriptionModes::LGL3) {
                EXPECT_THROW(tab.load_even_data(table_load_sine_nodes(6, 0.0, 1.0)),
                             std::invalid_argument);
            }
            ASSERT_NO_THROW(tab.load_uneven_data(4, good));
            EXPECT_EQ(tab.num_blocks_, 4);
            EXPECT_EQ(tab.num_states_, 4 * (block_size - 1) + 1);
            EXPECT_NEAR(tab.interpolate(0.37)[0], std::sin(0.37), 1e-5);
        }
    }
}

TEST(LGLTableRobustness, ThrowingOdeLeavesTableUnchangedOnMakePeriodic) {
    LGLInterpTable tab(GenericFunction<-1, -1>(StateLimitedTableOde()), /*xv=*/1, /*uv=*/1,
                       TranscriptionModes::LGL3);
    const int stride = tab.block_size_ - 1;
    const int num_blocks = 4;
    const int num_nodes = num_blocks * stride + 1;
    std::vector<Eigen::VectorXd> nodes(num_nodes);
    for (int i = 0; i < num_nodes; ++i) {
        nodes[i] = Eigen::VectorXd(3);
        nodes[i] << (i == 0 ? 1.0 + 1.0e-9 : 1.0 - 1.0e-9), double(i) / double(num_nodes - 1),
            (i == 0 ? 0.0 : 1.0);
    }
    tab.set_blocked_controls(true);
    tab.load_even_data(nodes);
    const Eigen::MatrixXd xtu_before = tab.xtu_data_;
    const Eigen::MatrixXd xdot_before = tab.xdot_data_;
    const Eigen::MatrixXd block_xdot_before = tab.block_xdot_data_;
    const double t0_before = tab.t0_;
    const double tf_before = tab.tf_;
    EXPECT_THROW(tab.make_periodic(), std::runtime_error);
    EXPECT_FALSE(tab.periodic_);
    EXPECT_EQ(tab.xtu_data_, xtu_before);
    EXPECT_EQ(tab.xdot_data_, xdot_before);
    EXPECT_EQ(tab.block_xdot_data_, block_xdot_before);
    EXPECT_EQ(tab.t0_, t0_before);
    EXPECT_EQ(tab.tf_, tf_before);
}

TEST(LGLTableRobustness, FailedUnevenLoadWithoutOdeKeepsMethod) {
    LGLInterpTable tab(/*xv=*/1, /*uv=*/0, TranscriptionModes::LGL5);
    // Two nodes are too few for the finite-difference derivatives.
    EXPECT_THROW(tab.load_uneven_data(4, table_load_sine_nodes(2, 0.0, 1.0)),
                 std::invalid_argument);
    expect_table_empty(tab);
    EXPECT_EQ(tab.method_, TranscriptionModes::LGL5);
    EXPECT_THROW(tab.load_even_data(table_load_sine_nodes(6, 0.0, 1.0)), std::invalid_argument);

    ASSERT_NO_THROW(tab.load_uneven_data(4, table_load_sine_nodes(41, 0.0, 1.0)));
    EXPECT_EQ(tab.num_states_, 9);
    EXPECT_NEAR(tab.interpolate(0.37)[0], std::sin(0.37), 1e-5);
}

TEST(LGLTableRobustness, RefusedResampleArgumentsPreserveOldData) {
    using Nodes = std::vector<Eigen::VectorXd>;
    auto tab = make_time_limited_table(TranscriptionModes::LGL5);
    const auto good = table_load_sine_nodes(7, 0.0, 1.0);
    tab.load_even_data(good);
    const Eigen::VectorXd before = tab.interpolate(0.37);

    auto expect_refused = [&](auto &&load, const std::string &argument, const std::string &value) {
        try {
            load();
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument &e) {
            const std::string msg = e.what();
            EXPECT_NE(msg.find(argument), std::string::npos) << msg;
            EXPECT_NE(msg.find("got " + value), std::string::npos) << msg;
        }
        EXPECT_EQ(tab.method_, TranscriptionModes::LGL5);
        EXPECT_EQ(tab.num_states_, 7);
        EXPECT_EQ(tab.tf_, 1.0);
        EXPECT_EQ(tab.interpolate(0.37), before);
    };
    for (int dnum : {0, -1, -3}) {
        expect_refused([&] { tab.load_uneven_data(dnum, good); }, "dnum", std::to_string(dnum));
        expect_refused([&] { tab.load_regular_data(dnum, good); }, "dnum", std::to_string(dnum));
    }
    const Nodes single = table_load_sine_nodes(1, 0.0, 1.0);
    expect_refused([&] { tab.load_uneven_data(4, single); }, "xtudat", "1");
    expect_refused([&] { tab.load_regular_data(4, single); }, "xtudat", "1");
}

TEST(LGLTableRobustness, FewerNodesThanOneBlockRefused) {
    for (const auto &loader : all_table_loaders()) {
        SCOPED_TRACE(loader.name);
        auto tab = make_time_limited_table(TranscriptionModes::LGL3);
        EXPECT_THROW(loader.load(tab, table_load_sine_nodes(1, 0.0, 1.0)), std::invalid_argument);
        expect_table_empty(tab);
    }
}

TEST(LGLTableRobustness, LoadClearsPeriodicFlag) {
    const auto nodes = table_load_sine_nodes(7, 0.0, 1.0);
    for (const auto &loader : all_table_loaders()) {
        SCOPED_TRACE(loader.name);
        auto fresh = make_time_limited_table(TranscriptionModes::LGL3);
        loader.load(fresh, nodes);

        auto reused = make_time_limited_table(TranscriptionModes::LGL3);
        reused.load_even_data(nodes);
        reused.periodic_ = true;
        loader.load(reused, nodes);
        EXPECT_FALSE(reused.periodic_);
        EXPECT_EQ(reused.interpolate(1.05), fresh.interpolate(1.05));
    }
}

TEST(LGLTableRobustness, ExactLoadClearsBlockWidth) {
    const auto nodes = table_load_sine_nodes(7, 0.0, 1.0);
    auto tab = make_time_limited_table(TranscriptionModes::LGL5);
    tab.load_even_data(nodes);
    ASSERT_GT(tab.delta_t_, 0.0);
    tab.load_exact_data(nodes);
    EXPECT_EQ(tab.delta_t_, 0.0);

    tab.load_even_data(nodes);
    ASSERT_GT(tab.delta_t_, 0.0);
    tab.load_exact_data(nodes, table_load_sine_derivs(nodes));
    EXPECT_EQ(tab.delta_t_, 0.0);
}

namespace {

struct LglTableBlockedData {
    std::vector<Eigen::VectorXd> nodes;
    std::vector<Eigen::VectorXd> derivs;
    std::vector<double> boundaries;
    std::vector<double> controls;
};

LglTableBlockedData lgl_table_blocked_data(TranscriptionModes mode,
                                           const std::vector<double> &widths) {
    LGLInterpTable shape(/*xv=*/1, /*uv=*/1, mode);
    const int block_size = shape.block_size_;
    const int num_blocks = static_cast<int>(widths.size());
    LglTableBlockedData data;
    data.boundaries.resize(num_blocks + 1, 0.0);
    for (int i = 0; i < num_blocks; i++) {
        data.boundaries[i + 1] = data.boundaries[i] + widths[i];
    }
    for (double &b : data.boundaries) {
        b /= data.boundaries.back();
    }
    data.controls.resize(num_blocks);
    for (int i = 0; i < num_blocks; i++) {
        data.controls[i] = double(i + 1);
    }
    const int num_nodes = num_blocks * (block_size - 1) + 1;
    for (int id = 0; id < num_nodes; id++) {
        int block = num_blocks - 1;
        int local = block_size - 1;
        if (id < num_nodes - 1) {
            block = id / (block_size - 1);
            local = id % (block_size - 1);
        }
        const double left = data.boundaries[block];
        const double width = data.boundaries[block + 1] - left;
        const double t = left + shape.t_spacing_[local] * width;
        Eigen::VectorXd node(3);
        node << t, t, data.controls[block];
        data.nodes.push_back(node);
        data.derivs.push_back(Eigen::VectorXd::Constant(1, 1.0));
    }
    return data;
}

double lgl_table_lagrange(const std::vector<double> &nodes, const std::vector<double> &values,
                          double s) {
    double result = 0.0;
    for (int i = 0; i < static_cast<int>(nodes.size()); i++) {
        double basis = 1.0;
        for (int j = 0; j < static_cast<int>(nodes.size()); j++) {
            if (j != i) {
                basis *= (s - nodes[j]) / (nodes[i] - nodes[j]);
            }
        }
        result += values[i] * basis;
    }
    return result;
}

std::vector<double> lgl_table_block_control_values(const LglTableBlockedData &data, int block) {
    const int num_blocks = static_cast<int>(data.controls.size());
    const int block_size = static_cast<int>((data.nodes.size() - 1) / num_blocks) + 1;
    const int stride = block_size - 1;
    std::vector<double> values(block_size);
    for (int j = 0; j < block_size; j++) {
        const int node_block = block + (j == stride ? 1 : 0);
        values[j] = data.controls[std::min(node_block, num_blocks - 1)];
    }
    return values;
}

void lgl_table_check_blocked_controls(const LglTableBlockedData &data, TranscriptionModes mode,
                                      bool even) {
    LGLInterpTable tab(/*xv=*/1, /*uv=*/1, mode);
    tab.set_blocked_controls(true);
    if (even) {
        tab.load_even_data2(data.nodes, data.derivs);
    } else {
        tab.load_exact_data(data.nodes, data.derivs);
    }
    const int num_blocks = static_cast<int>(data.controls.size());
    const int block_size = tab.block_size_;
    const std::vector<double> &b = data.boundaries;
    const std::vector<double> &u = data.controls;

    auto check_blocked = [&](double t, double expected) {
        SCOPED_TRACE(fmt::format("blocked t={} expected={}", t, expected));
        EXPECT_NEAR(tab.interpolate(t)[2], expected, 1e-12);
        const auto deriv = tab.interpolate_deriv(t);
        EXPECT_NEAR(deriv(2, 0), expected, 1e-12);
        EXPECT_DOUBLE_EQ(deriv(2, 1), 0.0);
    };

    for (int k = 1; k < num_blocks; k++) {
        check_blocked(b[k], u[k]);
        const double t_before = b[k] - 1e-3 * (b[k] - b[k - 1]);
        check_blocked(t_before, u[k - 1]);
    }
    for (int k = 0; k < num_blocks; k++) {
        const double width = b[k + 1] - b[k];
        for (double s : {0.25, 0.75}) {
            check_blocked(b[k] + s * width, u[k]);
        }
    }
    check_blocked(b[num_blocks], u[num_blocks - 1]);

    tab.set_blocked_controls(false);
    auto check_interpolated = [&](double t, int block, double s) {
        const auto values = lgl_table_block_control_values(data, block);
        const std::vector<double> spacing(tab.t_spacing_.data(),
                                          tab.t_spacing_.data() + block_size);
        const double expected = lgl_table_lagrange(spacing, values, s);
        SCOPED_TRACE(fmt::format("unblocked t={} block={} s={}", t, block, s));
        EXPECT_NEAR(tab.interpolate(t)[2], expected, 1e-12);
    };

    for (int k = 1; k < num_blocks; k++) {
        check_interpolated(b[k], k, 0.0);
        const double t_before = b[k] - 1e-3 * (b[k] - b[k - 1]);
        const double s_before = (t_before - b[k - 1]) / (b[k] - b[k - 1]);
        check_interpolated(t_before, k - 1, s_before);
    }
    for (int k = 0; k < num_blocks; k++) {
        const double width = b[k + 1] - b[k];
        for (double s : {0.25, 0.75}) {
            check_interpolated(b[k] + s * width, k, s);
        }
    }
    check_interpolated(b[num_blocks], num_blocks - 1, 1.0);
}

} // namespace

TEST(LGLTableRobustness, BlockConstantControlsResampleAtBlockBoundaries) {
    const std::vector<double> equal_widths = {1.0, 1.0, 1.0, 1.0};
    const std::vector<double> unequal_widths = {0.1, 0.2, 0.3, 0.4};
    for (auto mode : {TranscriptionModes::LGL3, TranscriptionModes::LGL5, TranscriptionModes::LGL7,
                      TranscriptionModes::Trapezoidal}) {
        for (bool even : {true, false}) {
            SCOPED_TRACE(fmt::format("mode {} even {}", static_cast<int>(mode), even));
            const auto data = lgl_table_blocked_data(mode, even ? equal_widths : unequal_widths);
            lgl_table_check_blocked_controls(data, mode, even);
        }
    }
}

namespace {

struct BlockedControlTableOde
    : tycho::vf::VectorFunction<BlockedControlTableOde, 3, 1,
                                tycho::vf::DenseDerivativeMode::FDiffFwd,
                                tycho::vf::DenseDerivativeMode::FDiffFwd> {
    using Base = tycho::vf::VectorFunction<BlockedControlTableOde, 3, 1,
                                           tycho::vf::DenseDerivativeMode::FDiffFwd,
                                           tycho::vf::DenseDerivativeMode::FDiffFwd>;
    VF_TYPE_ALIASES(Base)

    template <class InType, class OutType>
    inline void compute_impl(CVecRef<InType> x, CVecRef<OutType> fx_) const {
        VecRef<OutType> fx = fx_.const_cast_derived();
        fx[0] = x[2];
    }
};

LGLInterpTable lgl_table_blocked_ode_table(TranscriptionModes mode) {
    return LGLInterpTable(GenericFunction<-1, -1>(BlockedControlTableOde()), /*xv=*/1,
                          /*uv=*/1, mode);
}

struct LglTableBlockedOdeData {
    std::vector<Eigen::VectorXd> nodes;
    std::vector<double> boundaries;
    std::vector<double> controls;
    std::vector<double> left_states;
};

LglTableBlockedOdeData lgl_table_blocked_ode_data(TranscriptionModes mode,
                                                  const std::vector<double> &widths,
                                                  const std::vector<double> &controls, double t0) {
    LGLInterpTable shape(/*xv=*/1, /*uv=*/1, mode);
    const int stride = shape.block_size_ - 1;
    const int num_blocks = static_cast<int>(widths.size());
    LglTableBlockedOdeData data;
    data.controls = controls;
    data.boundaries.resize(num_blocks + 1, t0);
    for (int i = 0; i < num_blocks; i++) {
        data.boundaries[i + 1] = data.boundaries[i] + widths[i];
    }
    data.left_states.resize(num_blocks + 1, 0.0);
    for (int i = 0; i < num_blocks; i++) {
        data.left_states[i + 1] = data.left_states[i] + controls[i] * widths[i];
    }
    const int num_nodes = num_blocks * stride + 1;
    data.nodes.resize(num_nodes);
    for (int id = 0; id < num_nodes; id++) {
        int block = num_blocks - 1;
        int local = stride;
        if (id < num_nodes - 1) {
            block = id / stride;
            local = id % stride;
        }
        const double left = data.boundaries[block];
        const double width = data.boundaries[block + 1] - left;
        const double t = left + shape.t_spacing_[local] * width;
        const double x = data.left_states[block] + controls[block] * (t - left);
        data.nodes[id] = Eigen::VectorXd(3);
        data.nodes[id] << x, t, controls[block];
    }
    return data;
}

struct PeriodicBlockedControlTableOde
    : tycho::vf::VectorFunction<PeriodicBlockedControlTableOde, 3, 1,
                                tycho::vf::DenseDerivativeMode::FDiffFwd,
                                tycho::vf::DenseDerivativeMode::FDiffFwd> {
    using Base = tycho::vf::VectorFunction<PeriodicBlockedControlTableOde, 3, 1,
                                           tycho::vf::DenseDerivativeMode::FDiffFwd,
                                           tycho::vf::DenseDerivativeMode::FDiffFwd>;
    VF_TYPE_ALIASES(Base)

    template <class InType, class OutType>
    inline void compute_impl(CVecRef<InType> x, CVecRef<OutType> fx_) const {
        VecRef<OutType> fx = fx_.const_cast_derived();
        fx[0] = x[0] + x[2];
    }
};

} // namespace

TEST(LGLTableRobustness, BlockConstantOdeInterpolationMatchesPiecewiseSolution) {
    const std::vector<double> widths = {0.1, 0.2, 0.3, 0.4};
    const std::vector<double> controls = {1.0, -2.0, 3.0, 0.5};
    for (auto mode :
         {TranscriptionModes::LGL3, TranscriptionModes::LGL5, TranscriptionModes::LGL7}) {
        SCOPED_TRACE(fmt::format("mode {}", static_cast<int>(mode)));
        const auto data = lgl_table_blocked_ode_data(mode, widths, controls, 0.0);
        auto tab = lgl_table_blocked_ode_table(mode);
        tab.set_blocked_controls(true);
        tab.load_exact_data(data.nodes);
        for (int b = 0; b < static_cast<int>(widths.size()); b++) {
            const double left = data.boundaries[b];
            const double width = widths[b];
            const double u = controls[b];
            for (double s : {0.1, 0.25, 0.5, 0.75, 0.9}) {
                const double t = left + s * width;
                const double expected_x = data.left_states[b] + u * (t - left);
                const auto fx = tab.interpolate(t);
                const auto deriv = tab.interpolate_deriv(t);
                SCOPED_TRACE(fmt::format("block {} s {}", b, s));
                EXPECT_NEAR(fx[0], expected_x, 1e-10);
                EXPECT_NEAR(fx[2], u, 1e-10);
                EXPECT_NEAR(deriv(0, 0), expected_x, 1e-10);
                EXPECT_NEAR(deriv(0, 1), u, 1e-10);
            }
        }
    }
}

TEST(LGLTableRobustness, BlockConstantMakePeriodicMatchesDirectPeriodicLoad) {
    const std::vector<double> widths = {0.1, 0.2, 0.3, 0.4};
    const std::vector<double> controls = {1.0, -2.0, 3.0, -1.5 + 1.0e-8};
    for (auto mode :
         {TranscriptionModes::LGL3, TranscriptionModes::LGL5, TranscriptionModes::LGL7}) {
        SCOPED_TRACE(fmt::format("mode {}", static_cast<int>(mode)));
        const auto data = lgl_table_blocked_ode_data(mode, widths, controls, 0.0);
        LGLInterpTable tab(GenericFunction<-1, -1>(PeriodicBlockedControlTableOde()), /*xv=*/1,
                           /*uv=*/1, mode);
        tab.set_blocked_controls(true);
        tab.load_exact_data(data.nodes);
        tab.make_periodic();

        std::vector<Eigen::VectorXd> periodic_nodes = data.nodes;
        const int last = static_cast<int>(periodic_nodes.size()) - 1;
        periodic_nodes[last].head(tab.x_vars_) = periodic_nodes[0].head(tab.x_vars_);
        LGLInterpTable direct(GenericFunction<-1, -1>(PeriodicBlockedControlTableOde()), /*xv=*/1,
                              /*uv=*/1, mode);
        direct.set_blocked_controls(true);
        direct.load_exact_data(periodic_nodes);

        const int block_size = tab.block_size_;
        const int start = (block_size - 1) * (tab.num_blocks_ - 1);
        const double t_left = tab.xtu_data_(tab.axis_, start);
        const double t_right = tab.xtu_data_(tab.axis_, start + block_size - 1);
        for (double s : {0.1, 0.25, 0.5, 0.75, 0.9}) {
            const double t = t_left + s * (t_right - t_left);
            SCOPED_TRACE(fmt::format("s {}", s));
            const Eigen::VectorXd value_a = tab.interpolate(t);
            const Eigen::VectorXd value_b = direct.interpolate(t);
            ASSERT_EQ(value_a.size(), value_b.size());
            for (Eigen::Index k = 0; k < value_a.size(); ++k) {
                EXPECT_NEAR(value_a[k], value_b[k], 1.0e-14 * std::max(1.0, std::abs(value_b[k])));
            }
            const auto deriv_a = tab.interpolate_deriv(t);
            const auto deriv_b = direct.interpolate_deriv(t);
            ASSERT_EQ(deriv_a.rows(), deriv_b.rows());
            ASSERT_EQ(deriv_a.cols(), deriv_b.cols());
            for (Eigen::Index r = 0; r < deriv_a.rows(); ++r) {
                for (Eigen::Index c = 0; c < deriv_a.cols(); ++c) {
                    EXPECT_NEAR(deriv_a(r, c), deriv_b(r, c),
                                1.0e-14 * std::max(1.0, std::abs(deriv_b(r, c))));
                }
            }
        }

        ASSERT_EQ(tab.block_xdot_data_.rows(), tab.x_vars_);
        ASSERT_EQ(tab.block_xdot_data_.cols(), block_size * tab.num_blocks_);
        for (int b = 0; b < tab.num_blocks_; ++b) {
            for (int j = 0; j < block_size - 1; ++j) {
                const int block_col = b * block_size + j;
                const int node_col = (block_size - 1) * b + j;
                for (Eigen::Index r = 0; r < tab.x_vars_; ++r) {
                    EXPECT_EQ(tab.block_xdot_data_(r, block_col), tab.xdot_data_(r, node_col));
                }
            }
        }
    }
}

TEST(LGLTableRobustness, BlockConstantControlsAtLargeTimesUseStartingBlock) {
    const int num_blocks = 4;
    const double base = 7.5e8;
    const double width = 10.0;
    auto tab = lgl_table_blocked_ode_table(TranscriptionModes::LGL3);
    tab.set_blocked_controls(true);
    std::vector<double> controls(num_blocks);
    for (int b = 0; b < num_blocks; b++) {
        controls[b] = double(b + 1);
    }
    std::vector<double> times(num_blocks + 1);
    for (int k = 0; k <= num_blocks; k++) {
        times[k] = base + width * double(k);
    }
    for (int k = 1; k < num_blocks; k++) {
        times[k] = std::nextafter(times[k], times[0]);
    }
    std::vector<Eigen::VectorXd> nodes(num_blocks + 1);
    for (int k = 0; k <= num_blocks; k++) {
        const int block = std::min(k, num_blocks - 1);
        nodes[k] = Eigen::VectorXd(3);
        nodes[k] << 0.0, times[k], controls[block];
    }
    tab.load_even_data(nodes);
    for (int k = 0; k <= num_blocks; k++) {
        const int block = std::min(k, num_blocks - 1);
        SCOPED_TRACE(fmt::format("node {} t={}", k, times[k]));
        EXPECT_NEAR(tab.interpolate(times[k])[2], controls[block], 1e-12);
    }
}
