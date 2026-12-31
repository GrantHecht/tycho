///////////////////////////////////////////////////////////////////////////////
// Phase construction tests
///////////////////////////////////////////////////////////////////////////////

#include "oc_test_utils.h"
#include <gtest/gtest.h>

using namespace tycho;
using namespace TychoTest;

namespace {

std::vector<double> phase_construction_equal_boundaries(int num_blocks) {
    std::vector<double> boundaries(num_blocks + 1);
    for (int k = 0; k <= num_blocks; k++) {
        boundaries[k] = double(k) / double(num_blocks);
    }
    return boundaries;
}

std::vector<double> phase_construction_unequal_boundaries(int num_blocks) {
    const double n = double(num_blocks);
    const double slope = 0.5 / n;
    std::vector<double> widths(num_blocks);
    for (int k = 0; k < num_blocks; k++) {
        widths[k] = (1.0 / n) * (1.0 + slope * (double(k) - 0.5 * (n - 1.0)));
    }
    std::vector<double> boundaries(num_blocks + 1, 0.0);
    for (int k = 0; k < num_blocks; k++) {
        boundaries[k + 1] = boundaries[k] + widths[k];
    }
    const double total = boundaries.back();
    for (double &b : boundaries) {
        b /= total;
    }
    return boundaries;
}

std::vector<Eigen::VectorXd>
phase_construction_block_control_nodes(TranscriptionModes mode,
                                       const std::vector<double> &boundaries) {
    LGLInterpTable shape(/*xv=*/3, /*uv=*/1, mode);
    const int stride = shape.block_size_ - 1;
    const int num_blocks = static_cast<int>(boundaries.size()) - 1;
    const int num_nodes = num_blocks * stride + 1;
    std::vector<Eigen::VectorXd> nodes(num_nodes);
    for (int id = 0; id < num_nodes; id++) {
        int block = num_blocks - 1;
        int local = stride;
        if (id < num_nodes - 1) {
            block = id / stride;
            local = id % stride;
        }
        const double left = boundaries[block];
        const double width = boundaries[block + 1] - left;
        const double t = left + shape.t_spacing_[local] * width;
        nodes[id] = Eigen::VectorXd::Zero(5);
        nodes[id][3] = t;
        nodes[id][4] = double(block);
    }
    return nodes;
}

void phase_construction_expect_block_controls(const ODEPhase<BrachODE> &phase,
                                              TranscriptionModes mode, int num_blocks,
                                              int divisor) {
    const auto traj = phase.return_traj();
    LGLInterpTable shape(/*xv=*/3, /*uv=*/1, mode);
    const int stride = shape.block_size_ - 1;
    ASSERT_EQ(static_cast<int>(traj.size()), num_blocks * stride + 1);
    for (int j = 0; j < static_cast<int>(traj.size()); j++) {
        const int block = std::min(j / stride, num_blocks - 1);
        EXPECT_NEAR(traj[j][4], double(block / divisor), 1e-12)
            << "node " << j << " block " << block;
    }
}

void phase_construction_expect_same_nodes(const ODEPhase<BrachODE> &phase,
                                          const std::vector<Eigen::VectorXd> &expected) {
    const auto actual = phase.return_traj();
    ASSERT_EQ(actual.size(), expected.size());
    for (int j = 0; j < static_cast<int>(actual.size()); j++) {
        ASSERT_EQ(actual[j].size(), expected[j].size());
        for (int k = 0; k < 4; k++) {
            EXPECT_NEAR(actual[j][k], expected[j][k], 1e-12) << "node " << j << " var " << k;
        }
        EXPECT_NEAR(actual[j][4], expected[j][4], 1e-12) << "node " << j;
    }
}

void phase_construction_expect_nodes_near(const ODEPhase<BrachODE> &phase,
                                          const std::vector<Eigen::VectorXd> &expected) {
    const auto actual = phase.return_traj();
    ASSERT_EQ(actual.size(), expected.size());
    for (int j = 0; j < static_cast<int>(actual.size()); j++) {
        ASSERT_EQ(actual[j].size(), expected[j].size());
        for (int k = 0; k < 5; k++) {
            EXPECT_NEAR(actual[j][k], expected[j][k], 1e-12) << "node " << j << " var " << k;
        }
    }
}

std::vector<Eigen::VectorXd>
phase_construction_smooth_nodes(TranscriptionModes mode, const std::vector<double> &boundaries) {
    LGLInterpTable shape(/*xv=*/3, /*uv=*/1, mode);
    const int stride = shape.block_size_ - 1;
    const int num_blocks = static_cast<int>(boundaries.size()) - 1;
    const int num_nodes = num_blocks * stride + 1;
    std::vector<Eigen::VectorXd> nodes(num_nodes);
    for (int id = 0; id < num_nodes; id++) {
        int block = num_blocks - 1;
        int local = stride;
        if (id < num_nodes - 1) {
            block = id / stride;
            local = id % stride;
        }
        const double left = boundaries[block];
        const double width = boundaries[block + 1] - left;
        const double t = left + shape.t_spacing_[local] * width;
        nodes[id] = Eigen::VectorXd::Zero(5);
        nodes[id][0] = std::sin(3.0 * t);
        nodes[id][1] = std::cos(2.0 * t);
        nodes[id][2] = t * t;
        nodes[id][3] = t;
        nodes[id][4] = std::sin(5.0 * t);
    }
    return nodes;
}

} // namespace

TEST_F(OptimalControlTest, BrachPhaseConstruct) {
    auto phase = make_brach_phase();
    // Phase should be constructable without error
    SUCCEED();
}

TEST_F(OptimalControlTest, BrachPhaseTranscribe) {
    auto phase = make_brach_phase();
    phase->transcribe(false, false);
    // After transcription, we can query the trajectory
    auto traj = phase->return_traj();
    EXPECT_GT(traj.size(), 0u);
}

TEST_F(OptimalControlTest, BrachPhaseBoundaryConstraints) {
    auto phase = make_brach_phase();
    phase->transcribe(false, false);
    auto traj = phase->return_traj();

    // Initial trajectory should have correct front boundary (from the guess)
    EXPECT_EQ(traj.front().size(), 5);
}

TEST_F(OptimalControlTest, TrajectorylessPhaseEntryPointsThrow) {
    LinearODE ode;
    ODEPhase<LinearODE> phase(ode, TranscriptionModes::LGL3);
    const std::string expected = "No trajectory is set: call set_traj() first.";

    auto expect_no_traj = [&](auto &&fn) {
        try {
            fn();
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument &e) {
            EXPECT_EQ(std::string(e.what()), expected);
        }
    };

    expect_no_traj([&] { phase.transcribe(); });
    expect_no_traj([&] { (void)phase.calc_global_error(); });
    Eigen::VectorXd tsnd;
    Eigen::MatrixXd mesh_errors;
    Eigen::MatrixXd mesh_dist;
    expect_no_traj([&] { phase.get_meshinfo_deboor(tsnd, mesh_errors, mesh_dist); });
    expect_no_traj([&] { phase.get_meshinfo_integrator(tsnd, mesh_errors, mesh_dist); });
    expect_no_traj([&] { (void)phase.calc_switches(); });
    expect_no_traj([&] { (void)phase.check_mesh(); });
    expect_no_traj([&] { (void)phase.get_mesh_info(false, 4); });
    expect_no_traj([&] { (void)phase.refine_traj_equal(4); });
    expect_no_traj([&] { phase.refine_traj_manual(2); });
    expect_no_traj([&] { phase.refine_traj_auto(); });
    expect_no_traj([&] { (void)phase.return_traj_range(2, 0.0, 1.0); });
    expect_no_traj([&] { (void)phase.return_traj_range_nd(2, 0.0, 1.0); });
    expect_no_traj([&] { (void)phase.return_traj_table(); });
    expect_no_traj([&] { (void)phase.return_costate_traj(); });
    expect_no_traj([&] { (void)phase.return_traj_error(); });
    expect_no_traj([&] { phase.update_mesh(); });
    expect_no_traj([&] { phase.switch_transcription_mode(TranscriptionModes::LGL3); });
    Eigen::VectorXi idx(1);
    idx << 0;
    Eigen::VectorXd vals(1);
    vals << 1.0;
    expect_no_traj([&] { phase.sub_variables(PhaseRegionFlags::Path, idx, vals); });
}

TEST_F(OptimalControlTest, TrajectorylessPhaseSolveThrowsThenSolvesAfterSetTraj) {
    auto valid = make_linear_phase(2);
    auto guess = valid->return_traj();
    LinearODE ode;
    auto phase = std::make_shared<ODEPhase<LinearODE>>(ode, TranscriptionModes::LGL3);

    Eigen::VectorXi front_idx = Eigen::VectorXi::LinSpaced(3, 0, 2);
    Eigen::VectorXd front_val(3);
    front_val << 0.0, 1.0, 0.0;
    phase->add_boundary_value(PhaseRegionFlags::Front, front_idx, front_val, ScaleModes::AUTO);
    Eigen::VectorXi back_idx(1);
    back_idx << 2;
    Eigen::VectorXd back_val(1);
    back_val << 1.0;
    phase->add_boundary_value(PhaseRegionFlags::Back, back_idx, back_val, ScaleModes::AUTO);

    tycho::solvers::IpmSolver ipm;
    ipm.options().common.verbosity = hven::Verbosity::kSilent;
    ipm.options().common.threads = 1;
    try {
        (void)phase->solve(&ipm, {.mode = tycho::solvers::Mode::Feasible});
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument &e) {
        EXPECT_EQ(std::string(e.what()), "No trajectory is set: call set_traj() first.");
    }

    phase->set_traj(guess, 2);
    auto status = phase->solve(&ipm, {.mode = tycho::solvers::Mode::Feasible}).status_;
    EXPECT_TRUE(tycho::solvers::stage_succeeded(status));
}

TEST_F(OptimalControlTest, SetTrajShortRowThrowsAndLeavesPhaseUsable) {
    LinearODE ode;
    auto phase = std::make_shared<ODEPhase<LinearODE>>(ode, TranscriptionModes::LGL3);

    std::vector<Eigen::VectorXd> mesh;
    Eigen::VectorXd n0(3);
    n0 << 0.0, 1.0, 0.0;
    Eigen::VectorXd n1(2);
    n1 << 0.5, 0.5;
    Eigen::VectorXd n2(3);
    n2 << 1.0, 1.0, 1.0;
    mesh = {n0, n1, n2};

    auto expect_short_row = [&](auto &&fn) {
        try {
            fn();
            FAIL() << "expected std::invalid_argument";
        } catch (const std::invalid_argument &e) {
            const std::string msg = e.what();
            EXPECT_NE(msg.find("Row 1"), std::string::npos) << msg;
            EXPECT_NE(msg.find("length 2"), std::string::npos) << msg;
            EXPECT_NE(msg.find("expected 3"), std::string::npos) << msg;
        }
    };

    expect_short_row([&] { phase->set_traj(mesh, 2); });
    Eigen::VectorXd dbs(2);
    dbs << 0.0, 1.0;
    Eigen::VectorXi dpb(1);
    dpb << 2;
    expect_short_row([&] { phase->set_traj(mesh, dbs, dpb, false); });
    expect_short_row([&] { phase->set_traj(mesh); });

    phase->set_traj(make_linear_phase(2)->return_traj(), 2);
    EXPECT_FALSE(phase->return_traj().empty());
}

TEST_F(OptimalControlTest, RefusedModeSwitchLeavesPhaseUsable) {
    Eigen::VectorXd dbs = Eigen::VectorXd::LinSpaced(4, 0.0, 1.0);
    Eigen::VectorXi dpb(2); // one bin too few
    dpb << 2, 2;

    // CentralShooting sets the control mode to BlockConstant, the other modes do not.
    for (auto new_mode : {TranscriptionModes::LGL7, TranscriptionModes::CentralShooting}) {
        for (auto control_mode : {ControlModes::NoSpline, ControlModes::BlockConstant}) {
            auto phase = make_linear_phase(4);
            phase->set_control_mode(control_mode);
            ASSERT_EQ(phase->return_traj().size(), 5u);

            EXPECT_THROW(phase->switch_transcription_mode(new_mode, dbs, dpb),
                         std::invalid_argument);
            LGLInterpTable table = phase->return_traj_table();
            EXPECT_EQ(table.method_, TranscriptionModes::LGL3);
            EXPECT_EQ(table.blocked_controls_, control_mode == ControlModes::BlockConstant);

            tycho::solvers::IpmSolver ipm;
            ipm.options().common.verbosity = hven::Verbosity::kSilent;
            ipm.options().common.threads = 1;
            auto status = phase->solve(&ipm, {.mode = tycho::solvers::Mode::Feasible}).status_;
            EXPECT_TRUE(tycho::solvers::stage_succeeded(status));
            EXPECT_EQ(phase->return_traj().size(), 5u);
        }
    }
}

TEST_F(OptimalControlTest, UnequalMeshResamplingKeepsSmoothNodes) {
    for (auto mode : {TranscriptionModes::LGL3, TranscriptionModes::LGL5, TranscriptionModes::LGL7,
                      TranscriptionModes::Trapezoidal}) {
        SCOPED_TRACE(fmt::format("mode {}", static_cast<int>(mode)));
        const int num_blocks = 5;
        const auto boundaries = phase_construction_unequal_boundaries(num_blocks);
        const auto mesh = phase_construction_smooth_nodes(mode, boundaries);
        Eigen::VectorXd dbs(boundaries.size());
        for (int i = 0; i < static_cast<int>(boundaries.size()); i++) {
            dbs[i] = boundaries[i];
        }
        Eigen::VectorXi dpb = Eigen::VectorXi::Ones(num_blocks);
        BrachODE ode(9.81);
        auto phase = std::make_shared<ODEPhase<BrachODE>>(ode, mode);
        phase->set_control_mode(ControlModes::NoSpline);
        phase->set_traj(mesh, dbs, dpb, true);
        const auto before = phase->return_traj();
        phase->set_traj(before);
        phase_construction_expect_nodes_near(*phase, before);
    }
}

TEST_F(OptimalControlTest, ReturnTrajRangeUnequalMeshReturnsNodeValues) {
    const std::vector<double> boundaries = {0.0, 0.5, 0.75, 1.0};
    const int num_blocks = 3;
    BrachODE ode(9.81);
    auto phase = std::make_shared<ODEPhase<BrachODE>>(ode, TranscriptionModes::LGL3);
    phase->set_control_mode(ControlModes::BlockConstant);
    auto mesh = phase_construction_block_control_nodes(TranscriptionModes::LGL3, boundaries);
    for (auto &node : mesh) {
        const double t = node[3];
        node[0] = std::sin(3.0 * t);
        node[1] = std::cos(2.0 * t);
        node[2] = t * t;
    }
    Eigen::VectorXd dbs(boundaries.size());
    for (int i = 0; i < static_cast<int>(boundaries.size()); i++) {
        dbs[i] = boundaries[i];
    }
    Eigen::VectorXi dpb = Eigen::VectorXi::Ones(num_blocks);
    phase->set_traj(mesh, dbs, dpb, true);
    const auto before = phase->return_traj();
    const auto range = phase->return_traj_range(4, 0.0, 1.0);
    ASSERT_EQ(range.size(), 5u);
    const int out_index[4] = {0, 2, 3, 4};
    for (int j = 0; j < 4; j++) {
        const auto &actual = range[out_index[j]];
        const auto &expected = before[j];
        ASSERT_EQ(actual.size(), expected.size());
        for (int k = 0; k < 5; k++) {
            EXPECT_NEAR(actual[k], expected[k], 1e-12) << "node " << j << " var " << k;
        }
    }
}

TEST_F(OptimalControlTest, BlockConstantResamplingKeepsBlockControls) {
    for (auto mode : {TranscriptionModes::LGL3, TranscriptionModes::LGL5, TranscriptionModes::LGL7,
                      TranscriptionModes::Trapezoidal}) {
        for (int num_blocks : {4, 5, 10, 12}) {
            for (bool unequal : {false, true}) {
                SCOPED_TRACE(fmt::format("mode {}, blocks {}, unequal {}", static_cast<int>(mode),
                                         num_blocks, unequal));
                BrachODE ode(9.81);
                auto phase = std::make_shared<ODEPhase<BrachODE>>(ode, mode);
                phase->set_control_mode(ControlModes::BlockConstant);
                const auto boundaries = unequal ? phase_construction_unequal_boundaries(num_blocks)
                                                : phase_construction_equal_boundaries(num_blocks);
                const auto mesh = phase_construction_block_control_nodes(mode, boundaries);

                Eigen::VectorXd dbs(boundaries.size());
                for (int i = 0; i < static_cast<int>(boundaries.size()); i++) {
                    dbs[i] = boundaries[i];
                }
                Eigen::VectorXi dpb = Eigen::VectorXi::Ones(num_blocks);
                auto set_traj = [&]() {
                    const auto traj = phase->return_traj();
                    if (unequal) {
                        phase->set_traj(traj, dbs, dpb, true);
                    } else {
                        phase->set_traj(traj, num_blocks);
                    }
                };

                if (unequal) {
                    phase->set_traj(mesh, dbs, dpb, true);
                } else {
                    phase->set_traj(mesh, num_blocks);
                }
                phase_construction_expect_block_controls(*phase, mode, num_blocks, 1);

                if (unequal) {
                    const auto before = phase->return_traj();
                    phase->set_traj(before);
                    phase_construction_expect_same_nodes(*phase, before);
                    phase->switch_transcription_mode(mode);
                    phase_construction_expect_same_nodes(*phase, before);
                }

                for (int i = 0; i < 3; i++) {
                    set_traj();
                    phase_construction_expect_block_controls(*phase, mode, num_blocks, 1);
                }

                phase->refine_traj_manual(num_blocks);
                phase_construction_expect_block_controls(*phase, mode, num_blocks, 1);

                phase->switch_transcription_mode(mode);
                phase_construction_expect_block_controls(*phase, mode, num_blocks, 1);

                phase->refine_traj_manual(2 * num_blocks);
                phase_construction_expect_block_controls(*phase, mode, 2 * num_blocks, 2);
            }
        }
    }
}

TEST_F(OptimalControlTest, ModeSwitchKeepsControlModeOfTable) {
    // Nodes from the start of one block to the start of the next.
    const std::vector<std::pair<TranscriptionModes, int>> modes = {
        {TranscriptionModes::LGL3, 1},
        {TranscriptionModes::LGL5, 2},
        {TranscriptionModes::LGL7, 3},
        {TranscriptionModes::Trapezoidal, 1},
        {TranscriptionModes::CentralShooting, 1}};
    const Eigen::VectorXd dbs = Eigen::VectorXd::LinSpaced(5, 0.0, 1.0);
    const Eigen::VectorXi dpb = Eigen::VectorXi::Ones(4);

    for (auto control_mode : {ControlModes::BlockConstant, ControlModes::NoSpline}) {
        for (auto [new_mode, stride] : modes) {
            SCOPED_TRACE(fmt::format("transcription mode {}, control mode {}",
                                     static_cast<int>(new_mode), static_cast<int>(control_mode)));
            auto phase = make_brach_phase(20, 4);
            phase->set_control_mode(control_mode);
            auto guess = phase->return_traj();
            for (auto &node : guess) {
                node[4] = 0.5 + node[3];
            }
            phase->switch_transcription_mode(new_mode);
            // Give every node its own control; set_traj() does not change the flag of the table.
            phase->set_traj(guess, dbs, dpb, true);

            // CentralShooting always sets the control mode to BlockConstant.
            const bool constant = control_mode == ControlModes::BlockConstant ||
                                  new_mode == TranscriptionModes::CentralShooting;
            auto traj = phase->return_traj();
            LGLInterpTable table = phase->return_traj_table();
            EXPECT_EQ(table.blocked_controls_, constant);
            ASSERT_EQ(traj.size(), static_cast<std::size_t>(4 * stride + 1));
            for (int start = 0; start + stride < static_cast<int>(traj.size()); start += stride) {
                const auto &first = traj[start];
                const auto &last = traj[start + stride];
                ASSERT_GT(last[4] - first[4], 0.1);
                for (double s : {0.25, 0.75}) {
                    const double expected =
                        constant ? first[4] : first[4] + s * (last[4] - first[4]);
                    const double t = first[3] + s * (last[3] - first[3]);
                    EXPECT_NEAR(table.interpolate(t)[4], expected, 1e-12);
                }
            }
        }
    }
}
