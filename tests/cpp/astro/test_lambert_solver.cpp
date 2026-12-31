///////////////////////////////////////////////////////////////////////////////
// Lambert solver tests
//
// Simple, short-way, long-way, multi-revolution, self-consistency, and
// near-antipodal transfer tests.
///////////////////////////////////////////////////////////////////////////////

#include "astro_test_utils.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <random>
#include <tycho/tycho.h>

using namespace tycho;
using namespace TychoTest;

TEST(LambertSolver, SimpleTransfer) {
    // Transfer between two points on a circular orbit
    double a = 7000.0;

    Vector3<double> R1, R2;
    R1 << a, 0.0, 0.0;
    // 60 degree transfer
    R2 << a * std::cos(std::numbers::pi / 3.0), a * std::sin(std::numbers::pi / 3.0), 0.0;

    // Flight time for 60 degree transfer on circular orbit
    double T = 2.0 * std::numbers::pi * std::sqrt(a * a * a / MU_EARTH);
    double dt = T / 6.0; // 60 degrees = 1/6 of period

    auto result = lambert_izzo<double>(R1, R2, dt, MU_EARTH, false);
    auto &V1 = result[0];
    auto &V2 = result[1];

    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(std::isfinite(V1[i])) << "V1[" << i << "] not finite";
        EXPECT_TRUE(std::isfinite(V2[i])) << "V2[" << i << "] not finite";
    }
}

TEST(LambertSolver, ShortWayTransfer) {
    Vector3<double> R1, R2;
    R1 << 7000.0, 0.0, 0.0;
    R2 << 0.0, 8000.0, 0.0; // 90 degree transfer

    double dt = 2000.0; // seconds
    auto result = lambert_izzo<double>(R1, R2, dt, MU_EARTH, false);

    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(std::isfinite(result[0][i]));
        EXPECT_TRUE(std::isfinite(result[1][i]));
    }
}

TEST(LambertSolver, LongWayTransfer) {
    Vector3<double> R1, R2;
    R1 << 7000.0, 0.0, 0.0;
    R2 << 0.0, 8000.0, 0.0;

    double dt = 5000.0;
    auto result = lambert_izzo<double>(R1, R2, dt, MU_EARTH, true);

    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(std::isfinite(result[0][i]));
        EXPECT_TRUE(std::isfinite(result[1][i]));
    }
}

TEST(LambertSolver, MultiRevolution) {
    Vector3<double> R1, R2;
    R1 << 7000.0, 0.0, 0.0;
    R2 << 0.0, 7000.0, 0.0;

    // Long enough flight time for multi-rev
    double T = 2.0 * std::numbers::pi * std::sqrt(7000.0 * 7000.0 * 7000.0 / MU_EARTH);
    double dt = T + T / 4.0; // 1.25 periods

    auto result = lambert_izzo<double>(R1, R2, dt, MU_EARTH, false, 1, false);

    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(std::isfinite(result[0][i])) << "Multi-rev V1[" << i << "] not finite";
        EXPECT_TRUE(std::isfinite(result[1][i])) << "Multi-rev V2[" << i << "] not finite";
    }
}

TEST(LambertSolver, SelfConsistency) {
    // Solve Lambert, then propagate with V1 — should arrive at R2.
    // Use the same well-conditioned 60-degree circular orbit geometry as SimpleTransfer.
    double a = 7000.0;
    Vector3<double> R1, R2;
    R1 << a, 0.0, 0.0;
    R2 << a * std::cos(std::numbers::pi / 3.0), a * std::sin(std::numbers::pi / 3.0), 0.0;

    double T = 2.0 * std::numbers::pi * std::sqrt(a * a * a / MU_EARTH);
    double dt = T / 6.0; // 60 degrees = 1/6 of period
    auto result = lambert_izzo<double>(R1, R2, dt, MU_EARTH, false);
    auto &V1 = result[0];

    // Propagate from R1 with V1 for dt
    Vector6<double> rv0;
    rv0 << R1[0], R1[1], R1[2], V1[0], V1[1], V1[2];
    Vector6<double> rv_final = propagate_cartesian<double>(rv0, dt, MU_EARTH);

    // Final position should match R2
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(rv_final[i], R2[i], 0.01)
            << "Position " << i << " mismatch in Lambert self-consistency";
    }
}

TEST(LambertSolver, NearAntipodalTransfer) {
    // Near-180 degree transfer (slightly off to avoid exact degeneracy)
    Vector3<double> R1, R2;
    R1 << 7000.0, 0.0, 0.0;
    R2 << -6999.0, 100.0, 0.0; // ~179 degrees
    double dt = 4000.0;
    auto result = lambert_izzo<double>(R1, R2, dt, MU_EARTH, false);
    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(std::isfinite(result[0][i]))
            << "V1[" << i << "] not finite for near-antipodal transfer";
        EXPECT_TRUE(std::isfinite(result[1][i]))
            << "V2[" << i << "] not finite for near-antipodal transfer";
    }
}

TEST(LambertSolver, RandomCollinearPositionsGiveNaNV1V2) {
    std::mt19937 rng(0x1a2b3c4dU);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double radius = 7000.0;
    const double dt = 4000.0;
    for (int n = 0; n < 500; ++n) {
        const double az = 2.0 * std::numbers::pi * dist(rng);
        const double cos_pol = 2.0 * dist(rng) - 1.0;
        const double sin_pol = std::sqrt(1.0 - cos_pol * cos_pol);
        Vector3<double> R1;
        R1 << radius * sin_pol * std::cos(az), radius * sin_pol * std::sin(az), radius * cos_pol;
        for (double factor : {-1.0, -1.7}) {
            const Vector3<double> R2 = factor * R1;
            const auto result = lambert_izzo<double>(R1, R2, dt, MU_EARTH, false);
            for (int i = 0; i < 3; ++i) {
                EXPECT_FALSE(std::isfinite(result[0][i]))
                    << "V1[" << i << "] finite for sample " << n << " factor " << factor;
                EXPECT_FALSE(std::isfinite(result[1][i]))
                    << "V2[" << i << "] finite for sample " << n << " factor " << factor;
            }
        }
    }
}

TEST(LambertSolver, NearAntipodalOffsetTransferReachesTarget) {
    const double radius = 7000.0;
    const double dt = 4000.0;
    const double angle = std::numbers::pi - 1.0e-6;
    Vector3<double> R1;
    R1 << radius, 0.0, 0.0;
    Vector3<double> R2;
    R2 << radius * std::cos(angle), radius * std::sin(angle), 0.0;
    for (bool longway : {false, true}) {
        SCOPED_TRACE(longway ? "longway" : "shortway");
        const auto result = lambert_izzo<double>(R1, R2, dt, MU_EARTH, longway);
        for (int i = 0; i < 3; ++i) {
            EXPECT_TRUE(std::isfinite(result[0][i])) << "V1[" << i << "] not finite";
            EXPECT_TRUE(std::isfinite(result[1][i])) << "V2[" << i << "] not finite";
        }
        Vector6<double> rv0;
        rv0 << R1[0], R1[1], R1[2], result[0][0], result[0][1], result[0][2];
        const Vector6<double> rvf = propagate_cartesian<double>(rv0, dt, MU_EARTH);
        const double rel_err = (rvf.head<3>() - R2).norm() / R2.norm();
        EXPECT_LT(rel_err, 1.0e-6) << "relative position error " << rel_err;
    }
}

TEST(LambertSolver, CollinearArrayLaneOnlyIsNaN) {
    using SS = Eigen::Array<double, 4, 1>;
    Vector3<SS> R1s;
    Vector3<SS> R2s;
    Vector3<SS> V1s;
    Vector3<SS> V2s;
    SS dts;
    std::array<bool, 4> lws = {false, false, false, false};
    std::array<int, 4> exint;

    const double a = 7000.0;
    const double period = 2.0 * std::numbers::pi * std::sqrt(a * a * a / MU_EARTH);
    const double angle = std::numbers::pi / 3.0;
    for (int lane = 0; lane < 4; ++lane) {
        dts[lane] = period / 6.0;
        if (lane == 2) {
            const double theta1 = 0.37;
            R1s[0][lane] = a * std::cos(theta1);
            R1s[1][lane] = a * std::sin(theta1);
            R1s[2][lane] = 0.0;
            R2s[0][lane] = -1.7 * R1s[0][lane];
            R2s[1][lane] = -1.7 * R1s[1][lane];
            R2s[2][lane] = 0.0;
            const double a_transfer = 0.5 * (a + 1.7 * a);
            dts[lane] =
                std::numbers::pi * std::sqrt(a_transfer * a_transfer * a_transfer / MU_EARTH);
        } else {
            R1s[0][lane] = a;
            R1s[1][lane] = 0.0;
            R1s[2][lane] = 0.0;
            R2s[0][lane] = a * std::cos(angle);
            R2s[1][lane] = a * std::sin(angle);
            R2s[2][lane] = 0.0;
        }
    }

    lambert_izzo_impl(R1s, R2s, dts, MU_EARTH, lws, 0, false, V1s, V2s, exint);

    for (int lane = 0; lane < 4; ++lane) {
        for (int i = 0; i < 3; ++i) {
            if (lane == 2) {
                EXPECT_FALSE(std::isfinite(V1s[i][lane])) << "lane " << lane << " V1[" << i << "]";
                EXPECT_FALSE(std::isfinite(V2s[i][lane])) << "lane " << lane << " V2[" << i << "]";
            } else {
                EXPECT_TRUE(std::isfinite(V1s[i][lane])) << "lane " << lane << " V1[" << i << "]";
                EXPECT_TRUE(std::isfinite(V2s[i][lane])) << "lane " << lane << " V2[" << i << "]";
            }
        }
    }
}
