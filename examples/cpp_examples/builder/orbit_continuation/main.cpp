#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <tycho/tycho.h>
#include <vector>

using namespace tycho;
using namespace tycho::vf;
using namespace tycho::oc;

static constexpr double MuEarth = 3.986004418e14; // m^3/s^2
static constexpr double MuMoon = 4.9048695e12;    // m^3/s^2

static const double mu = MuMoon / (MuEarth + MuMoon);

ODE make_cr3bp_ode(double mu_val) {
    auto args = ODEArguments(6, 0, 0);
    auto state = args.head<6>();

    Eigen::Vector3d zero3 = Eigen::Vector3d::Zero();
    auto zero_accel = Constant<7, 3>(7, zero3);

    auto dyn = astro::CRTBPDynamics(mu_val);
    auto ode_expr = GenericFunction<-1, -1>(dyn.eval(stack(state, zero_accel)));

    return ODE(ode_expr, 6, 0)
        .var_group("R", 0, 3)
        .var_group("V", 3, 3)
        .var_names({{"x", 0}, {"y", 1}, {"z", 2}, {"vx", 3}, {"vy", 4}, {"vz", 5}, {"t", 6}});
}

static constexpr double integ_dt = 3.1415 / 10000.0;

std::vector<Eigen::VectorXd> solve_periodic(const ODE &ode, const Eigen::VectorXd &ig,
                                            const std::vector<Eigen::VectorXd> &traj_guess,
                                            const std::vector<int> &fix_init = {0, 1, 2}) {
    constexpr int nSeg = 150;
    auto phase = ode.phase(TranscriptionModes::LGL3, traj_guess, nSeg);
    phase.set_num_partitions(8);

    for (int idx : fix_init) {
        phase.add_boundary_value(PhaseRegionFlags::Front, idx, ig[idx]);
    }
    // vx=0 and t=0 fixed at the front unconditionally; half-period symmetry
    // enforced via the Back BC below.
    phase.add_boundary_value(PhaseRegionFlags::Front, 3, 0.0);
    phase.add_boundary_value(PhaseRegionFlags::Front, 6, 0.0);

    // Back BC: y = 0, vx = 0, vz = 0 — half-period crossing of the x-z plane.
    phase.add_boundary_value(PhaseRegionFlags::Back, 1, 0.0);
    phase.add_boundary_value(PhaseRegionFlags::Back, 3, 0.0);
    phase.add_boundary_value(PhaseRegionFlags::Back, 5, 0.0);

    // A phase of length zero would meet all of these conditions too. The check
    // for jumps in contin compares neighbors, so it would miss that in the first orbit.
    phase.add_lower_delta_time_bound(0.5);

    tycho::solvers::IpmSolver ipm;
    ipm.options().common.feasibility_tol = 1e-12;
    auto flag = phase.solve(ipm, {.mode = tycho::solvers::Mode::Feasible}).status_;
    if (!tycho::solvers::stage_succeeded(flag)) {
        std::ostringstream msg;
        msg << "No orbit found near " << ig.head<6>().transpose() << ": " << hven::to_string(flag);
        throw std::runtime_error(msg.str());
    }

    return phase.return_traj();
}

// Step ig[cIdx] by dx until sign(x[cIdx] - lim) flips.
std::vector<std::vector<Eigen::VectorXd>> contin(const ODE &ode, const Eigen::VectorXd &ig,
                                                 double tf, int cIdx, double dx, double lim,
                                                 const std::vector<int> &fix_init = {0, 1, 2}) {
    // Calculate the first orbit; its guess is the integrated initial state.
    auto integ = ode.integrator().step(integ_dt).build();
    auto traj_guess = integ.integrate_dense(ig, tf, 1000);

    std::vector<std::vector<Eigen::VectorXd>> traj_list;
    traj_list.push_back(solve_periodic(ode, ig, traj_guess, fix_init));

    int sign = (traj_list.back().front()[cIdx] - lim) >= 0.0 ? 1 : -1;
    int sign_last = sign;
    while (sign == sign_last) {
        // The guess for this step is the whole last orbit. Integrating its shifted
        // initial state instead would miss the final conditions, more so the closer
        // the orbits come to the Moon: near z = 0.19 we would lose the halos.
        auto last = traj_list.back();
        Eigen::VectorXd g = last.front();
        g[cIdx] += dx;

        auto sol = solve_periodic(ode, g, last, fix_init);

        // Neighbors in these families differ by about 20 |dx| at most, so a larger jump
        // means that the family is lost. With a large dx, a loss can go unnoticed.
        double jump = (sol.front().head<6>() - last.front().head<6>()).cwiseAbs().maxCoeff();
        jump = std::max(jump, std::abs(sol.back()[6] - last.back()[6]));
        if (jump > 25.0 * std::abs(dx)) {
            std::ostringstream msg;
            msg << "Lost the family at " << g.head<6>().transpose() << ": jump of " << std::fixed
                << std::setprecision(3) << jump;
            throw std::runtime_error(msg.str());
        }

        traj_list.push_back(std::move(sol));
        sign_last = sign;
        sign = (traj_list.back().front()[cIdx] - lim) >= 0.0 ? 1 : -1;
    }

    std::cout << "Followed " << traj_list.size() << " orbits, half period from " << std::fixed
              << std::setprecision(4) << traj_list.front().back()[6] << " to "
              << traj_list.back().back()[6] << "\n";
    return traj_list;
}

int main() try {
    auto ode = make_cr3bp_ode(mu);

    std::cout << "=== Orbit Continuation: CR3BP L1 families (Earth-Moon) ===\n\n";

    Eigen::VectorXd ig_lyap(7);
    ig_lyap.setZero();
    ig_lyap[0] = 0.8234;
    ig_lyap[4] = 0.1263;
    double tf_lyap = 1.3;

    std::cout << "L1 Lyapunov continuation...\n";
    auto lyap_family = contin(ode, ig_lyap, tf_lyap, /*cIdx=*/0, /*dx=*/-0.001, /*lim=*/0.77);

    Eigen::VectorXd ig_halo(7);
    ig_halo.setZero();
    ig_halo[0] = 0.8234;
    ig_halo[4] = 0.1263;
    double tf_halo = 1.3715;

    std::cout << "L1 Halo continuation...\n";
    auto halo_family =
        contin(ode, ig_halo, tf_halo, /*cIdx=*/2, /*dx=*/0.001, /*lim=*/0.214, {1, 2, 5});

    std::cout << "\n=== Results ===\n";
    std::cout << "  Lyapunov orbits: " << lyap_family.size() << "\n";
    std::cout << "  Halo orbits:     " << halo_family.size() << "\n";

    auto check_periodicity = [](const std::vector<Eigen::VectorXd> &orbit, const char *name) {
        double y_err = std::abs(orbit.back()[1]);
        double vx_err = std::abs(orbit.back()[3]);
        std::cout << "  " << name << " last orbit: |y(tf)| = " << std::scientific
                  << std::setprecision(2) << y_err << ", |vx(tf)| = " << vx_err << "\n";
        return y_err < 1e-8 && vx_err < 1e-8;
    };
    bool ok = check_periodicity(lyap_family.back(), "Lyapunov") &&
              check_periodicity(halo_family.back(), "Halo") && lyap_family.size() >= 3 &&
              halo_family.size() >= 3;
    if (ok) {
        std::cout << "\nOrbitContinuation: PASSED\n";
        return EXIT_SUCCESS;
    }
    std::cerr << "\nOrbitContinuation: FAILED (periodicity or orbit count insufficient)\n";
    return EXIT_FAILURE;
} catch (const std::exception &e) {
    std::cerr << "OrbitContinuation: " << e.what() << "\n";
    return EXIT_FAILURE;
}
