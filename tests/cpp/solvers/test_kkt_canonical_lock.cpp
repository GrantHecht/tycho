///////////////////////////////////////////////////////////////////////////////
// Regression test for the canonical KKT lock-column protocol.
//
// The constraint scatter, the objective Hessian scatter and the clash detection
// all key a symmetric physical KKT slot through kkt_canonical_lock_col(a, b) ==
// min(a, b), so every claimant of a slot agrees on the lock column.
//
// The functional replica writes a mirror-ordered shared Hessian pair from both a
// constraint and an objective and compares every physical KKT slot against an
// independently computed dense reference. It is a deterministic, single-threaded
// run: it catches keying and accounting drift, not a timing race.
//
// Kept as a light TU: only tycho/vector_functions.h is included, not the
// tycho/tycho.h umbrella.
///////////////////////////////////////////////////////////////////////////////

#include <tycho/vector_functions.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <mutex>
#include <vector>

using tycho::solvers::kkt_canonical_lock_col;
using tycho::solvers::SolverIndexingData;

///////////////////////////////////////////////////////////////////////////////
// Functional replica: mirror-ordered shared Hessian pair written by both a
// constraint and an objective across two "partitions", checked against an
// independent dense reference.
///////////////////////////////////////////////////////////////////////////////

TEST(KktCanonicalLockMirrorPair, ScatterMatchesDenseReference) {
    // f: R^2 -> R, nonlinear (norm), so both Jacobian and (non-degenerate) Hessian
    // elements are exercised.
    auto f = tycho::vf::Arguments<2>().norm();

    // Partition 0: constraint, local -> global order [1, 0] (MIRROR).
    Eigen::MatrixXi vindexA(2, 1);
    vindexA << 1, 0;
    Eigen::MatrixXi cindexA(1, 1);
    cindexA << 0;
    SolverIndexingData dataA(2, 1, vindexA, cindexA);

    // Partition 1: objective, local -> global order [0, 1] (ascending).
    Eigen::MatrixXi vindexB(2, 1);
    vindexB << 0, 1;
    SolverIndexingData dataB(2, vindexB);

    const int kkt_dim = 3; // 2 primal + 1 constraint row
    const int conoffset = 2;
    const int nelems = 5 + 3; // A: 3 hess + 2 jac ; B: 3 hess

    Eigen::VectorXi rows = Eigen::VectorXi::Constant(nelems, -1);
    Eigen::VectorXi cols = Eigen::VectorXi::Constant(nelems, -1);
    Eigen::VectorXi part_ids(nelems);
    int freeloc = 0;
    f.get_kkt_space(rows, cols, freeloc, conoffset, true, true, dataA);
    part_ids.head(freeloc).setConstant(0);
    int b_start = freeloc;
    f.get_kkt_space(rows, cols, freeloc, 0, false, true, dataB);
    part_ids.segment(b_start, freeloc - b_start).setConstant(1);
    ASSERT_EQ(freeloc, nelems);

    int gfree = 0;
    Eigen::VectorXi gxrows(4);
    dataA.get_gradient_space(gxrows, gfree);
    dataB.get_gradient_space(gxrows, gfree);
    int cfree = 0;
    Eigen::VectorXi fxrows(1);
    dataA.get_constraint_space(fxrows, cfree);

    // Keep the raw (pre-swap) coordinates for the reference accumulation below.
    std::vector<std::pair<int, int>> raw(nelems);
    for (int i = 0; i < nelems; i++)
        raw[i] = {rows[i], cols[i]};

    // ---- analyze_sparsity, replicated verbatim (NonLinearProgram::analyze_sparsity) ----
    Eigen::SparseMatrix<double, Eigen::RowMajor> KKTmat(kkt_dim, kkt_dim);
    {
        std::vector<Eigen::Triplet<double>> kktvec;
        for (int i = 0; i < nelems; i++) {
            int row = rows[i], col = cols[i];
            if (col <= row) {
                kktvec.emplace_back(col, row, 1.0);
            } else {
                rows[i] = col;
                cols[i] = row;
                kktvec.emplace_back(row, col, 1.0);
            }
        }
        KKTmat.setFromTriplets(kktvec.begin(), kktvec.end());
        KKTmat.makeCompressed();
    }
    Eigen::VectorXi locs = Eigen::VectorXi::Constant(nelems, -1);
    {
        Eigen::VectorXi innerNNZ(kkt_dim);
        for (int i = 0; i < kkt_dim; i++)
            innerNNZ[i] = KKTmat.row(i).nonZeros();
        for (int i = 0; i < nelems; i++) {
            int row = rows[i], col = cols[i];
            for (int k = 0; k < innerNNZ[col]; k++) {
                if (KKTmat.innerIndexPtr()[KKTmat.outerIndexPtr()[col] + k] == row) {
                    locs[i] = KKTmat.outerIndexPtr()[col] + k;
                    break;
                }
            }
        }
        for (int i = 0; i < nelems; i++)
            ASSERT_GE(locs[i], 0) << "kkt location resolved for elem " << i;
    }

    // ---- get_mat_space clash detection, canonical keying via the SHARED helper ----
    Eigen::MatrixXi KKTclash(2, kkt_dim);
    KKTclash.setZero();
    for (int i = 0; i < nelems; i++)
        KKTclash(part_ids[i], kkt_canonical_lock_col(rows[i], cols[i])) = 1;
    Eigen::VectorXi clashes(kkt_dim);
    int nclash = 0;
    for (int i = 0; i < kkt_dim; i++)
        clashes[i] = (KKTclash.col(i).sum() > 1) ? nclash++ : -1;
    std::vector<std::mutex> locks(nclash);
    EXPECT_NE(clashes[0], -1) << "canonical col 0 contested (mirror pair + shared diag)";
    EXPECT_NE(clashes[1], -1) << "canonical col 1 contested (shared diag (1,1))";
    EXPECT_EQ(clashes[2], -1) << "constraint row col 2 uncontested";

    // Structural agreement: both scatter sites and the clash detection key through
    // kkt_canonical_lock_col, so for every physical slot all claimants map to the same
    // column by construction -- invariant under the analyze_sparsity swap above.
    for (int i = 0; i < nelems; i++)
        EXPECT_EQ(kkt_canonical_lock_col(rows[i], cols[i]),
                  kkt_canonical_lock_col(raw[i].first, raw[i].second));

    // ---- run BOTH scatters through the REAL template bodies ----
    Eigen::VectorXd X(2);
    X << 0.8, -1.7;
    Eigen::VectorXd L(1);
    L << 2.5;
    const double ObjScale = 1.75;

    for (int k = 0; k < KKTmat.nonZeros(); k++)
        KKTmat.valuePtr()[k] = 0.0;

    Eigen::VectorXd FX = Eigen::VectorXd::Zero(1);
    Eigen::VectorXd AGX = Eigen::VectorXd::Zero(4);
    f.constraints_jacobian_adjointgradient_adjointhessian(X, L, FX, AGX, KKTmat, locs, clashes,
                                                          locks, dataA);
    double Val = 0.0;
    Eigen::VectorXd GX = Eigen::VectorXd::Zero(4);
    f.objective_gradient_hessian(ObjScale, X, Val, GX, KKTmat, locs, clashes, locks, dataB);

    // ---- independent dense reference: recompute local Jacobian/Hessians directly and
    // accumulate into a dense lower-triangle mirror using the RAW recorded coordinates.
    // This is deliberately NOT a call through kkt_fill_all/kkt_fill_hess -- it must be
    // independent of the code under test to be a meaningful check. ----
    Eigen::MatrixXd Mref = Eigen::MatrixXd::Zero(kkt_dim, kkt_dim);
    auto accum = [&](int r, int c, double v) { Mref(std::max(r, c), std::min(r, c)) += v; };
    {
        // Partition 0 (constraint, locals map to globals [1, 0]): x_local = (X[1], X[0]).
        Eigen::VectorXd x(2), fx(1), gx(2), lm(1);
        Eigen::MatrixXd jx(1, 2), hx(2, 2);
        x << X[1], X[0];
        lm << L[0];
        fx.setZero();
        jx.setZero();
        gx.setZero();
        hx.setZero();
        f.compute_jacobian_adjointgradient_adjointhessian(x, fx, jx, gx, hx, lm);
        int e = 0;
        for (int i = 0; i < 2; i++) {
            for (int j = i; j < 2; j++)
                accum(raw[e].first, raw[e].second, hx(j, i)), e++;
            accum(raw[e].first, raw[e].second, jx(0, i)), e++;
        }
    }
    {
        // Partition 1 (objective, locals map to globals [0, 1]).
        Eigen::VectorXd x(2), fx(1), gx(2), lm(1);
        Eigen::MatrixXd jx(1, 2), hx(2, 2);
        x << X[0], X[1];
        lm << ObjScale;
        fx.setZero();
        jx.setZero();
        gx.setZero();
        hx.setZero();
        f.compute_jacobian_adjointgradient_adjointhessian(x, fx, jx, gx, hx, lm);
        int e = 5;
        for (int i = 0; i < 2; i++)
            for (int j = i; j < 2; j++)
                accum(raw[e].first, raw[e].second, hx(j, i)), e++;
    }

    // ---- compare: every physical slot's accumulated value ----
    // NOT bit-for-bit, and deliberately so. Six of the eight slots do agree
    // exactly, but the diagonal slot (1,1) -- the one both partitions write --
    // drifts by ~4 ULP (measured 2.2e-16 on a value of 0.410) because the
    // scatter path and this reference sum the two contributions in a different
    // order, and the objective side additionally applies ObjScale at a
    // different point in the expression under the project's -ffast-math build.
    // 1e-13 is three decades above that measured drift and many decades below
    // any keying/accounting error, which changes a slot's value by a whole
    // contribution (order 1 here), not by a rounding step.
    for (int i = 0; i < nelems; i++) {
        double got = KKTmat.valuePtr()[locs[i]];
        double want = Mref(rows[i], cols[i]); // rows/cols are canonical (lower) now
        EXPECT_NEAR(got, want, 1e-13) << "slot (" << rows[i] << "," << cols[i] << ")";
    }

    // The mirror pair (1, 0) is the slot both partitions actually contend for -- assert it
    // explicitly in addition to the loop above so a future refactor that reorders `nelems`
    // still exercises the exact regression scenario this test was written for.
    EXPECT_NEAR(KKTmat.valuePtr()[locs[1]], Mref(1, 0), 1e-13);
}

///////////////////////////////////////////////////////////////////////////////
// Local Hessian pairs whose two inputs read the same global variable.
// f(a, b, c) = a*b + 3*a*c + 5*a*a has local lower Hessian H(0,0) = 10,
// H(1,0) = 1, H(2,0) = 3, zeros elsewhere. Inputs a, b, c read x0, x0, x1:
// f = 6*x0^2 + 3*x0*x1, so d2f/dx0^2 = 12, d2f/dx0dx1 = 3, d2f/dx1^2 = 0.
// H(1,0) is added twice since a and b name the same variable: 10 + 2*1 = 12.
///////////////////////////////////////////////////////////////////////////////

namespace {

struct KktRepeatedVariableOptions {
    std::array<int, 3> vindex;
    bool constraint;
    bool reduced;
};

template <class Wrap>
Eigen::MatrixXd kkt_rep_var_run_as(const KktRepeatedVariableOptions &opt, Wrap wrap) {
    auto args = tycho::vf::Arguments<3>();
    auto a = args.coeff<0>();
    auto b = args.coeff<1>();
    auto c = args.coeff<2>();
    auto f = a * b + 3.0 * a * c + 5.0 * a * a;
    auto &&fn = wrap(f);

    Eigen::MatrixXi vindex(3, 1);
    for (int i = 0; i < 3; ++i)
        vindex(i) = opt.vindex[i];
    Eigen::MatrixXi cindex(1, 1);
    cindex << 0;
    SolverIndexingData data =
        opt.constraint ? SolverIndexingData(3, 1, vindex, cindex) : SolverIndexingData(3, vindex);
    if (opt.reduced) {
        Eigen::MatrixXi vout(3, 1);
        for (int i = 0; i < 3; ++i)
            vout(i) = opt.vindex[i] == 1 ? -1 : opt.vindex[i];
        data.set_output_v_index(vout);
    }
    int surviving = 0;
    for (int i = 0; i < 3; ++i)
        if (!opt.reduced || opt.vindex[i] != 1)
            surviving = std::max(surviving, opt.vindex[i] + 1);
    const int kkt_dim = surviving + (opt.constraint ? 1 : 0);
    const int nelems = 6 + (opt.constraint ? 3 : 0);
    Eigen::VectorXi rows = Eigen::VectorXi::Constant(nelems, -1);
    Eigen::VectorXi cols = Eigen::VectorXi::Constant(nelems, -1);
    int freeloc = 0;
    fn.get_kkt_space(rows, cols, freeloc, opt.constraint ? surviving : 0, opt.constraint, true,
                     data);
    EXPECT_EQ(freeloc, nelems);
    int gfree = 0, cfree = 0;
    Eigen::VectorXi gxrows(3), fxrows(1);
    data.get_gradient_space(gxrows, gfree);
    if (opt.constraint)
        data.get_constraint_space(fxrows, cfree);

    std::vector<Eigen::Triplet<double>> triplets;
    for (int e = 0; e < nelems; ++e) {
        if (rows[e] < 0 || cols[e] < 0) {
            rows[e] = cols[e] = -1;
            continue;
        }
        if (cols[e] > rows[e])
            std::swap(rows[e], cols[e]);
        triplets.emplace_back(cols[e], rows[e], 1.0);
    }
    Eigen::SparseMatrix<double, Eigen::RowMajor> KKTmat(kkt_dim, kkt_dim);
    KKTmat.setFromTriplets(triplets.begin(), triplets.end());
    KKTmat.makeCompressed();
    Eigen::VectorXi locs = Eigen::VectorXi::Constant(nelems, -1);
    for (int e = 0; e < nelems; ++e) {
        if (rows[e] < 0)
            continue;
        for (Eigen::Index k = KKTmat.outerIndexPtr()[cols[e]];
             k < KKTmat.outerIndexPtr()[cols[e] + 1]; ++k)
            if (KKTmat.innerIndexPtr()[k] == rows[e]) {
                locs[e] = static_cast<int>(k);
                break;
            }
    }
    std::fill_n(KKTmat.valuePtr(), KKTmat.nonZeros(), 0.0);

    Eigen::VectorXd X(3);
    X << 0.8, -1.7, 0.5;
    Eigen::VectorXi clashes = Eigen::VectorXi::Constant(kkt_dim, -1);
    std::vector<std::mutex> locks;
    if (opt.constraint) {
        Eigen::VectorXd L(1), FX = Eigen::VectorXd::Zero(1);
        Eigen::VectorXd AGX = Eigen::VectorXd::Zero(3);
        L << 1.0;
        fn.constraints_jacobian_adjointgradient_adjointhessian(X, L, FX, AGX, KKTmat, locs, clashes,
                                                               locks, data);
    } else {
        double Val = 0.0;
        Eigen::VectorXd GX = Eigen::VectorXd::Zero(3);
        fn.objective_gradient_hessian(1.0, X, Val, GX, KKTmat, locs, clashes, locks, data);
    }
    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(kkt_dim, kkt_dim);
    for (int e = 0; e < nelems; ++e)
        if (locs[e] >= 0)
            M(rows[e], cols[e]) = KKTmat.valuePtr()[locs[e]];
    return M;
}

Eigen::MatrixXd kkt_rep_var_run(const KktRepeatedVariableOptions &opt) {
    return kkt_rep_var_run_as(opt, [](auto &f) -> decltype(auto) { return (f); });
}

void kkt_rep_var_expect(const Eigen::MatrixXd &got, const Eigen::MatrixXd &want) {
    EXPECT_LT((got - want).cwiseAbs().maxCoeff(), 1e-12) << "got:\n" << got;
}

} // namespace

TEST(KktRepeatedVariable, ConstraintHessianDoublesSharedVariablePair) {
    Eigen::MatrixXd want(3, 3);
    want << 12.0, 0.0, 0.0, 3.0, 0.0, 0.0, 4.5, 2.4, 0.0;
    kkt_rep_var_expect(kkt_rep_var_run({{0, 0, 1}, true, false}), want);
}

TEST(KktRepeatedVariable, ObjectiveHessianDoublesSharedVariablePair) {
    Eigen::MatrixXd want = (Eigen::MatrixXd(2, 2) << 12.0, 0.0, 3.0, 0.0).finished();
    kkt_rep_var_expect(kkt_rep_var_run({{0, 0, 1}, false, false}), want);
}

TEST(KktRepeatedVariable, DifferentVariablesInDescendingOrderStayUnchanged) {
    Eigen::MatrixXd want(3, 3);
    want << 0.0, 0.0, 0.0, 1.0, 10.0, 0.0, 0.0, 3.0, 0.0;
    kkt_rep_var_expect(kkt_rep_var_run({{1, 0, 2}, false, false}), want);
}

TEST(KktRepeatedVariable, ReducedHessianDoublesSharedVariablePair) {
    Eigen::MatrixXd want = (Eigen::MatrixXd(2, 2) << 12.0, 0.0, 4.5, 0.0).finished();
    kkt_rep_var_expect(kkt_rep_var_run({{0, 0, 1}, true, true}), want);
}

TEST(KktRepeatedVariable, ReducedObjectiveHessianDoublesSharedVariablePair) {
    Eigen::MatrixXd want = (Eigen::MatrixXd(1, 1) << 12.0).finished();
    kkt_rep_var_expect(kkt_rep_var_run({{0, 0, 1}, false, true}), want);
}

TEST(KktRepeatedVariable, TypeErasedReducedSeparatedSharedPair) {
    Eigen::MatrixXd want = (Eigen::MatrixXd(2, 2) << 16.0, 0.0, 11.1, 0.0).finished();
    // f = x0*x1 + 8*x0^2: d2f/dx0^2 = 16, df/dx0 = x1 + 16*x0 = 11.1.
    auto wrap = [](auto &g) { return tycho::vf::GenericFunction<-1, 1>(g); };
    kkt_rep_var_expect(kkt_rep_var_run_as({{0, 1, 0}, true, true}, wrap), want);
}
