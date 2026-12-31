import random as rand
import time
import unittest

import _tychopy as ast
import matplotlib.pyplot as plt
import numpy as np

vf = ast.vector_functions
oc = ast.optimal_control
Args = vf.Arguments
solvs = ast.solvers


def RosenBrockObj(xy=Args(2)):
    x = xy[0]
    y = xy[1]
    return (1 - x) ** 2 + 100 * (y - x**2) ** 2


def DiskCon():
    return Args(2).squared_norm() - 2.0


class test_RosenBrock(unittest.TestCase):
    @classmethod
    def setUpClass(self):
        self.InitPoint = np.array([-1, -1])
        self.KnownSol = np.array([1, 1])
        self.MaximumIters = 25

    def problem_impl(self, con, options, error_limit):
        Ipoint = [-1, -1]

        prob = solvs.OptimizationProblem()
        prob.set_vars(Ipoint)
        prob.add_objective(RosenBrockObj(), [0, 1])
        prob.add_inequal_con(con, [0, 1])
        ipm = solvs.IpmSolver({"common.verbosity": "kSilent", **options})
        Result = prob.solve(ipm)
        Fpoint = prob.return_vars()

        SolError = np.linalg.norm(Fpoint - self.KnownSol)

        self.assertEqual(
            Result.status,
            ast.solvers.SolveStatus.kOptimal,
            "Problem did not converge",
        )

        self.assertLess(
            Result.iterations(),
            self.MaximumIters,
            "Optimizer iterations exceeded expected maximum",
        )

        self.assertLess(
            SolError,
            error_limit,
            "Solution variables significantly differ from known answer",
        )

    def test_FullProblem(self):
        # The solution lies on the disk's edge and the constraint pushes with no
        # force there. The distance to it then shrinks only with the square root of
        # the last barrier parameter, which the default search leaves near 1e-7.
        settings = [
            ("defaults", {}, 1.0e-3),
            (
                "classic_merit_kNone",
                {
                    "advanced.acceptance_mode": "kClassicMerit",
                    "advanced.optimize_line_search_mode": "kNone",
                },
                1.0e-5,
            ),
            (
                "classic_merit_kAugmentedLagrangian",
                {
                    "advanced.acceptance_mode": "kClassicMerit",
                    "advanced.optimize_line_search_mode": "kAugmentedLagrangian",
                },
                1.0e-5,
            ),
            (
                "classic_merit_kL1",
                {
                    "advanced.acceptance_mode": "kClassicMerit",
                    "advanced.optimize_line_search_mode": "kL1",
                },
                1.0e-5,
            ),
        ]
        for label, options, error_limit in settings:
            with self.subTest(setting=label):
                self.problem_impl(DiskCon(), options, error_limit)


if __name__ == "__main__":
    unittest.main(exit=False)
