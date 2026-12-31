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
        # The solution lies on the disk's edge and the constraint pushes with no
        # force there. The distance to it then shrinks only with the square root of
        # the solver's last barrier parameter.
        self.MaxSolError = 1.0e-3

    def problem_impl(self, con, options):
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
            SolError,
            self.MaxSolError,
            "Solution variables significantly differ from known answer",
        )

    def test_FullProblem(self):
        settings = [
            ("defaults", {}),
            (
                "classic_merit_kNone",
                {
                    "advanced.acceptance_mode": "kClassicMerit",
                    "advanced.optimize_line_search_mode": "kNone",
                },
            ),
            (
                "classic_merit_kAugmentedLagrangian",
                {
                    "advanced.acceptance_mode": "kClassicMerit",
                    "advanced.optimize_line_search_mode": "kAugmentedLagrangian",
                },
            ),
            (
                "classic_merit_kL1",
                {
                    "advanced.acceptance_mode": "kClassicMerit",
                    "advanced.optimize_line_search_mode": "kL1",
                },
            ),
        ]
        for label, options in settings:
            with self.subTest(setting=label):
                self.problem_impl(DiskCon(), options)


if __name__ == "__main__":
    unittest.main(exit=False)
