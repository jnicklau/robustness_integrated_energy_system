# em_solving.py
import cvxpy as cp
from typing import List

# ===================== SOLVE =====================
def solve_problem(
    U: cp.Expression,
    constraints: List[cp.Constraint],
    cost: cp.Expression,
    my_verbose: bool = True,
):
    problem = cp.Problem(cp.Minimize(cost), constraints)
    problem.solve(
        # solver=cp.ECOS,
        solver=cp.ECOS_BB,
        verbose=False,
    )

    if my_verbose:
        if problem.status not in ["infeasible", "unbounded"]:
            print("Optimal decision found")
        else:
            print("Problem infeasible or unbounded!")
    return U.value, problem