# em_bookkeeping.py

import pandas as pd
from typing import Set, Dict
from energy_model.em_costs import compute_cost


def init_results_dataframes(result_types: Set[str]) -> Dict[str, pd.DataFrame]:
    """
    Initialize and return a dictionary of result dataframes based on the requested types.

    Parameters:
        result_types (set): A set containing any of {"U", "cost", "time"}.
            - "U": Returns a dataframe for joint decision variables.
            - "cost": Returns a dataframe for scenario costs.
            - "time": Returns a dataframe for computation time.

    Returns:
        dict: A dictionary mapping each requested result type to its corresponding DataFrame.
    """
    results = {}

    if "U" in result_types:
        results["U"] = pd.DataFrame(
            columns=[
                "scenario",
                "calc_method",
                "alpha",
                "N_t_control",
                "time",
                "variable_index",
                "U",
            ]
        )

    if "cost" in result_types:
        results["cost"] = pd.DataFrame(
            columns=[
                "scenario",
                "calc_method",
                "alpha",
                "N_t_control",
                "cost",
            ]
        )

    if "time" in result_types:
        results["time"] = pd.DataFrame(
            columns=[
                "calc_method",
                "alpha",
                "N_t_control",
                "time",
                "n_constraints",
                "n_variables",
            ]
        )

    return results


def record_joint_results(
    U_opt,
    problem,
    scenario_U_results_joint,
    scenario_cost_results_joint,
    scenario_comp_time_results_joint,
    var_indices,
    Pe_g,
    Ph_g,
    params,
):
    """
    Record the optimization results (decision variables and cost) for each scenario.

    Parameters:
        U_opt: Optimized decision variable array with shape (N_t_prediction, n_x, N_scenarios)
        problem: The cvxpy problem that has been solved, used to extract global cost if needed.
        scenario_U_results_joint: DataFrame to record U results.
        scenario_cost_results_joint: DataFrame to record cost results.
        var_indices: Dictionary of variable indices.
        Pe_g, Ph_g: Forecast vectors for grid prices (scenario-specific).
        params: Dictionary with optimization parameters.
    """
    for s in range(params["optimization"]["N_scenarios"]):
        for t in range(params["optimization"]["N_t_prediction"]):
            for i in range(params["optimization"]["n_x"]):
                # record U results
                scenario_U_results_joint.loc[len(scenario_U_results_joint)] = [
                    s,
                    "joint",
                    params["optimization"]["alpha"],
                    params["optimization"]["N_t_control"],
                    t,
                    i,
                    U_opt[t, i, s],
                ]

        if (
            params["optimization"]["N_t_control"]
            != params["optimization"]["N_t_prediction"]
        ):
            # compute costs individually for reporting purposes
            single_U_opt = U_opt[:, :, s]
            single_cost = compute_cost(
                single_U_opt,
                var_indices,
                Pe_g,
                Ph_g,
                params,
            ).value
        else:
            # compute cost from joint optimization
            single_cost = problem.value / params["optimization"]["N_scenarios"]

        # record cost results
        scenario_cost_results_joint.loc[len(scenario_cost_results_joint), :] = [
            s,
            params["optimization"]["calc_method"],
            params["optimization"]["alpha"],
            params["optimization"]["N_t_control"],
            single_cost,
        ]

    # record computation time and problem size once per joint optimization
    total_vars = sum(v.size for v in problem.variables())

    scenario_comp_time_results_joint.loc[len(scenario_comp_time_results_joint), :] = [
        params["optimization"]["calc_method"],
        params["optimization"]["alpha"],
        params["optimization"]["N_t_control"],
        problem.solver_stats.solve_time,
        len(problem.constraints),
        total_vars,
    ]
