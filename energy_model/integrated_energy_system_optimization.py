import sys
import os
import pdb
import mlflow
# Add the parent directory to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import cvxpy as cp
from pyroapi import distributions
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings

from energy_model.em_constraints import (
    build_constraints,
)
from energy_model.em_forecasts import (
    create_normal_forecast_distributions,
    get_forecast_df,
)
from energy_model.em_costs import compute_cost
from energy_model.em_bookkeeping import init_results_dataframes, record_joint_results
from energy_model.em_params import set_params
from energy_model.em_solving import solve_problem
from energy_model.em_problem_init import init_variables

warnings.simplefilter(action="ignore", category=FutureWarning)

# ===============================================
# MLflow Configuration
USE_MLFLOW = False 

# ===============================================

if __name__ == "__main__":
    # Initialize MLflow if enabled
    
    if USE_MLFLOW:
        try:
            mlflow.set_tracking_uri("http://127.0.0.1:5000")
            # in cmd "mlflow ui --workers 1"
            mlflow.set_experiment("Energy_System_Optimization")
            print("✓ MLflow tracking enabled")
        except Exception as e:
            print(f"⚠ MLflow not available (continuing without tracking): {e}")
            USE_MLFLOW = False
    else:
        print("MLflow tracking disabled by USE_MLFLOW flag")

    tic = time.time()

    # ===================== PARAMETERS =====================
    params = set_params()
    # print(params)

    forecasting_params = {
        "E_wind": {"mean": 20, "std": 5},
        "D_eu": {"mean": 6, "std": 10},
        "D_f": {"mean": 40, "std": 10},
        "D_h": {"mean": 57.5, "std": 7.5},
        "P_e_g": {"mean": 42.5, "std": 2.5},
        "P_h_g": {"mean": 26.5, "std": 1.5},
    }

    params["forecasting"] = forecasting_params

    distributions = create_normal_forecast_distributions(
        mus=pd.DataFrame(data=params["forecasting"]).loc["mean"],
        sigmas=pd.DataFrame(data=params["forecasting"]).loc["std"],
    )
    # Sample N_t_prediction values from each distribution to form the forecasts
    E_wind, D_eu, D_f, D_h, P_e_g, P_h_g = get_forecast_df(
        distributions, params
        )

    # ============== Bookkeeping setup =========
    my_n_t_control_max = min(
        params["optimization"]["N_t_control_max"],
        params["optimization"]["N_t_prediction"],
    )
    my_n_t_control_min = min(
        params["optimization"]["N_t_control_min"],
        params["optimization"]["N_t_prediction"],
    )

    n_total_configs = (my_n_t_control_max + 1 - my_n_t_control_min) * params[
        "optimization"
    ]["N_scenarios"]

    solve_problem_counter = 0

    # Example of using the function to create all three dataframes:
    results_dfs = init_results_dataframes({"U", "cost", "time"})
    scenario_U_results_joint = results_dfs.get("U")
    scenario_cost_results_joint = results_dfs.get("cost")
    scenario_comp_time_results_joint = results_dfs.get("time")

    # Create an alpha range from 1 down to alpha_min in steps of 0.05
    alpha_range = []
    a = params["optimization"].get("alpha_max", 1.0)
    while a >= params["optimization"]["alpha_min"]:
        alpha_range.append(round(a, 2))
        a -= 0.1
    if params["optimization"]["calc_method"] == "joint_strict_first":
        alpha_range = [1.0]
        print("alpha_range:", alpha_range)

    # breakpoint()  # Modern way, easier to type

    # ===================== JOINT OPTIMIZATION =====================
    for n_t in range(my_n_t_control_min, my_n_t_control_max + 1):
        for al in alpha_range:
            params["optimization"]["N_t_control"] = n_t
            params["optimization"]["alpha"] = al
            with mlflow.start_run(run_name=f"alpha_{al}_N_scen_{params['optimization']['N_scenarios']}_N_t_c_{n_t}_N_t_p_{params['optimization']['N_t_prediction']}"):

                # Log parameters
                if USE_MLFLOW:
                    mlflow.log_param("alpha", al)
                    mlflow.log_param("n_scenarios", params['optimization']['N_scenarios'])
                    mlflow.log_param("n_forecast_horizon", params['optimization']['N_t_prediction'])
                    mlflow.log_param("n_shared_steps", params['optimization']['N_t_control'])
                    mlflow.log_param("calculation_method", params['optimization']['calc_method'])
                print(
                    f"\n-----Joint opt with {params['optimization']['calc_method']}: "
                    f"{params['optimization']['alpha']} security, "
                    f"{params['optimization']['N_scenarios']} scenarios, "
                    f"{params['optimization']['N_t_prediction']} timesteps, first "
                    f"{params['optimization']['N_t_control']} steps shared."
                )

                # set up a single joint U
                U_joint, var_indices = init_variables(params)

                constraints = []
                joint_cost = 0
                for s in range(params["optimization"]["N_scenarios"]):
                    # Sample N_t_prediction values from each distribution to form the forecasts
                    Pe_g, Ph_g = (
                        P_e_g[f"scenario_{s}"],
                        P_h_g[f"scenario_{s}"],
                    )

                    # Compute cost
                    cost = compute_cost(
                        U_joint[:, :, s],
                        var_indices,
                        Pe_g,
                        Ph_g,
                        params,
                    )
                    joint_cost += cp.sum(cost)

                constraints = build_constraints(
                    U_joint,
                    E_wind,
                    D_eu,
                    D_f,
                    D_h,
                    var_indices,
                    params,
                    verbose=False,
                )

                solve_problem_counter += 1
                U_opt, problem = solve_problem(U_joint, constraints, joint_cost)

                # Log results/metrics
                if USE_MLFLOW:
                    mlflow.log_metric("optimal_cost", problem.value)
                    mlflow.log_metric("solve_time", problem.solver_stats.solve_time)
                    mlflow.log_metric("num_constraints", len(constraints))
                    mlflow.log_metric("num_variables", U_joint.size)
                    # # Log optimal decision variables as artifacts
                    # if U_opt is not None:
                    #     np.save("U_optimal.npy", U_opt)
                    #     mlflow.log_artifact("U_optimal.npy")
                    # print(f"MLflow run logged with ID: {mlflow.active_run().info.run_id}")


                record_joint_results(
                    U_opt,
                    problem,
                    scenario_U_results_joint,
                    scenario_cost_results_joint,
                    scenario_comp_time_results_joint,
                    var_indices,
                    Pe_g,
                    Ph_g,
                    params,
                )

                print("-----Joint optimization complete-----")

    print("\nAll optimizations complete")
    print(scenario_cost_results_joint)
    print(scenario_comp_time_results_joint)
    toc = time.time()
    print(f"Total script time: {toc - tic:.2f} seconds")

    # ============== Plotting with seaborn  =========

    sns.catplot(
        data=scenario_cost_results_joint,
        x="N_t_control",
        y="cost",
        hue="alpha",
        kind="violin",
        # inner="quartile",
        inner="point",
        palette="pastel",
    )

    ax = plt.gca()
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    plt.grid()
    plt.xticks(rotation=45)
    plt.show()
