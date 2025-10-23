# test_constraints.py
import numpy as np
import pandas as pd
import cvxpy as cp
from typing import List

from energy_model.em_constraints import (
    build_scenario_constraints, build_wind_availability_constraints, build_demand_satisfaction_constraints, build_storage_dynamics_constraints,
    build_joint_constraint,
)

# ===================== PARAMETERS =====================
optimization_params = {
    "N_t_prediction": 1,  # Prediction horizon (timesteps)
    "N_t_control_max": 0,  # Control horizon (timesteps)
    "calc_method": "joint_strict_first",  # "big_M" or "joint_strict_first", "cvar"
    "alpha_min": 0.8,  # Minimum alpha value for the range
    "n_elec_x": 10,  # electricity decision variables per timestep
    "n_heat_x": 4,  # heat decision variables per timestep
    "n_slack": 3,  # slack variables: unmet electricity, unmet heat
    "N_scenarios": 10,  # Number of scenarios to simulate
}
optimization_params["n_x"] = int(
    optimization_params["n_elec_x"] + optimization_params["n_heat_x"] + optimization_params["n_slack"]
)  # Total decision variables: 9 electricity, 2 heat, 2 slack


battery_params = {
    "R_e_max": 300,  # maximum electrical storage
    "R_h_max": 200,  # maximum heat storage
    "gamma_e_c": 80,  # maximum elec. charge rate
    "gamma_e_d": 70,  # maximum elec. discharge rate
    "gamma_h_c": 60,  # maximum heat charge rate
    "gamma_h_d": 50,  # maximum heat discharge rate
    "beta_e_c": 0.95,  # efficiency for elec. charge
    "beta_e_d": 0.95,  # efficiency for elec. discharge
    "beta_h_c": 0.95,  # efficiency for heat charge
    "beta_h_d": 0.95,  # efficiency for heat discharge
    "R_e0": 150,  # Initial electricity storage level
    "R_h0": 100,  # Initial heat storage level
}

cost_params = {
    "CP_ef": 1e3,  # Penalty cost for unmet foundry electricity demand
    "CP_eu": 1e3,  # Penalty cost for unmet urban electricity demand
    "CP_hu": 1e3,  # Penalty cost for unmet urban heat demand
}
foundry_params = {
    "delta_eh": 0.8,  # Efficiency factor for electricity-to-heat conversion at the foundry
}
params = {
    "optimization": optimization_params,
    "battery": battery_params,
    "cost": cost_params,
    "foundry": foundry_params,
}


# build a mock U variable and parameters for testing
def create_mock_U(N_t, N_scenarios, N_u):
    return cp.Variable((N_t, N_u, N_scenarios), name="U",)

def test_build_wind_availability_constraints():
    U_single_t = create_mock_U(
        N_t = 1,
        N_scenarios = 1,
        N_u = 17
    )
    U_single_t_single_s = U_single_t[:,:,0]  # shape (1,16)
    var_indices = {
        "e_wu": 0,  # electricity wind urban
        "e_wf": 1,  # electricity wind foundry
        "e_wr": 2,  # electricity wind to battery
        "e_wg": 13,  # electricity wind to grid
    }
    Ewind = np.array([50])  # mock wind availability for one timestep

    constraints = build_wind_availability_constraints(
        U_single_t_single_s, 
        Ewind, 
        var_indices, 
        verbose=False
        )

    assert isinstance(constraints, list), "Constraints should be a list"
    assert all(isinstance(c, cp.Constraint) for c in constraints), "All items should be cvxpy Constraints"
    assert len(constraints) == 1, "Should have one constraint for one timestep"

def test_build_demand_satisfaction_constraints():
    U_single_t = create_mock_U(
        N_t = 1,
        N_scenarios = 1,
        N_u = 17
    )
    U_single_t_single_s = U_single_t[:,:,0]  # shape (1,16)
    var_indices = {
        "e_wu": 0, # electricity wind urban
        "e_wf": 1, # electricity wind foundry
        "e_ru": 3,
        "e_rf": 4,
        "e_gu": 6,
        "e_gf": 7,
        "h_fu": 9,
        "h_gu": 10,
        "h_ru": 11,
        "slack_ef": 14,
        "slack_eu": 15,
        "slack_hu": 16,
    }

    constraints = build_demand_satisfaction_constraints(
        U_single_t_single_s,
        Deu=np.array([30]),  # mock urban electricity demand
        Def=np.array([20]),  # mock foundry electricity demand
        Dhu=np.array([10]),  # mock urban heat demand
        var_indices=var_indices,
        params=params,
        verbose=False
        )

    assert isinstance(constraints, list), "Constraints should be a list"
    assert all(isinstance(c, cp.Constraint) for c in constraints), "All items should be cvxpy Constraints"
    assert len(constraints) == 4, "Should have four constraints for one timestep"

def test_build_storage_dynamics_constraints():
    U_single_t = create_mock_U(
        N_t = 1,
        N_scenarios = 1,
        N_u = 17
    )
    var_indices = {
        "e_wr": 2,
        "e_ru": 3,
        "e_rf": 4,
        "e_rg": 5,
        "e_gr": 8,
        "h_ru": 11,
        "h_fr": 12,
        "slack_ef": 14,
        "slack_eu": 15,
        "slack_hu": 16,
    }

    constraints = build_storage_dynamics_constraints(
        U_single_t,
        var_indices=var_indices,
        params=params,
        N_t_prediction=1,
        verbose=False
    )
    assert isinstance(constraints, list), "Constraints should be a list"
    assert all(isinstance(c, cp.Constraint) for c in constraints), "All items should be cvxpy Constraints"
    assert len(constraints) == 6, "Should have six constraints for one timestep"

def test_build_scenario_constraints():
    N_scenarios = 3
    U = create_mock_U(
        N_t = 1,
        N_scenarios = N_scenarios,
        N_u = 17
    )  # shape (1,16,3)

    var_indices = {
        "e_wu": 0,  # electricity wind urban
        "e_wf": 1,  # electricity wind foundry
        "e_wr": 2,  # electricity wind to battery
        "e_ru": 3,
        "e_rf": 4,
        "e_rg": 5,
        "e_gu": 6,
        "e_gf": 7,
        "e_gr": 8,
        "h_fu": 9,
        "h_gu": 10,
        "h_ru": 11,
        "h_fr": 12,
        "e_wg": 13,  # electricity wind to grid
        "slack_ef": 14,
        "slack_eu": 15,
        "slack_hu": 16,
    }
    E_wind = np.array([50, 60])  # mock wind availability for two scenarios
    Deu = np.array([30, 40])  # mock urban electricity demand for two scenarios
    Def = np.array([20, 25])  # mock foundry electricity demand for two scenarios
    Dhu = np.array([10, 15])  # mock urban heat demand for two scenarios

    n_scenario_constraints = 0
    constraints: List[cp.Constraint] = []

    for s in range(U.shape[2]):
        print(f"Scenario {s}:")
        scen_constraints = build_scenario_constraints(
            U[:, :,s],
            E_wind=E_wind,
            Deu=Deu,
            Def=Def,
            Dhu=Dhu,
            var_indices=var_indices,
            params=params,
            bigM=1000,
            z_s=np.array([0,1]),  # mock scenario indicators
            verbose=False
        )
        constraints += scen_constraints
        n_scenario_constraints += len(scen_constraints)

    assert isinstance(constraints, list), "Constraints should be a list"
    assert all(isinstance(c, cp.Constraint) for c in constraints), "All items should be cvxpy Constraints"
    assert len(constraints) == N_scenarios * 5, "Should have five constraints for three scenarios"


def test_build_joint_constraints():
    N_scenarios = 3
    N_t = 5
    N_t_control = 3
    U = create_mock_U(
        N_t = N_t,
        N_scenarios = N_scenarios,
        N_u = 17
    )  # shape (2,17,3)

    constraints: List[cp.Constraint] = []

    joint_constraints = build_joint_constraint(
        U=U,
        N_scenarios=N_scenarios,
        N_t_control=N_t_control,
    )
    constraints += joint_constraints

    assert isinstance(constraints, list), "Constraints should be a list"
    assert all(isinstance(c, cp.Constraint) for c in constraints), "All items should be cvxpy Constraints"
    assert len(constraints) == N_scenarios * N_t_control, "Should have N_scenarios * N_t_control constraints"


# def test_