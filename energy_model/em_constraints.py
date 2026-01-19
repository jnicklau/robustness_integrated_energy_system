# em_constraints.py

import cvxpy as cp
import numpy as np
from typing import List
import pandas as pd

from energy_model.em_risk_metrics import estimate_cvar, estimate_var

# ===================== CONSTRAINTS FUNCTIONS =====================


def build_scenario_constraints(
    U: cp.Expression,
    E_wind: np.ndarray,
    Deu: np.ndarray,
    Def: np.ndarray,
    Dhu: np.ndarray,
    var_indices: dict,
    params: dict,
    bigM: float = None,
    z_s: cp.Variable = None,  # Binary violation indicator per scenario
    verbose: bool = False,
) -> List[cp.Constraint]:
    """
    Build the scenario constraints for the optimization problem.
    """
    if verbose:
        print("Building scenario constraints...")
        print("U shape:", U.shape, type(U))
        print("E_wind shape:", E_wind.shape, type(E_wind))
        print("Deu shape:", Deu.shape, type(Deu))
        print("Def shape:", Def.shape, type(Def))
        print("Dhu shape:", Dhu.shape, type(Dhu))

    constraints: List[cp.Constraint] = []

    wind_avail_constraints = build_wind_availability_constraints(
        U,
        Ewind=E_wind,
        var_indices=var_indices,
        verbose=verbose,
    )

    demand_satisfaction_constraints = build_demand_satisfaction_constraints(
        U,
        Deu=Deu,
        Def=Def,
        Dhu=Dhu,
        var_indices=var_indices,
        params=params,
        bigM=bigM,
        z_s=z_s,
        verbose=verbose,
    )

    # storage_dynamics_constraints = build_storage_dynamics_constraints(
    #     U,
    #     var_indices,
    #     params,
    #     N_t_prediction=params["optimization"]["N_t_prediction"],
    #     verbose=verbose,
    # )

    constraints += wind_avail_constraints
    constraints += demand_satisfaction_constraints
    # constraints += storage_dynamics_constraints
    if verbose:
        print(
            f"Total scenario constraints added by 'build_scenario_constraints': {len(constraints)}"
        )
        print("number of constraints by type:")
        print(f" - Wind availability constraints: {len(wind_avail_constraints)}")
        print(
            f" - Demand satisfaction constraints: {len(demand_satisfaction_constraints)}"
        )
        # print(f" - Storage dynamics constraints: {len(storage_dynamics_constraints)}")

    return constraints


def build_wind_availability_constraints(
    U: cp.Expression,
    Ewind: np.ndarray,
    var_indices: dict,
    verbose: bool = False,
) -> List[cp.Constraint]:
    """
    Build the wind availability constraints.
    Ensures that the total wind production does not exceed available wind energy.
    """
    e_wu = var_indices["e_wu"]
    e_wf = var_indices["e_wf"]
    e_wr = var_indices["e_wr"]
    e_wg = var_indices["e_wg"]
    constraints: List[cp.Constraint] = []

    if verbose:
        print("U shape:", U.shape, type(U))
        print("Ewind shape:", Ewind.shape, type(Ewind))

    # if any dimension is 0, return empty list
    if 0 in U.shape:
        if verbose:
            print("\tNo wind availability constraints added (zero dimension).")
        return constraints

    constraints += [
        cp.sum(
            U[:, [e_wu, e_wf, e_wr, e_wg]],
            axis=1,
        )
        <= Ewind
    ]

    if verbose:
        print(f"\tWind availability constraints added: {len(constraints)}")

    return constraints


def build_demand_satisfaction_constraints(
    U: cp.Expression,
    Deu: np.ndarray,
    Def: np.ndarray,
    Dhu: np.ndarray,
    var_indices: dict,
    params: dict,
    bigM: float = None,
    z_s: cp.Variable = None,  # Binary violation indicator per scenario
    verbose: bool = False,
) -> List[cp.Constraint]:
    """
    Build the demand satisfaction constraints.
    Can use either strict or Big-M relaxed constraints.
    """

    if verbose:
        print("U shape:", U.shape, type(U))
        print("Deu shape:", Deu.shape, type(Deu))
        print("Def shape:", Def.shape, type(Def))
        print("Dhu shape:", Dhu.shape, type(Dhu))

    constraints: List[cp.Constraint] = []

    # if any dimension is 0, return empty list
    if 0 in U.shape:
        if verbose:
            print("\tNo wind availability constraints added (zero dimension).")
        return constraints

    beta_e_d = params["battery"]["beta_e_d"]
    delta_eh = params["foundry"]["delta_eh"]
    # electricity to foundry
    e_wf = var_indices["e_wf"]
    e_gf = var_indices["e_gf"]
    e_rf = var_indices["e_rf"]
    # electricity to urban
    e_wu = var_indices["e_wu"]
    e_gu = var_indices["e_gu"]
    e_ru = var_indices["e_ru"]
    # heat to urban
    h_fu = var_indices["h_fu"]
    h_gu = var_indices["h_gu"]
    h_ru = var_indices["h_ru"]

    slack_eu = var_indices["slack_eu"]
    slack_ef = var_indices["slack_ef"]
    slack_hu = var_indices["slack_hu"]

    if bigM is not None and z_s is not None:
        # Urban electricity demand
        constraints += [
            U[:, e_wu] + beta_e_d * U[:, e_ru] + U[:, e_gu] + U[:, slack_eu]
            >= Deu - bigM * z_s
        ]
        # Foundry electricity demand
        constraints += [
            U[:, e_wf] + beta_e_d * U[:, e_rf] + U[:, e_gf] + U[:, slack_ef]
            >= Def - bigM * z_s
        ]
        # Urban heat demand
        constraints += [
            U[:, h_fu] + U[:, h_gu] + beta_e_d * U[:, h_ru] + U[:, slack_hu]
            >= Dhu - bigM * z_s
        ]
    else:
        # Strict demand satisfaction constraints
        constraints += [
            U[:, e_wu] + beta_e_d * U[:, e_ru] + U[:, e_gu] + U[:, slack_eu] >= Deu
        ]
        constraints += [
            U[:, e_wf] + beta_e_d * U[:, e_rf] + U[:, e_gf] + U[:, slack_ef] >= Def
        ]
        constraints += [U[:, h_fu] + U[:, h_gu] + U[:, h_ru] + U[:, slack_hu] >= Dhu]

    # Electricity-to-heat conversion constraint (remains with demand satisfaction)
    constraints += [
        U[:, h_fu] <= delta_eh * (U[:, e_wf] + beta_e_d * U[:, e_rf] + U[:, e_gf])
    ]

    if verbose:
        print(f"\tDemand satisfaction constraints added: {len(constraints)}")

    return constraints


def build_storage_dynamics_constraints(
    U: cp.Expression,
    var_indices: dict,
    params: dict,
    N_t_prediction: int,
    verbose: bool = False,
) -> List[cp.Constraint]:
    """
    Build the storage dynamics constraints.
    Computes the state of storage and enforces battery capacity limits.
    """
    beta_h_c = params["battery"]["beta_h_c"]
    beta_e_c = params["battery"]["beta_e_c"]

    # discharge efficiency not used here, assumed less power is received but full power is drawn from storage
    # beta_e_d = params["battery"]["beta_e_d"]
    # beta_h_d = params["battery"]["beta_h_d"]

    gamma_e_c = params["battery"]["gamma_e_c"]
    gamma_e_d = params["battery"]["gamma_e_d"]
    gamma_h_c = params["battery"]["gamma_h_c"]
    gamma_h_d = params["battery"]["gamma_h_d"]

    R_e_max = params["battery"]["R_e_max"]
    R_h_max = params["battery"]["R_h_max"]
    R_e0 = params["battery"]["R_e0"]
    R_h0 = params["battery"]["R_h0"]

    e_wr = var_indices["e_wr"]
    e_gr = var_indices["e_gr"]
    e_ru = var_indices["e_ru"]
    e_rf = var_indices["e_rf"]
    e_rg = var_indices["e_rg"]

    h_fr = var_indices["h_fr"]
    h_ru = var_indices["h_ru"]

    constraints: List[cp.Constraint] = []

    for s in range(U.shape[2]):
        # Compute incremental changes in storage
        inc_R_e = beta_e_c * (U[:, e_wr, s] + U[:, e_gr, s]) - (
            U[:, e_ru, s] + U[:, e_rf, s] + U[:, e_rg, s]
        )
        inc_R_h = beta_h_c * (U[:, h_fr, s]) - U[:, h_ru, s]
        # Lower triangular matrix for cumulative sum
        L = np.tril(np.ones((N_t_prediction, N_t_prediction)))
        # Compute state of storage over time
        state_R_e = R_e0 + L @ inc_R_e
        state_R_h = R_h0 + L @ inc_R_h

        # Enforce storage limits
        constraints += [state_R_e <= R_e_max, state_R_h <= R_h_max]

        # Electricity discharge / charge constraints
        constraints += [cp.sum(U[:, [e_ru, e_rf, e_rg], s], axis=1) <= gamma_e_d]
        constraints += [beta_e_c * (U[:, e_wr, s] + U[:, e_gr, s]) <= gamma_e_c]
        # Heat discharge / charge constraints
        constraints += [U[:, h_ru, s] <= gamma_h_d]
        constraints += [beta_h_c * U[:, h_fr, s] <= gamma_h_c]

    if verbose:
        print(f"\tStorage dynamics constraints added: {len(constraints)}")

    return constraints


def build_joint_constraint(
    U: cp.Expression,
    N_scenarios: int,
    N_t_control: int,
) -> List[cp.Constraint]:
    """
    Build the joint constraint for the integrated energy system optimization problem.
    """
    constraints: List[cp.Constraint] = []
    # Example joint constraint: all scenarios share the same control in the first N_t_control steps
    for t in range(N_t_control):
        for s in range(N_scenarios):
            constraints += [U[t, :, s] == U[t, :, 0]]
    return constraints


def build_constraints(
    U: cp.Expression,
    Ewind: pd.DataFrame,
    Deu: pd.DataFrame,
    Def: pd.DataFrame,
    Dhu: pd.DataFrame,
    var_indices: tuple,
    params: dict,
    M: float = 1e3,
    verbose: bool = False,
) -> List[cp.Constraint]:
    N_t_prediction = params["optimization"]["N_t_prediction"]
    N_t_control = params["optimization"]["N_t_control"]
    N_scenarios = params["optimization"]["N_scenarios"]
    type = params["optimization"]["calc_method"]

    constraints: List[cp.Constraint] = []

    # add positivity constraints for all decision variables
    constraints += [U >= 0]

    if type == "joint_strict_first":
        if verbose:
            print("Using joint strict first method")
        params["optimization"]["alpha"] = 1

        n_scenario_constraints = 0
        for s in range(N_scenarios):
            scenario_constraints = build_scenario_constraints(
                U[:, :, s],
                Ewind[f"scenario_{s}"].to_numpy(),
                Deu[f"scenario_{s}"].to_numpy(),
                Def[f"scenario_{s}"].to_numpy(),
                Dhu[f"scenario_{s}"].to_numpy(),
                var_indices,
                params,
                verbose=False,
            )
            n_scenario_constraints += len(scenario_constraints)
            constraints += scenario_constraints

        storage_dynamics_constraints = build_storage_dynamics_constraints(
            U,
            var_indices,
            params,
            N_t_prediction=params["optimization"]["N_t_prediction"],
            verbose=verbose,
        )
        constraints += storage_dynamics_constraints

        joint_constraints = build_joint_constraint(U, N_scenarios, N_t_control)
        constraints += joint_constraints

    elif type == "big_M":
        if verbose:
            print("Using big-M method")
        # raise NotImplementedError("Big-M relaxation not implemented")

        # Binary indicators for each scenario
        z = cp.Variable(N_scenarios, boolean=True)

        # add relaxed constraints for each scenario
        n_scenario_constraints = 0
        for s in range(N_scenarios):
            scenario_constraints = build_scenario_constraints(
                U[:, :, s],
                Ewind[f"scenario_{s}"].to_numpy(),
                Deu[f"scenario_{s}"].to_numpy(),
                Def[f"scenario_{s}"].to_numpy(),
                Dhu[f"scenario_{s}"].to_numpy(),
                var_indices,
                params,
                bigM=M,
                z_s=z[s],
            )
            n_scenario_constraints += len(scenario_constraints)
            constraints += scenario_constraints

        storage_dynamics_constraints = build_storage_dynamics_constraints(
            U,
            var_indices,
            params,
            N_t_prediction=params["optimization"]["N_t_prediction"],
            verbose=verbose,
        )
        constraints += storage_dynamics_constraints

        # Limit number of violated scenarios (<= 10%)
        alpha = params["optimization"].get("alpha")
        max_violations = int((1 - alpha) * N_scenarios)
        # z[s] = 1 if scenario s is violated,
        # 0 otherwise
        bigM_constraints = [cp.sum(z) <= max_violations]
        constraints += bigM_constraints

        # Joint constraint for first N_t_control steps
        joint_constraints = build_joint_constraint(U, N_scenarios, N_t_control)
        constraints += joint_constraints

    elif type == "cvar":
        # set up storage constraints
        storage_dynamics_constraints = build_storage_dynamics_constraints(
            U,
            var_indices,
            params,
            N_t_prediction=params["optimization"]["N_t_prediction"],
            verbose=verbose,
        )
        constraints += storage_dynamics_constraints

        # compute cvar forecasts
        cvars = estimate_cvar(
            [Ewind, Deu, Def, Dhu],
            sample_axis=2,
            alpha=params["optimization"]["alpha"],
        )
        # unpack cvars
        Ewind_cvar, Deu_cvar, Def_cvar, Dhu_cvar = (
            cvars[0],
            cvars[1],
            cvars[2],
            cvars[3],
        )

        n_scenario_constraints = 0

        if N_t_control > 0:
            if verbose:
                print(
                    "Using CVaR method with shared control for first",
                    N_t_control,
                    "steps",
                )
            # now we dont have to loop over scenarios for time up to N_t_control,
            # but only one set of constraints with cvar forecasts
            scenario_constraints = build_scenario_constraints(
                U[:N_t_control, :, 0],  # just pass one scenario, since we dont loop
                Ewind_cvar[:N_t_control],
                Deu_cvar[:N_t_control],
                Def_cvar[:N_t_control],
                Dhu_cvar[:N_t_control],
                var_indices,
                params,
                verbose=False,
            )
            n_scenario_constraints += len(scenario_constraints)
            constraints += scenario_constraints

        # however, we still need the joint constraint to enforce shared control for the first N_t_control steps
        joint_constraints = build_joint_constraint(U, N_scenarios, N_t_control)
        constraints += joint_constraints

        # for the remaining time steps, we still need to loop over scenarios
        for s in range(N_scenarios):
            scenario_constraints = build_scenario_constraints(
                U[N_t_control:, :, s],
                Ewind[f"scenario_{s}"].to_numpy()[N_t_control:],
                Deu[f"scenario_{s}"].to_numpy()[N_t_control:],
                Def[f"scenario_{s}"].to_numpy()[N_t_control:],
                Dhu[f"scenario_{s}"].to_numpy()[N_t_control:],
                var_indices,
                params,
                verbose=False,
            )
            n_scenario_constraints += len(scenario_constraints)
            constraints += scenario_constraints

        # raise NotImplementedError("CVaR method not implemented")

    elif type == "var":
        # set up storage constraints
        storage_dynamics_constraints = build_storage_dynamics_constraints(
            U,
            var_indices,
            params,
            N_t_prediction=params["optimization"]["N_t_prediction"],
            verbose=verbose,
        )
        constraints += storage_dynamics_constraints

                # compute var forecasts
        vars = estimate_var(
            [Ewind, Deu, Def, Dhu],
            sample_axis=2,
            alpha=params["optimization"]["alpha"],
        )
        # unpack vars
        Ewind_var, Deu_var, Def_var, Dhu_var = (
            vars[0],
            vars[1],
            vars[2],
            vars[3],
        )


        n_scenario_constraints = 0

        if N_t_control > 0:
            if verbose:
                print(
                    "Using CVaR method with shared control for first",
                    N_t_control,
                    "steps",
                )
            # now we dont have to loop over scenarios for time up to N_t_control,
            # but only one set of constraints with cvar forecasts
            scenario_constraints = build_scenario_constraints(
                U[:N_t_control, :, 0],  # just pass one scenario, since we dont loop
                Ewind_var[:N_t_control],
                Deu_var[:N_t_control],
                Def_var[:N_t_control],
                Dhu_var[:N_t_control],
                var_indices,
                params,
                verbose=False,
            )
            n_scenario_constraints += len(scenario_constraints)
            constraints += scenario_constraints

        # however, we still need the joint constraint to enforce shared control for the first N_t_control steps
        joint_constraints = build_joint_constraint(U, N_scenarios, N_t_control)
        constraints += joint_constraints

        # for the remaining time steps, we still need to loop over scenarios
        for s in range(N_scenarios):
            scenario_constraints = build_scenario_constraints(
                U[N_t_control:, :, s],
                Ewind[f"scenario_{s}"].to_numpy()[N_t_control:],
                Deu[f"scenario_{s}"].to_numpy()[N_t_control:],
                Def[f"scenario_{s}"].to_numpy()[N_t_control:],
                Dhu[f"scenario_{s}"].to_numpy()[N_t_control:],
                var_indices,
                params,
                verbose=False,
            )
            n_scenario_constraints += len(scenario_constraints)
            constraints += scenario_constraints

        # raise NotImplementedError("CVaR method not implemented")


        raise NotImplementedError("VaR method not implemented")
    elif type == "small_v":
        raise NotImplementedError("Small-v method not implemented")
    elif type == "sampled_chance_constraints":
        raise NotImplementedError("Sampled chance constraints not implemented")
    else:
        print("Unknown constraint type:", type)
        raise NotImplementedError("Unknown constraint type")

    if verbose:
        print(f"Total constraints added by 'build_constraints': {len(constraints)}")
        print(f" - Positivity constraints: 1")
        print(f" - Scenario-specific constraints: {n_scenario_constraints}")
        print(f" - Storage dynamics constraints: {len(storage_dynamics_constraints)}")
        if type in ["big_M", "joint_strict_first", "cvar"]:
            len_joint_constraints = len(joint_constraints) if joint_constraints else 0
            print(f" - Joint constraints: {len_joint_constraints}")
        if type == "big_M":
            len_bigM_constraints = len(bigM_constraints) if bigM_constraints else 0
            print(f" - Big-M constraints: {len_bigM_constraints}")

    return constraints
