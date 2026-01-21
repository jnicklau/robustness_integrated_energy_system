# em_params.py

# ===================== PARAMETERS =====================


def set_params():
    # Parameters for the optimization problem
    optimization_params = {
        "N_t_prediction": 24,  # Prediction horizon (timesteps)
        "N_t_control_min": 1,  # Minimum control horizon (timesteps)
        "N_t_control_max": 1,  # Control horizon (timesteps)
        "calc_method": "cvar",  # "big_M" or "joint_strict_first", "cvar"
        "alpha_min": 0.9,  # Minimum alpha value for the range
        "n_elec_x": 10,  # electricity decision variables per timestep
        "n_heat_x": 4,  # heat decision variables per timestep
        "n_slack": 3,  # slack variables: unmet electricity, unmet heat
        "N_scenarios": 20,  # Number of scenarios to simulate

    }


    optimization_params["n_x"] = int(
        optimization_params["n_elec_x"]
        + optimization_params["n_heat_x"]
        + optimization_params["n_slack"]
    )  # Total decision variables: 9 electricity, 2 heat, 3 slack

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
        "thermal_loss_rate": 0.0,  # thermal storage loss rate per dt
        "R_e0": 150,  # Initial electricity storage level
        "R_h0": 100,  # Initial heat storage level
        "replacement_cost": 10,  # Cost per MWh throughput
        "cycle_life": 5000,  # Total cycles before replacement
        "R_e_target_soc": 0.5,  # Target state of charge at end of horizon
        "R_h_target_soc": 0.5,  # Target thermal level at end of horizon
    }

    cost_params = {
        "CP_ef": 1e3,  # Penalty cost for unmet foundry electricity demand
        "CP_eu": 1e3,  # Penalty cost for unmet urban electricity demand
        "CP_hu": 1e3,  # Penalty cost for unmet urban heat demand
        "export_price_ratio": 0.9,  # Ratio of export price to import price
        "terminal_battery_weight": 10000,  # €/kWh^2
        "terminal_thermal_weight": 10000,  # €/kWh^2
    }
    foundry_params = {
        "delta_eh": 0.8,  # Efficiency factor for electricity-to-heat conversion at the foundry
    }

    urban_params = {
        "boiler_efficiency": 0.9,  # Efficiency of the gas boiler
    }

    forecasting_params = {
        "E_wind": {"mean": 20, "std": 5},
        "D_eu": {"mean": 20, "std": 10},
        "D_f": {"mean": 40, "std": 10},
        "D_h": {"mean": 57.5, "std": 7.5},
        "P_e_g": {"mean": 40, "std": 2.5},
        "P_h_g": {"mean": 26.5, "std": 1.5},
    }
    params = {
        "optimization": optimization_params,
        "battery": battery_params,
        "cost": cost_params,
        "foundry": foundry_params,
        "forecasting": forecasting_params,
        "urban": urban_params,
    }
    return params
