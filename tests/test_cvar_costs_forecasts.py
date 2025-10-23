import numpy as np
import pandas as pd


from energy_model.em_risk_metrics import (
    estimate_cvar, 
    estimate_var,
)
from energy_model.integrated_energy_system_optimization import (
    create_normal_forecast_distributions, 
    compute_cost, 
    )

def test_forecast_creation():
    n_timesteps = 10
    mean = np.linspace(50, 100, n_timesteps)
    std_dev = np.linspace(5, 15, n_timesteps)

    forecasts = create_normal_forecast_distributions(mean, std_dev)

    # Assertions
    assert isinstance(forecasts, list), "Forecasts should be a list"
    assert len(forecasts) == mean.shape[0], "Forecast length mismatch"



def test_cvar_calculation():
    n_samples = 3
    n_axis = 5
    
    # Generate random data of 1, 2 and 3 dimensions
    data_1d = np.random.randn(n_samples)
    data_2d = np.random.randn(n_samples, n_axis)
    data_3d = np.random.randn(n_samples, n_axis, n_axis)

    # CVaR level
    cvar_1d = estimate_cvar(data_1d, alpha=0.95)
    cvar_2d = estimate_cvar(data_2d, alpha=0.95)
    cvar_3d = estimate_cvar(data_3d, alpha=0.95)

    expected_shape_2d = (n_axis,)
    # Assertion of shape
    print(cvar_2d, type(cvar_2d))
    print("cvar_2d.shape:", cvar_2d.shape, type(cvar_2d.shape))
    print("expected:", (n_axis,), type((n_axis,)))

    assert cvar_1d.shape == (1,)  # expect a single value
    assert cvar_2d.shape == (n_axis, ), "expect a one dimensional array"
    assert cvar_3d.shape == (n_axis, n_axis), "expect a two dimensional array"

    # now test for a list and a dataframe input
    data_list = data_2d.tolist()
    data_df = pd.DataFrame(data_2d, columns=[f'col_{i}' for i in range(n_axis)])
    cvar_list = estimate_cvar(data_list, alpha=0.95)
    cvar_df = estimate_cvar(data_df, alpha=0.95)

    # assert that returned type is numpy array
    assert isinstance(cvar_list, np.ndarray)
    assert cvar_list.shape == (n_axis,)  # expect a one dimensional array
    assert isinstance(cvar_df, np.ndarray)
    assert cvar_df.shape == (n_axis,)  # expect a one dimensional array


def test_cvar_value():
    # assume samples are [1, 2, 3, 4, 5,...,100]
    samples = np.linspace(1, 100, 100)
    # for alpha=0.95, the worst 5% are [96, 97, 98, 99, 100]
    # so CVaR should be the mean of these = 98
    cvar = estimate_cvar(samples, alpha=0.95)
    print("Computed CVaR:", cvar)
    assert cvar.shape == (1,), "CVaR should return a single value"
    assert np.isclose(cvar, 98), f"Expected CVaR of 98, got {cvar}"


def test_var_value():
    samples_10 = np.linspace(0, 9, 10)
    # assume samples are [1, 2, 3, 4, 5,...,100]
    samples_1000 = np.linspace(1, 1000, 1000)
    # for alpha=0.95, the VaR is the 95th percentile = 95
    var_1000_95 = estimate_var(samples_1000, alpha=0.95)
    var_10_95 = estimate_var(samples_10, alpha=0.95)
    var_10_50 = estimate_var(samples_10, alpha=0.5)
    print("Computed VaR for 10 samples:", var_10_95)
    print("Computed VaR:", var_1000_95)
    assert np.isclose(var_1000_95, 950.05), f"Expected VaR of 950, got {var_1000_95}"
    assert var_1000_95 == np.percentile(samples_1000, 95), "VaR calculation mismatch"
    assert var_10_95 == np.percentile(samples_10, 95), "VaR calculation mismatch for small sample"
    assert np.isclose(var_10_95, 8.55), f"Expected VaR of 8.55, got {var_10_95}"
    assert var_10_50 == np.percentile(samples_10, 50), "VaR calculation mismatch for small sample"
    assert np.isclose(var_10_50, 4.5), f"Expected VaR of 4.5, got {var_10_50}"

def test_cost_function():
    params = {
        "cost": {
            "CP_eu": 10,  # Cost of electricity from grid
            "CP_hu": 1e2,  # Cost of heat from grid
            "CP_ef": 1e3,  # Penalty cost for unmet foundry electricity demand
        },
    }
    n_times = 3
    n_vars = 17  # Total number of decision variables per timestep
    U = np.ones((3, n_vars))  # Example control inputs
    Pe_g = np.array([1, 1, 1])  # Electricity prices
    Ph_g = np.array([1,1,1])  # Heat prices
    var_indices = {
        "e_wu": 0,
        "e_wf": 1,
        "e_wr": 2,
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
        "e_wg": 13,
        "slack_ef": 14,
        "slack_eu": 15,
        "slack_hu": 16,
    }
    cost = compute_cost(U, var_indices, Pe_g, Ph_g, params)
    print("Computed cost:", cost)
    assert cost is not None, "Cost computation failed"
    assert cost.value == 3336, "Unexpected cost value"

