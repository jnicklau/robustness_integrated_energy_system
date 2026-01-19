# em_forecasts.py
import numpy as np
import pandas as pd
from typing import List
from scipy.stats import norm
from scipy.stats._distn_infrastructure import rv_frozen
from statsmodels.tsa.arima.model import ARIMA
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
from hmmlearn.hmm import GaussianHMM



# ===================== FORECASTS =====================
np.random.seed(0)


def create_normal_forecast_distributions(
    mus, sigmas
) -> List[rv_frozen]:
    """
    Create forecast distributions for the integrated energy system parameters.
    The inputs mus and sigmas can be provided as:
      - List[float]: both mus and sigmas must be lists of equal length.
      - Dict: both mus and sigmas must be dicts with the same keys. The distributions
              will be created in sorted key order.
      - pandas.Series:
      - numpy.ndarray: both mus and sigmas must be arrays of the same shape.
        In this case, the sigmas parameter is ignored.
    """

    distributions = []

    # Check if both are lists.
    if isinstance(mus, list) and isinstance(sigmas, list):
        if len(mus) != len(sigmas):
            raise ValueError("mus and sigmas lists must have the same length.")
        for mu, sigma in zip(mus, sigmas):
            distributions.append(norm(loc=mu, scale=sigma))
    # Check if both are dictionaries.
    elif isinstance(mus, dict) and isinstance(sigmas, dict):
        common_keys = set(mus.keys()).intersection(set(sigmas.keys()))
        if common_keys != set(mus.keys()) or common_keys != set(sigmas.keys()):
            raise ValueError("mus and sigmas dicts must have the same keys.")
        for key in sorted(common_keys):
            distributions.append(norm(loc=mus[key], scale=sigmas[key]))
    # Check if both are np.ndarray
    elif isinstance(mus, np.ndarray) and isinstance(sigmas, np.ndarray):
        if mus.shape != sigmas.shape:
            raise ValueError("mus and sigmas arrays must have the same shape.")
        for mu, sigma in zip(mus.flatten(), sigmas.flatten()):
            distributions.append(norm(loc=mu, scale=sigma))
    elif isinstance(mus, pd.Series) and isinstance(mus, pd.Series):
        if mus.shape != sigmas.shape:
            raise ValueError("mus and sigmas Series must have the same shape.")
        for mu, sigma in zip(mus.values.flatten(), sigmas.values.flatten()):
            distributions.append(norm(loc=mu, scale=sigma))

    else:
        raise TypeError(
            "mus and sigmas must both be lists, both be dicts, or (a single) pandas.DataFrame."
        )

    return distributions

def create_beta_forecast_distributions(
    alpha, beta
) -> List[rv_frozen]:
    """
    Create a list of beta distributions given alpha and beta parameters.
    """
    distributions = []
    if isinstance(alpha, list) and isinstance(beta, list):
        if len(alpha) != len(beta):
            raise ValueError("alpha and beta lists must have the same length.")
        for a, b in zip(alpha, beta):
            distributions.append(beta(a, b))
    elif isinstance(alpha, dict) and isinstance(beta, dict):
        common_keys = set(alpha.keys()).intersection(set(beta.keys()))
        if common_keys != set(alpha.keys()) or common_keys != set(beta.keys()):
            raise ValueError("alpha and beta dicts must have the same keys.")
        for key in sorted(common_keys):
            distributions.append(beta(alpha[key], beta[key]))
    elif isinstance(alpha, np.ndarray) and isinstance(beta, np.ndarray):
        if alpha.shape != beta.shape:
            raise ValueError("alpha and beta arrays must have the same shape.")
        for a, b in zip(alpha.flatten(), beta.flatten()):
            distributions.append(beta(a, b))
    elif isinstance(alpha, pd.Series) and isinstance(beta, pd.Series):
        if alpha.shape != beta.shape:
            raise ValueError("alpha and beta Series must have the same shape.")
        for a, b in zip(alpha.values.flatten(), beta.values.flatten()):
            distributions.append(beta(a, b))
    else:
        raise TypeError(
            "alpha and beta must both be lists, both be dicts, or (a single) pandas.DataFrame."
        )

    return distributions

def get_forecast_df(
    distributions: List[rv_frozen],
    params: dict,
) -> List[pd.DataFrame]:
    """
    Generate forecast DataFrames from the given distributions.
    """
    forecast_dfs = []
    for dist in distributions:
        df = pd.DataFrame(
            columns=[
                f"scenario_{i}" for i in range(params["optimization"]["N_scenarios"])
            ],
            index=pd.Index(
                range(params["optimization"]["N_t_prediction"]), name="time"
            ),
        )
        # Sample N_t_prediction values from each distribution to form the forecasts
        for s in range(params["optimization"]["N_scenarios"]):
            samples = dist.rvs(size=(params["optimization"]["N_t_prediction"],))
            df[f"scenario_{s}"] = samples
        forecast_dfs.append(df)
    return forecast_dfs

def generate_dummy_timeseries(N_t: int, name: str) -> pd.Series:
    """
    Generate a dummy time series for testing purposes.
    """
    n_hour_day = 24
    n_hour = N_t % n_hour_day
    n_day = N_t // n_hour_day
    noise = np.random.normal(0, 0.2, N_t)
    true_periodic = np.sin(2 * np.pi * np.arange(N_t) / n_hour_day) + 0.5 * np.sin(
        2 * np.pi * np.arange(N_t) / (n_hour_day / 2)
    ) + 0.2 * np.sin(2 * np.pi * np.arange(N_t) / (n_hour_day / 4))
    data = true_periodic + noise
    return pd.Series(data, name=name)

def create_dummy_ts_normal_forecast_distributions(
    N_t: int, 
    N_vars: int = 1,
    sigma =1.0,
    name: str = "test"
) -> List[List[rv_frozen]]:
    """
    Create normal forecast distributions from dummy time series.

    Returns: List of List of rv_frozen distributions, one list per variable.
        access the i-th variable at time t as distributions_all[i][t]
    """
    distributions_all = []
    for i in range(N_vars):
        mus=  generate_dummy_timeseries(N_t, f"{name}_{i}")
        sigmas = pd.Series(sigma, index=mus.index, name=f"sigma_{i}")
        distributions = create_normal_forecast_distributions(mus=mus, sigmas=sigmas)
        distributions_all.append(distributions)
    return distributions

def create_AR_ts(
        order: int = 1,
        corr_value_max: float = 0.8,
        n:int = 100,
        ) -> pd.Series:
    x = np.zeros(n)
    for t in range(1, n):
        for p in range(1, order + 1):
            if t - p >= 0:
                x[t] += np.random.uniform(0, corr_value_max) * x[t - p]
        x[t] += np.random.normal(0, 1)
    print(f"Created AR time series of order {order} with max correlation value {corr_value_max}")
    print(x)
    return pd.Series(x, name="AR_ts")

if __name__ == "__main__":
    print("hoi")
    order = 5
    ts_ar = create_AR_ts(order=order, corr_value_max=0.9,n=20)
    ts_ar.plot(title=f"AR({order}) time series")
    plt.show()