# risk_metrics.py

import numpy as np
from typing import List, Union
from numpy.typing import ArrayLike


# ===================== RISK METRICS =====================
def estimate_cvar(
    data: ArrayLike,
    sample_axis: int = 0,
    alpha: float = 0.9,
    verbose: bool = False,
) -> list:
    """
    Estimate Conditional Value at Risk (CVaR) for each array-like element in the input iterable.
    The function converts each input into a numpy array and then computes the CVaR in a more step‐by‐step manner.

    Parameters:
        data (ArrayLike): array-like objects (e.g., lists, numpy arrays, or pandas Series).
        sample_axis (int): Axis along which to compute CVaR when the input is multidimensional.
                           0 to compute CVaR for each column, 1 for each row.
                           For 1D arrays, this parameter is ignored.
        alpha (float): Confidence level for CVaR calculation (e.g., 0.9 means 90%).

    Returns:
        list: A list of numpy arrays containing the CVaR values.
              For each input:
                  - If the array is 1D, returns an array with a single CVaR value.
                  - If the array is >=2D, returns an array of CVaR values computed along the chosen axis.
    """
    cvar_list = []

    arr = np.array(data)
    if verbose == True:
        print("arr:", arr, type(arr), arr.shape)

    # If the array is 1D, compute CVaR for the entire set of samples
    if arr.ndim == 1:
        quantile = np.quantile(arr, alpha)
        # Filter out values that qualify for the CVaR calculation
        eligible = arr[arr >= quantile]
        cvar_value = eligible.mean() if eligible.size > 0 else np.nan
        cvar_list.append(np.array([cvar_value]))

    # If the array is 2D or more, compute along the specified axis
    elif arr.ndim >= 2:
        # Define a helper function to compute CVaR on a 1D array
        def compute_cvar(x, alpha):
            q = np.quantile(x, alpha)
            eligible = x[x >= q]
            return eligible.mean() if eligible.size > 0 else np.nan

        # Use np.apply_along_axis to flexibly compute CVaR along the specified axis
        cvar_array = np.apply_along_axis(compute_cvar, sample_axis, arr, alpha)
        cvar_list.append(cvar_array)
    else:
        raise ValueError(f"Unsupported array dimensions {arr.ndim}")

    cvar_array = np.array(cvar_list)
    if verbose == True:
        print("cvar_array:", cvar_array, type(cvar_array), cvar_array.shape)

    return cvar_array.squeeze(axis=0)


def estimate_var(
    data: ArrayLike,
    sample_axis: int = 0,
    alpha: float = 0.9,
    verbose: bool = False,
) -> list:
    """
    Estimate Value at Risk (VaR) for each array-like element in the input iterable.
    The function converts each input into a numpy array and then computes the VaR in a more step‐by‐step manner.

    Parameters:
        data (ArrayLike): array-like objects (e.g., lists, numpy arrays, or pandas Series).
        sample_axis (int): Axis along which to compute VaR when the input is multidimensional.
                           0 to compute VaR for each column, 1 for each row.
                           For 1D arrays, this parameter is ignored.
        alpha (float): Confidence level for VaR calculation (e.g., 0.9 means 90%).

    Returns:
        list: A list of numpy arrays containing the VaR values.
              For each input:
                  - If the array is 1D, returns an array with a single VaR value.
                  - If the array is >=2D, returns an array of VaR values computed along the chosen axis.
    """
    var_list = []

    arr = np.array(data)
    if verbose == True:
        print("arr:", arr, type(arr), arr.shape)

    # If the array is 1D, compute VaR for the entire set of samples
    if arr.ndim == 1:
        var_value = np.quantile(arr, alpha)
        var_list.append(np.array([var_value]))

    # If the array is 2D or more, compute along the specified axis
    elif arr.ndim >= 2:
        # Use np.quantile to flexibly compute VaR along the specified axis
        var_array = np.quantile(arr, alpha, axis=sample_axis)
        var_list.append(var_array)
    else:
        raise ValueError(f"Unsupported array dimensions {arr.ndim}")

    var_array = np.array(var_list)
    if verbose == True:
        print("var_array:", var_array, type(var_array), var_array.shape)

    return var_array.squeeze(axis=0)
