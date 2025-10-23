# em_cost.py

import numpy as np
import cvxpy as cp
from typing import Union, Dict


# ===================== COST FUNCTION =====================
def compute_cost(
    U: Union[cp.Expression, np.ndarray],
    var_indices: Dict[str, int],
    Pe_g: np.ndarray,
    Ph_g: np.ndarray,
    params: dict,
) -> Union[cp.Expression, np.ndarray]:
    """
    Compute the total cost for the integrated energy system optimization problem.

    Parameters:
        U (Union[cp.Expression, np.ndarray]): Decision variable matrix with shape (N_t_prediction, n_x).
        var_indices (Dict[str, int]): Dictionary mapping variable names to their indices.
        Pe_g (np.ndarray): Electricity grid price forecast (length N_t_prediction).
        Ph_g (np.ndarray): Heat grid price forecast (length N_t_prediction).
        params (dict): Dictionary containing various parameters.

    Returns:
        Union[cp.Expression, np.ndarray]: The computed total cost expression.
    """
    CP_eu = params["cost"]["CP_eu"]
    CP_hu = params["cost"]["CP_hu"]
    CP_ef = params["cost"]["CP_ef"]

    cost = (
        # electricity purchase from grid, minus sales to grid
        cp.sum(
            cp.multiply(
                Pe_g,
                U[:, var_indices["e_gu"]]
                + U[:, var_indices["e_gf"]]
                + U[:, var_indices["e_gr"]]
                - U[:, var_indices["e_wg"]]
                - U[:, var_indices["e_rg"]],
            )
        )
        # heat purchase from grid
        + cp.sum(cp.multiply(Ph_g, U[:, var_indices["h_gu"]]))
        # cost of unmet demand
        + CP_ef * cp.sum(U[:, var_indices["slack_ef"]])
        + CP_eu * cp.sum(U[:, var_indices["slack_eu"]])
        + CP_hu * cp.sum(U[:, var_indices["slack_hu"]])
    )
    return cost
