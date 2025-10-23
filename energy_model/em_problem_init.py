# em_problem_init.py
import cvxpy as cp

# ===================== DECISION VARIABLES =====================
def init_variables(params: dict) -> tuple:
    N_t_prediction = params["optimization"]["N_t_prediction"]
    n_x = params["optimization"]["n_x"]
    N_scenarios = params["optimization"]["N_scenarios"]
    U = cp.Variable((N_t_prediction, n_x, N_scenarios), name="U")

    # Indices for readability
    var_idx = {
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

    return U, var_idx


