import cvxpy as cp
import numpy as np

# ===================== PARAMETERS =====================
N = 12  # Prediction horizon (timesteps)
n_e = 9  # electricity decision variables per timestep
n_h = 2  # heat decision variables per timestep
n_s = 2  # slack variables: unmet electricity, unmet heat
n_x = n_e + n_h + n_s
R_e_max = 300
R_h_max = 200
gamma_e_c, gamma_e_d = 80, 70
gamma_h_c, gamma_h_d = 60, 50
beta_e_c, beta_e_d = 0.95, 0.95
beta_h_c, beta_h_d = 0.95, 0.95
delta_eh = 0.8
CP_eu, CP_hu = 1000, 1200

R_e0 = 150
R_h0 = 100

# ===================== FORECASTS =====================
np.random.seed(0)
Ewind = 80 + 20 * np.random.rand(N)
Deu = 60 + 10 * np.random.rand(N)
Def = 40 + 10 * np.random.rand(N)
Dhu = 50 + 15 * np.random.rand(N)
Pe_g = 40 + 5 * np.random.rand(N)
Ph_g = 25 + 3 * np.random.rand(N)

# ===================== DECISION VARIABLES =====================
U = cp.Variable((N, n_x))

# Indices for readability
e_wu, e_wf, e_wr = 0, 1, 2
e_ru, e_rf, e_rg = 3, 4, 5
e_gu, e_gf, e_gr = 6, 7, 8
h_fu, h_gu = 9, 10
slack_e, slack_h = 11, 12

# ===================== COST FUNCTION =====================
cost = 0
for k in range(N):
    cost += Pe_g[k] * (U[k, e_gu] + U[k, e_gf] + U[k, e_gr])
    cost -= Pe_g[k] * beta_e_d * U[k, e_rg]  # revenue from grid sell
    cost += Ph_g[k] * U[k, h_gu]
    cost += CP_eu * U[k, slack_e] + CP_hu * U[k, slack_h]

# ===================== CONSTRAINTS =====================
constraints = []

# Bounds
constraints += [U >= 0]

# Wind availability: e_wu + e_wf + e_wr <= Ewind
for k in range(N):
    constraints += [U[k, e_wu] + U[k, e_wf] + U[k, e_wr] <= Ewind[k]]

# Elec discharge limit: e_ru + e_rf + e_rg <= gamma_e_d
for k in range(N):
    constraints += [U[k, e_ru] + U[k, e_rf] + U[k, e_rg] <= gamma_e_d]

# Elec charge limit: beta_e_c*(e_wr + e_gr) <= gamma_e_c
for k in range(N):
    constraints += [beta_e_c * (U[k, e_wr] + U[k, e_gr]) <= gamma_e_c]

# Heat charge/discharge limits (simplified, assuming only h_fu + h_gu)
for k in range(N):
    constraints += [U[k, h_fu] + U[k, h_gu] <= gamma_h_d]  # example

# Demand satisfaction with slack
for k in range(N):
    constraints += [
        U[k, e_wu] + beta_e_d * U[k, e_ru] + U[k, e_gu] + U[k, slack_e] >= Deu[k]
    ]  # urban electricity
    constraints += [
        U[k, e_wf] + beta_e_d * U[k, e_rf] + U[k, e_gf] >= Def[k]
    ]  # foundry electricity (hard)
    constraints += [U[k, h_fu] + U[k, h_gu] + U[k, slack_h] >= Dhu[k]]  # urban heat

# Electricity-to-heat conversion at foundry: h_fu <= delta_eh*(e_wf + beta_e_d*e_rf + e_gf)
for k in range(N):
    constraints += [
        U[k, h_fu] <= delta_eh * (U[k, e_wf] + beta_e_d * U[k, e_rf] + U[k, e_gf])
    ]

# ===================== STORAGE DYNAMICS =====================
# cumulative storage constraints
R_e = R_e0
R_h = R_h0
for k in range(N):
    R_e += beta_e_c * (U[k, e_wr] + U[k, e_gr]) - (U[k, e_ru] + U[k, e_rf] + U[k, e_rg])
    R_h += beta_h_c * 0 - U[k, h_fu]  # simple example, add heat storage vars if needed
    constraints += [R_e <= R_e_max]
    constraints += [R_h <= R_h_max]

# ===================== SOLVE =====================
problem = cp.Problem(cp.Minimize(cost), constraints)
problem.solve(solver=cp.ECOS, verbose=True)

if problem.status not in ["infeasible", "unbounded"]:
    print("Optimal first-step decision:")
    print(U.value[0, :])
    print("Total predicted cost:", problem.value)
else:
    print("Problem infeasible!")
