"""
Cost functions adapted for CasADi MPC
Based on em_costs.py but using CasADi symbolic expressions
"""
import casadi as ca
from em_params import set_params


def build_stage_cost_casadi(u, x, forecasts, params: dict, time_idx: int):
    """
    Stage cost for MPC (single timestep)
    Matches your actual variable structure from em_problem_init.py
    
    Args:
        u: Control vector [14x1] matching var_idx structure
        x: State vector [2x1] - [battery_level, thermal_level]
        forecasts: Dict with forecasts/disturbances for this timestep:
            - 'E_wind': Wind generation available
            - 'D_eu': Urban electricity demand  
            - 'D_f': Foundry electricity demand
            - 'D_h': Urban heat demand
            - 'price': Electricity price
        params: System parameters
        time_idx: Time index
    
    Returns:
        cost: Scalar cost for this timestep
    """
    # Unpack controls (matching your var_idx)
    e_wu = u[0]    # electricity: wind to urban
    e_wf = u[1]    # electricity: wind to foundry  
    e_wr = u[2]    # electricity: wind to battery (charge)
    e_ru = u[3]    # electricity: battery to urban (discharge)
    e_rf = u[4]    # electricity: battery to foundry (discharge)
    e_rg = u[5]    # electricity: battery to grid (discharge/export)
    e_gu = u[6]    # electricity: grid to urban (import)
    e_gf = u[7]    # electricity: grid to foundry (import)
    e_gr = u[8]    # electricity: grid to battery (import + charge)
    h_fu = u[9]    # heat: foundry waste heat to urban
    h_gu = u[10]   # heat: gas boiler to urban
    h_ru = u[11]   # heat: thermal storage to urban (discharge)
    h_fr = u[12]   # heat: foundry waste heat to thermal storage (charge)
    e_wg = u[13]   # electricity: wind to grid (export)
    
    # Unpack states (only 2 states - no hydrogen!)
    battery_level = x[0]  # Absolute energy in kWh
    thermal_level = x[1]  # Absolute energy in kWh
    
    # Get prices from forecasts or use means from params
    elec_price = forecasts.get('P_e_g', params['forecasting']['P_e_g']['mean'])
    gas_price = forecasts.get('P_h_g', params['forecasting']['P_h_g']['mean'])
    
    # === Electricity Costs ===
    # Grid imports (positive cost)
    grid_import_cost = elec_price * (e_gu + e_gf + e_gr)
    
    # Grid exports (revenue - negative cost)
    # Assume export price might be lower than import price (typical feed-in tariff)
    export_price_ratio = params["cost"]["export_price_ratio"]  # 100% of import price
    grid_export_revenue = export_price_ratio * elec_price * (e_rg + e_wg)
    
    electricity_cost = grid_import_cost 
    
    # === Gas Costs ===
    # Gas for boiler (h_gu)
    gas_cost = gas_price * h_gu / params['urban']['boiler_efficiency']
    
    # === Battery Degradation Cost ===
    # Based on charge/discharge throughput
    battery_charge_power = e_wr + e_gr  # Total charging
    battery_discharge_power = e_ru + e_rf + e_rg  # Total discharging
    battery_throughput = battery_charge_power + battery_discharge_power
    
    # Convert to cycles (full cycle = 2 * capacity throughput)
    battery_cycles = battery_throughput / (2 * params["battery"]["R_e_max"])
    battery_deg_cost = (
        params["battery"]["replacement_cost"] * battery_cycles /
        params["battery"]["cycle_life"]
    )

    # === Penalty Terms for Unmet Demand (using your defined penalty costs) ===
    # Urban electricity demand shortage
    urban_elec_supply = e_wu + e_gu + e_ru
    urban_elec_shortage = ca.fmax(0, forecasts['D_eu'] - urban_elec_supply)
    urban_elec_penalty = params['cost']['CP_eu'] * urban_elec_shortage**2
    
    # Foundry electricity demand shortage  
    foundry_elec_supply = e_wf + e_gf + e_rf
    foundry_elec_shortage = ca.fmax(0, forecasts.get('D_f', 0) - foundry_elec_supply)
    foundry_elec_penalty = params['cost']['CP_ef'] * foundry_elec_shortage**2
    
    # Urban heat demand shortage
    urban_heat_supply = h_fu + h_gu + h_ru
    urban_heat_shortage = ca.fmax(0, forecasts.get('D_h', 0) - urban_heat_supply)
    urban_heat_penalty = params['cost']['CP_hu'] * urban_heat_shortage**2
    
    # === Carbon Cost (Optional) ===
    
    # === Total Stage Cost ===
    total_cost = (
        electricity_cost -
        grid_export_revenue +
        gas_cost +
        battery_deg_cost +
        urban_elec_penalty +
        foundry_elec_penalty +
        urban_heat_penalty 
    )
    
    return total_cost


def build_terminal_cost_casadi(x, params: dict):
    """
    Terminal cost for MPC (final state penalty)
    
    Args:
        x: Terminal state [2x1] - [battery_soc, thermal_level]
        params: System parameters from set_params()
    
    Returns:
        terminal_cost: Scalar
    """
    battery_level = x[0]  # Absolute energy in kWh
    thermal_level = x[1]  # Absolute energy in kWh
    
    # Target states (prefer to end with reasonable reserves)
    battery_target = params['battery']['R_e_target_soc'] * params['battery']['R_e_max']
    thermal_target = params['battery']['R_h_target_soc'] * params['battery']['R_h_max']

    # Penalty weights for terminal state deviation
    # This leads to smoother control actions, avoiding depletion at horizon end.
    terminal_battery_weight = params['cost']['terminal_battery_weight']     # €/kWh^2
    terminal_thermal_weight = params['cost']['terminal_thermal_weight']     # €/kWh^2
    
    # Quadratic penalty for deviation from targets
    terminal_cost = (
        terminal_battery_weight * (battery_level - battery_target)**2 +
        terminal_thermal_weight * (thermal_level - thermal_target)**2
    )

    return terminal_cost


def build_scenario_cost_casadi(
        U, 
        X, 
        forecasts: dict, 
        params: dict, 
        N:int
        ) -> ca.SX:
    """
    Build total cost over horizon for one scenario
    
    Args:
        U: Control trajectory [14 x N]
        X: State trajectory [2 x (N+1)]
        forecasts: Forecast data for this scenario with keys:
            - 'E_wind': Wind generation
            - 'D_eu': Urban electricity demand
            - 'D_f': Foundry electricity demand  
            - 'D_h': Urban heat demand
            - 'P_e_g': Electricity price
            - 'P_h_g': Gas price
        params: System parameters from set_params()
        N: Horizon length
    
    Returns:
        total_cost: Sum of stage costs + terminal cost
    """
    cost = 0
    
    for k in range(N):
        # Get forecasts at time k
        forecasts_k = {
            'E_wind': forecasts['E_wind'][k],
            'D_eu': forecasts['D_eu'][k],
            'D_f': forecasts['D_f'][k],
            'D_h': forecasts['D_h'][k],
            'P_e_g': forecasts['P_e_g'][k],
            'P_h_g': forecasts['P_h_g'][k]
        }
        
        # Stage cost
        cost += build_stage_cost_casadi(U[:, k], X[:, k], forecasts_k, params, k)
    
    # Terminal cost
    cost += build_terminal_cost_casadi(X[:, -1], params)
    
    return cost

if __name__ == "__main__":
    # Simple test case
    params = set_params()
    N = 5  # Horizon length
    
    # Define symbolic variables for control and state trajectories
    U = ca.SX.sym('U', 14, N)
    X = ca.SX.sym('X', 2, N+1)
    
    # Dummy forecasts using parameter means
    forecasts = {
        'E_wind': [params['forecasting']['E_wind']['mean']] * N,
        'D_eu': [params['forecasting']['D_eu']['mean']] * N,
        'D_f': [params['forecasting']['D_f']['mean']] * N,
        'D_h': [params['forecasting']['D_h']['mean']] * N,
        'P_e_g': [params['forecasting']['P_e_g']['mean']] * N,
        'P_h_g': [params['forecasting']['P_h_g']['mean']] * N
    }
    
    try:
        total_cost = build_scenario_cost_casadi(U, X, forecasts, params, N)
        print("✓ Cost function test passed!")
        print("Total cost symbolic expression created successfully")
        print(f"Parameters loaded: {list(params.keys())}")
    except Exception as e:
        print(f"✗ Cost function test failed: {e}")