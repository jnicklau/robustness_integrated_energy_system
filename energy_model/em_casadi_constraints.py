"""
Constraints for CasADi MPC
Adapted from em_constraints.py to work with CasADi symbolic expressions
"""
import casadi as ca
import numpy as np
from em_params import set_params


def add_wind_availability_constraints(opti, u, E_wind_forecast, time_idx, verbose=True):
    """
    Wind availability constraint: total wind usage <= available wind
    Matches build_wind_availability_constraints from em_constraints.py
    
    Args:
        opti: CasADi Opti object
        u: Control vector [14x1] at time k
        E_wind_forecast: Available wind at time k (scalar)
        time_idx: Time index (for debugging)
        verbose: If True, print debug info
    """
    # Wind usage variables (from var_idx)
    e_wu = u[0]   # wind to urban
    e_wf = u[1]   # wind to foundry
    e_wr = u[2]   # wind to battery
    e_wg = u[13]  # wind to grid (export)
    
    # Total wind usage must not exceed available wind
    total_wind_usage = e_wu + e_wf + e_wr + e_wg
    opti.subject_to(total_wind_usage <= E_wind_forecast)

    if verbose:
        print(f"Time {time_idx}: Wind availability constraint added - Available: {E_wind_forecast}")


def add_demand_satisfaction_constraints(opti, u, forecasts, params, time_idx, verbose=True):
    """
    Demand satisfaction constraints with efficiencies
    Matches build_demand_satisfaction_constraints from em_constraints.py
    
    Args:
        opti: CasADi Opti object
        u: Control vector [14x1] at time k
        forecasts: Dict with 'D_eu', 'D_f', 'D_h' demands
        params: System parameters
        time_idx: Time index
        verbose: If True, print debug info
    """
    # Efficiency parameters
    beta_e_d = params["battery"]["beta_e_d"]  # Battery discharge efficiency
    delta_eh = params["foundry"]["delta_eh"]  # Electricity to heat conversion
    
    # Control variables
    e_wu = u[0]   # wind to urban
    e_wf = u[1]   # wind to foundry  
    e_wr = u[2]   # wind to battery
    e_ru = u[3]   # battery to urban
    e_rf = u[4]   # battery to foundry
    e_rg = u[5]   # battery to grid
    e_gu = u[6]   # grid to urban
    e_gf = u[7]   # grid to foundry
    e_gr = u[8]   # grid to battery
    h_fu = u[9]   # foundry heat to urban
    h_gu = u[10]  # gas boiler to urban
    h_ru = u[11]  # thermal storage to urban
    h_fr = u[12]  # foundry heat to storage
    e_wg = u[13]  # wind to grid
    
    # Get demands
    D_eu = forecasts['D_eu']  # Urban electricity demand
    D_f = forecasts['D_f']    # Foundry electricity demand  
    D_h = forecasts['D_h']    # Urban heat demand
    
    # Urban electricity demand satisfaction
    urban_elec_supply = e_wu + beta_e_d * e_ru + e_gu
    opti.subject_to(urban_elec_supply >= D_eu)
    
    # Foundry electricity demand satisfaction
    foundry_elec_supply = e_wf + beta_e_d * e_rf + e_gf
    opti.subject_to(foundry_elec_supply >= D_f)
    
    # Urban heat demand satisfaction  
    urban_heat_supply = h_fu + h_gu + beta_e_d * h_ru
    opti.subject_to(urban_heat_supply >= D_h)
    
    # Electricity-to-heat conversion constraint (foundry waste heat limit)
    foundry_total_elec = e_wf + beta_e_d * e_rf + e_gf
    opti.subject_to(h_fu <= delta_eh * foundry_total_elec)

    if verbose:
        print(f"Time {time_idx}: Demand satisfaction constraints added - Urban Elec: {D_eu}, Foundry Elec: {D_f}, Urban Heat: {D_h}")


def add_storage_dynamics_constraints(opti, X, U, params, N, dt, verbose=True):
    """
    Storage dynamics constraints for battery and thermal storage
    Adapted from build_storage_dynamics_constraints
    
    Args:
        opti: CasADi Opti object
        X: State trajectory [2 x (N+1)] - [battery_soc, thermal_level]
        U: Control trajectory [14 x N] 
        params: System parameters
        N: Horizon length
        dt: Time step size
        verbose: If True, print debug info
    """
    # Parameters
    beta_e_c = params["battery"]["beta_e_c"]  # Battery charge efficiency
    beta_h_c = params["battery"]["beta_h_c"]  # Thermal charge efficiency
    beta_e_d = params["battery"]["beta_e_d"]  # Battery discharge efficiency
    
    gamma_e_c = params["battery"]["gamma_e_c"]  # Max battery charge power
    gamma_e_d = params["battery"]["gamma_e_d"]  # Max battery discharge power
    gamma_h_c = params["battery"]["gamma_h_c"]  # Max thermal charge power
    gamma_h_d = params["battery"]["gamma_h_d"]  # Max thermal discharge power
    
    R_e_max = params["battery"]["R_e_max"]  # Max battery capacity
    R_h_max = params["battery"]["R_h_max"]  # Max thermal capacity
    
    for k in range(N):
        # Control variables at time k
        u_k = U[:, k]
        
        e_wr = u_k[2]   # wind to battery
        e_gr = u_k[8]   # grid to battery  
        e_ru = u_k[3]   # battery to urban
        e_rf = u_k[4]   # battery to foundry
        e_rg = u_k[5]   # battery to grid
        h_fr = u_k[12]  # foundry heat to storage
        h_ru = u_k[11]  # storage heat to urban
        
        # Current and next states
        battery_level_k = X[0, k]
        thermal_level_k = X[1, k]
        battery_level_next = X[0, k+1]
        thermal_level_next = X[1, k+1]
        
        # === Battery Dynamics ===
        # Charging power (to battery)
        battery_charge_power = beta_e_c * (e_wr + e_gr)
        
        # Discharging power (from battery, accounting for discharge efficiency)
        battery_discharge_power = (e_ru + e_rf + e_rg) / beta_e_d
        
        # Battery level dynamics (kWh)
        battery_change = (battery_charge_power - battery_discharge_power) * dt
        opti.subject_to(battery_level_next == battery_level_k + battery_change)
        
        # === Thermal Storage Dynamics ===  
        # Charging: foundry waste heat to storage
        thermal_charge_power = beta_h_c * h_fr
        
        # Discharging: storage to urban heat demand
        thermal_discharge_power = h_ru
        
        # Thermal level dynamics (kWh)
        thermal_change = (thermal_charge_power - thermal_discharge_power) * dt
        opti.subject_to(thermal_level_next == thermal_level_k + thermal_change)
        
        # === Power Limits ===
        # Battery charge/discharge limits
        opti.subject_to(battery_charge_power <= gamma_e_c)
        opti.subject_to(e_ru + e_rf + e_rg <= gamma_e_d)
        
        # Thermal charge/discharge limits
        opti.subject_to(thermal_charge_power <= gamma_h_c)
        opti.subject_to(h_ru <= gamma_h_d)
    if verbose: 
        print(f"Storage dynamics constraints added for {N} time steps")


def add_state_constraints(opti, X, params, N, verbose=True):
    """
    State variable bounds
    
    Args:
        opti: CasADi Opti object
        X: State trajectory [2 x (N+1)]
        params: System parameters
        N: Horizon length
        verbose: If True, print debug info
    """
    R_e_max = params["battery"]["R_e_max"]
    R_h_max = params["battery"]["R_h_max"]
    
    for k in range(N+1):
        battery_level = X[0, k]  # Absolute energy in kWh
        thermal_level = X[1, k]  # Absolute energy in kWh
        
        # Battery energy level bounds (kWh)
        opti.subject_to(battery_level >= 0.0)
        opti.subject_to(battery_level <= R_e_max)
        
        # Thermal storage bounds (kWh)
        opti.subject_to(thermal_level >= 0.0)
        opti.subject_to(thermal_level <= R_h_max)
    if verbose:
        print(f"State variable bounds added for {N+1} time steps")


def add_control_constraints(opti, U, params, N, verbose=True):
    """
    Control input bounds
    
    Args:
        opti: CasADi Opti object
        U: Control trajectory [14 x N]
        params: System parameters  
        N: Horizon length
    """
    for k in range(N):
        u_k = U[:, k]
        
        # All controls must be non-negative
        for i in range(14):
            opti.subject_to(u_k[i] >= 0)
        
        # Add specific upper bounds if available in params
        # Example bounds (adjust based on your system)
        max_power = 1000000  # kW (adjust as needed)
        
        for i in range(14):
            opti.subject_to(u_k[i] <= max_power)
    if verbose:
        print(f"Control input bounds added for {N} time steps")


def add_power_balance_constraint(opti, u, forecasts, params, time_idx):
    """
    Overall system power balance (optional additional constraint)
    
    Args:
        opti: CasADi Opti object
        u: Control vector [14x1] at time k
        forecasts: Demand and generation forecasts
        params: System parameters
        time_idx: Time index
    """
    # This is often redundant with demand satisfaction constraints
    # but can be useful for verification
    
    # Total generation
    E_wind = forecasts.get('E_wind', 0)
    # u[6]  # grid to urban
    # u[7]  # grid to foundry
    # u[8]  # grid to battery
    generation = E_wind + u[6] + u[7] + u[8]  # wind + grid imports
    
    # Total consumption  
    # u[5]  # battery to grid
    # u[13] # wind to grid
    consumption = (forecasts.get('D_eu', 0) + forecasts.get('D_f', 0) + 
                  u[5] + u[13])  # demands + grid exports
    
    # Small tolerance for numerical stability
    balance_error = generation - consumption
    opti.subject_to(ca.fabs(balance_error) <= 1.0)  # 1 kW tolerance


def add_all_mpc_constraints(opti, X, U, forecasts, params, x0, dt:float=1.0, verbose:bool=False):
    """
    Add all constraints for MPC problem
    
    Args:
        opti: CasADi Opti object
        X: State trajectory [2 x (N+1)]
        U: Control trajectory [14 x N]
        forecasts: Dict with forecast arrays for horizon
        params: System parameters
        N: Horizon length
        dt: Time step size
        x0: Initial state [2x1]
        verbose: If True, print debug info
    """
    # Initial condition
    opti.subject_to(X[:, 0] == x0)
    
    # Horizon length from control trajectory
    N = U.shape[1]  
    
    # Time-step constraints
    for k in range(N):
        # Get forecasts at time k
        forecasts_k = {
            'E_wind': forecasts['E_wind'][k],
            'D_eu': forecasts['D_eu'][k], 
            'D_f': forecasts['D_f'][k],
            'D_h': forecasts['D_h'][k]
        }
        
        # Wind availability
        add_wind_availability_constraints(opti, U[:, k], forecasts_k['E_wind'], k, verbose)
        
        # Demand satisfaction  
        add_demand_satisfaction_constraints(opti, U[:, k], forecasts_k, params, k, verbose)
    
    # Storage dynamics (couples all time steps)
    add_storage_dynamics_constraints(opti, X, U, params, N, dt, verbose)

    # State bounds
    add_state_constraints(opti, X, params, N, verbose)
    
    # Control bounds
    add_control_constraints(opti, U, params, N, verbose)

    if verbose:
        print(f"Number of total constraints added: {opti.ng}")
        


if __name__ == "__main__":
    """Test constraints setup"""
    import casadi as ca
    
    params = set_params()
    N = 1  # Horizon
    dt = 1.0  # 1 hour
    
    # Create optimization problem
    opti = ca.Opti()
    
    # Decision variables
    X = opti.variable(2, N+1)  # States
    U = opti.variable(14, N)   # Controls
    x0 = opti.parameter(2, 1)  # Initial state
    
    # Dummy forecasts
    forecasts = {
        'E_wind': [100] * N,  # 100 kW wind available
        'D_eu': [50] * N,     # 50 kW urban demand
        'D_f': [200] * N,     # 200 kW foundry demand  
        'D_h': [80] * N       # 80 kW heat demand
    }
    
    try:
        # Add all constraints
        add_all_mpc_constraints(opti, X, U, forecasts, params, N, dt, x0, verbose=True)
        
        print("✓ Constraint setup test passed!")
        print(f"Added constraints for {N} time steps")
        print(f"State variables: {X.shape}")
        print(f"Control variables: {U.shape}")
        
    except Exception as e:
        print(f"✗ Constraint setup test failed: {e}")
        import traceback
        traceback.print_exc()