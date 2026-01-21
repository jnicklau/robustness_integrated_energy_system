"""
System dynamics for integrated energy system MPC
Matches the original CVXPY model structure with no hydrogen components
"""
import casadi as ca
import numpy as np

# Step 1: Adapt em_dynamics.py to CasADi --DONE
# Step 2: Adapt variable initialization for CasADi (update em_problem_init.py) --DONE
# Step 3: Adapt costs for CasADi (update em_costs.py) --DONE
# Step 4: Adapt constraints for CasADi (update em_constraints.py) --DONE
# Step 5: Build MPC controller (em_mpc_casadi.py) --DONE
# Step 6: Create simulation loop (em_mpc_simulation.py)
# Step 7: Test and compare with CVXPY version


class EnergySystemDynamics:
    """Dynamics model for integrated energy system - matches original CVXPY structure"""
    
    def __init__(self, params):
        """
        Initialize dynamics
        
        Args:
            params: System parameters object (from em_params.py)
        """
        self.params = params
        
        # Variable indices matching em_problem_init.py
        self.var_idx = {
            "e_wu": 0,    # electricity: wind to urban
            "e_wf": 1,    # electricity: wind to foundry  
            "e_wr": 2,    # electricity: wind to storage (battery charge)
            "e_ru": 3,    # electricity: storage to urban (battery discharge)
            "e_rf": 4,    # electricity: storage to foundry (battery discharge)
            "e_rg": 5,    # electricity: storage to grid (battery discharge to grid)
            "e_gu": 6,    # electricity: grid to urban
            "e_gf": 7,    # electricity: grid to foundry
            "e_gr": 8,    # electricity: grid to storage (battery charge)
            "h_fu": 9,    # heat: foundry to urban
            "h_gu": 10,   # heat: grid to urban (gas boiler)
            "h_ru": 11,   # heat: storage to urban (thermal discharge)
            "h_fr": 12,   # heat: foundry to storage (thermal charge from waste heat)
            "e_wg": 13,   # electricity: wind to grid (export)
        }
    
    def get_state_dim(self):
        """
        State vector dimension
        States: [battery_level, thermal_storage_level] (both in kWh)
        """
        return 2
    
    def get_control_dim(self):
        """
        Control vector dimension - matches original model
        Based on var_idx: 14 decision variables (0-13)
        """
        return 14
    
    def continuous_dynamics(
            self, x: np.ndarray, u: np.ndarray, disturbances: dict
            ) -> np.ndarray:
        """
        Continuous-time dynamics: dx/dt = f(x, u, d)
        
        Args:
            x: State vector [2x1]
                x[0]: Battery level (kWh)
                x[1]: Thermal storage level (kWh)
            u: Control vector [14x1] - matches var_idx structure
                u[0]: e_wu - electricity: wind to urban
                u[1]: e_wf - electricity: wind to foundry  
                u[2]: e_wr - electricity: wind to storage (battery charge)
                u[3]: e_ru - electricity: storage to urban (battery discharge)
                u[4]: e_rf - electricity: storage to foundry (battery discharge)
                u[5]: e_rg - electricity: storage to grid (battery discharge to grid)
                u[6]: e_gu - electricity: grid to urban
                u[7]: e_gf - electricity: grid to foundry
                u[8]: e_gr - electricity: grid to storage (battery charge)
                u[9]: h_fu - heat: foundry to urban
                u[10]: h_gu - heat: grid to urban (gas boiler)
                u[11]: h_ru - heat: storage to urban (thermal discharge)
                u[12]: h_fr - heat: foundry to storage (thermal charge from waste heat)
                u[13]: e_wg - electricity: wind to grid (export)
            disturbances: Dict with:
                'E_wind': Wind generation available (kW)
                'D_eu': Electrical demand urban (kW)
                'D_f': Electrical demand foundry (kW) 
                'D_h': Thermal demand urban (kW)
        
        Returns:
            dx_dt: State derivative [2x1]
        """
        # Unpack states
        thermal_level = x[1]
        
        # Unpack controls using var_idx
        e_wr = u[self.var_idx["e_wr"]]    # wind to battery (charge)
        e_ru = u[self.var_idx["e_ru"]]    # battery to urban (discharge)
        e_rf = u[self.var_idx["e_rf"]]    # battery to foundry (discharge)
        e_rg = u[self.var_idx["e_rg"]]    # battery to grid (discharge)
        e_gr = u[self.var_idx["e_gr"]]    # grid to battery (charge)
        
        h_ru = u[self.var_idx["h_ru"]]    # thermal storage to urban (discharge)
        h_fr = u[self.var_idx["h_fr"]]    # foundry waste heat to storage (charge)

        # === Battery Dynamics ===
        # Charging: wind to battery + grid to battery (with efficiency)
        battery_charge_power = self.params['battery']["beta_e_c"] * (e_wr + e_gr)
        
        # Discharging: battery to urban + battery to foundry + battery to grid (with efficiency loss)
        battery_discharge_power = (e_ru + e_rf + e_rg) / self.params['battery']["beta_e_d"]
        
        # Net change in stored energy
        battery_net_power = battery_charge_power - battery_discharge_power
        d_battery_level = battery_net_power 
        
        # === Thermal Storage Dynamics ===
        # Charging: waste heat from foundry
        thermal_charge_power = h_fr * self.params['battery']["beta_h_c"]
        
        # Discharging: thermal storage to urban heat demand
        thermal_discharge_power = h_ru 
        
        # Losses: standing thermal losses
        thermal_losses = self.params['battery']["thermal_loss_rate"] * thermal_level
        
        # Net change in thermal storage
        d_thermal = thermal_charge_power - thermal_discharge_power - thermal_losses
        
        return ca.vertcat(d_battery_level, d_thermal)

    def discrete_dynamics(
            self, 
            x: np.ndarray, 
            u: np.ndarray, 
            disturbances: dict = None, 
            dt:float=1.0, 
            verbose: bool = False
            ) -> np.ndarray:
        """
        Discrete-time dynamics: x[k+1] = f_d(x[k], u[k])
        
        Uses forward Euler integration (can upgrade to RK4 if needed)
        
        Args:
            x: Current state [2x1] - [battery_level, thermal_level]
            u: Current control [14x1] - decision variables
            disturbances: Current disturbances
            dt: Time step (hours)
        
        Returns:
            x_next: Next state [2x1]
        """
        if verbose:
            print("x current:", x)
            print("u current:", u)
            
        dx_dt = self.continuous_dynamics(x, u, disturbances)
        x_next = x + dt * dx_dt
        
        # Note: Bounds are enforced by MPC constraints, not here
        # np.clip doesn't work with CasADi symbolic expressions
        
        return x_next
    
    def get_initial_state(self):
        """Return reasonable initial state"""
        return np.array([
            self.params["battery"]["R_e0"],   
            self.params["battery"]["R_h0"],   
        ])
    
    def get_var_indices(self):
        """Return variable indices for external use"""
        return self.var_idx.copy()
    
if __name__ == "__main__":
    print("EnergySystemDynamics module loaded.")