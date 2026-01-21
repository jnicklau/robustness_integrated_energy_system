"""
MPC simulation loop with forecast generation for integrated energy system.
Provides both single-scenario and multi-scenario testing capabilities.
"""

import os
import sys
from turtle import color
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Callable, Optional
import time
# Add the parent directory to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from energy_model.em_mpc_casadi import EnergySystemMPC
from energy_model.em_dynamics import EnergySystemDynamics
from energy_model.em_forecasts import (
    create_normal_forecast_distributions,
    get_forecast_df,
)


class ForecastGenerator:
    """
    Generates rolling forecasts for MPC at each time step.
    Simulates real-world scenario where forecasts are updated at each step.
    """
    
    def __init__(
        self, 
        params: Dict,
        forecasting_params: Dict,
        use_perfect_foresight: bool = False,
        seed: Optional[int] = None
    ):
        """
        Args:
            params: System parameters
            forecasting_params: Forecast distribution parameters
            use_perfect_foresight: If True, use actual future values (oracle)
            seed: Random seed for reproducibility
        """
        self.params = params
        self.forecasting_params = forecasting_params
        self.use_perfect_foresight = use_perfect_foresight
        self.N_t_pred = params['optimization']['N_t_prediction']
        self.N_scenarios = params['optimization'].get('N_scenarios', 1)
        
        if seed is not None:
            np.random.seed(seed)
        
        # Generate "true" trajectory for entire simulation
        self._generate_true_trajectory()
    
    def _generate_true_trajectory(self):
        """Generate the actual values that will occur during simulation"""
        # Create distributions
        distributions = create_normal_forecast_distributions(
            mus=pd.DataFrame(data=self.forecasting_params).loc["mean"],
            sigmas=pd.DataFrame(data=self.forecasting_params).loc["std"],
        )
        
        # Generate one long trajectory (actual realization)
        # Make it longer than needed to handle longer simulations
        forecast_result = get_forecast_df(
            distributions, 
            {**self.params, 'optimization': {'N_t_prediction': 20, 'N_scenarios': 1}}
        )
        # turn the list of dataframes into a dict
        self.true_forecast = {
            'E_wind': forecast_result[0],
            'D_eu': forecast_result[1],
            'D_f': forecast_result[2],
            'D_h': forecast_result[3],
            'P_e_g': forecast_result[4],
            'P_h_g': forecast_result[5],
        } 
        
        # Extract single scenario
        for key in self.true_forecast.keys(): # something like "E_wind", "D_eu", ...
            if isinstance(self.true_forecast[key], pd.DataFrame):
                self.true_forecast[key] = self.true_forecast[key]['scenario_0'].values
            else:
                self.true_forecast[key] = self.true_forecast[key]
    
    def get_forecasts(
        self, 
        current_time: int, 
        multi_scenario: bool = False
    ) -> Dict[str, pd.Series]:
        """
        Get forecasts starting from current_time.
        
        Args:
            current_time: Current simulation time step
            multi_scenario: If True, return multiple scenario forecasts
        
        Returns:
            Dictionary of forecasts (or list of dicts for multi-scenario)
        """
        if multi_scenario:
            return self._get_multi_scenario_forecasts(current_time)
        else:
            return self._get_single_scenario_forecast(current_time)
    
    def _get_single_scenario_forecast(self, current_time: int) -> Dict[str, pd.Series]:
        """Get single forecast starting from current_time"""
        if self.use_perfect_foresight:
            # Perfect foresight: use actual future values
            forecasts = {}
            for key in ['E_wind', 'D_eu', 'D_f', 'D_h', 'P_e_g', 'P_h_g']:
                start_idx = current_time
                end_idx = min(current_time + self.N_t_pred, len(self.true_data[key]))
                forecasts[key] = pd.Series(self.true_forecast[key][start_idx:end_idx])
        else:
            # Imperfect forecast: sample from distribution
            distributions = create_normal_forecast_distributions(
                mus=pd.DataFrame(data=self.forecasting_params).loc["mean"],
                sigmas=pd.DataFrame(data=self.forecasting_params).loc["std"],
            )
            
            temp_params = {**self.params}
            temp_params['optimization'] = {
                'N_t_prediction': self.N_t_pred,
                'N_scenarios': 1
            }
            
            forecast_df = get_forecast_df(distributions, temp_params)
            # turn the list of dataframes into a dict
            forecast_df = {
                'E_wind': forecast_df[0],
                'D_eu': forecast_df[1],
                'D_f': forecast_df[2],
                'D_h': forecast_df[3],
                'P_e_g': forecast_df[4],
                'P_h_g': forecast_df[5],
            } 
            for key in forecast_df.keys():
                if isinstance(forecast_df[key], pd.DataFrame):
                    forecasts[key] = forecast_df[key]['scenario_0']
                else:
                    forecasts[key] = forecast_df[key]
        
        return forecasts
    
    def _get_multi_scenario_forecasts(self, current_time: int) -> List[Dict[str, pd.Series]]:
        """Get multiple scenario forecasts starting from current_time"""
        # Generate multiple scenarios from distributions
        distributions = create_normal_forecast_distributions(
            mus=pd.DataFrame(data=self.forecasting_params).loc["mean"],
            sigmas=pd.DataFrame(data=self.forecasting_params).loc["std"],
        )
        
        temp_params = {**self.params}
        temp_params['optimization'] = {
            'N_t_prediction': self.N_t_pred,
            'N_scenarios': self.N_scenarios
        }
        
        forecast_df = get_forecast_df(distributions, temp_params)
        # turn the list of dataframes into a dict
        forecast_df = {
            'E_wind': forecast_df[0],
            'D_eu': forecast_df[1],
            'D_f': forecast_df[2],
            'D_h': forecast_df[3],
            'P_e_g': forecast_df[4],
            'P_h_g': forecast_df[5],
        } 

        scenario_forecasts = []
        for s in range(self.N_scenarios):
            scenario = {}
            for key in forecast_df.keys():
                if isinstance(forecast_df[key], pd.DataFrame):
                    scenario[key] = forecast_df[key][f'scenario_{s}']
                else:
                    scenario[key] = forecast_df[key]
            scenario_forecasts.append(scenario)
        
        return scenario_forecasts
    
    def get_actual_disturbances(self, time_step: int) -> Dict[str, float]:
        """Get actual disturbance values at specific time step"""
        if time_step >= len(self.true_forecast['E_wind']):
            time_step = len(self.true_forecast['E_wind']) - 1
        
        return {
            'E_wind': self.true_forecast['E_wind'][time_step],
            'D_eu': self.true_forecast['D_eu'][time_step],
            'D_f': self.true_forecast['D_f'][time_step],
            'D_h': self.true_forecast['D_h'][time_step],
            'P_e_g': self.true_forecast['P_e_g'][time_step],
            'P_h_g': self.true_forecast['P_h_g'][time_step],
        }


class MPCSimulator:
    """
    Runs closed-loop MPC simulation with realistic forecast updates.
    """
    
    def __init__(
        self,
        params: Dict,
        forecasting_params: Dict,
        use_perfect_foresight: bool = False,
        use_warm_start: bool = True,
        seed: Optional[int] = None
    ):
        """
        Args:
            params: System parameters
            forecasting_params: Forecast distribution parameters
            use_perfect_foresight: Use perfect future knowledge
            use_warm_start: Use previous solution for warm starting
            seed: Random seed
        """
        self.params = params
        self.use_warm_start = use_warm_start
        
        # Initialize MPC controller
        self.mpc = EnergySystemMPC(params)
        
        # Initialize dynamics model (for applying controls)
        self.dynamics = EnergySystemDynamics(params)
        
        # Initialize forecast generator
        self.forecast_gen = ForecastGenerator(
            params, 
            forecasting_params,
            use_perfect_foresight=use_perfect_foresight,
            seed=seed
        )
        
        # Get timestep from params
        self.dt = params.get('dt', 1.0)  # Default 1 hour timesteps
    
    def run_simulation(
        self,
        simulation_steps: int,
        x0: Optional[np.ndarray] = None,
        verbose: bool = True
    ) -> Dict:
        """
        Run closed-loop MPC simulation.
        
        Args:
            simulation_steps: Number of simulation steps
            x0: Initial state (if None, use default)
            verbose: Print progress
        
        Returns:
            Dictionary with simulation results
        """
        # Initialize state
        if x0 is None:
            x0 = self.dynamics.get_initial_state()
        
        # Storage for results
        n_states = self.dynamics.get_state_dim()
        n_controls = self.dynamics.get_control_dim()
        
        X_traj = np.zeros((n_states, simulation_steps + 1))
        U_traj = np.zeros((n_controls, simulation_steps))
        
        X_traj[:, 0] = x0
        
        costs = []
        solve_times = []
        solver_status = []
        
        warm_start = None
        
        # Main simulation loop
        start_time = time.time()
        
        for k in range(simulation_steps):
            if verbose:
                print(f"\n{'='*60}")
                print(f"MPC Step {k+1}/{simulation_steps}")
                print(f"Battery={X_traj[0, k]:.3f} kWh, Thermal={X_traj[1, k]:.2f} kWh")
            
            # Get forecasts for this time step
            if self.mpc.N_scenarios == 1:
                forecasts = self.forecast_gen.get_forecasts(k, multi_scenario=False)
                solution = self.mpc.solve(
                    X_traj[:, k], 
                    forecasts=forecasts, 
                    warm_start=warm_start
                )
            else:
                scenario_forecasts = self.forecast_gen.get_forecasts(k, multi_scenario=True)
                solution = self.mpc.solve(
                    X_traj[:, k],
                    scenario_forecasts=scenario_forecasts,
                    warm_start=warm_start
                )
            
            # Check solver success
            if not solution['success']:
                print(f"⚠ Warning: Solver failed at step {k} with status: {solution['status']}")
                solver_status.append('failed')
                # Could implement recovery strategy here
                break
            else:
                solver_status.append(solution['status'])
            
            # Extract first control action (MPC receding horizon)
            u_k = self.mpc.get_first_control(solution)
            U_traj[:, k] = u_k
            
            if verbose:
                print(f"Applied control: {u_k}")
                print(f"Solve time: {solution['solve_time']:.4f}s")
                print(f"Predicted cost: {solution['cost']:.2f}")
            
            # Get actual disturbances (what actually happens)
            actual_disturbances = self.forecast_gen.get_actual_disturbances(k)
            
            # Apply control to system with actual disturbances
            x_next = self.dynamics.discrete_dynamics(
                X_traj[:, k], 
                u_k, 
                actual_disturbances,
                self.dt
            )
            
            # Convert CasADi to numpy if needed
            if not isinstance(x_next, (np.ndarray, np.generic)):
                import casadi as ca
                x_next = ca.DM(x_next).full().flatten()
            
            X_traj[:, k+1] = x_next
            
            # Store metrics
            costs.append(solution['cost'])
            solve_times.append(solution['solve_time'])
            
            # Prepare warm start for next iteration
            if self.use_warm_start:
                warm_start = self.mpc._extract_warm_start(solution)
        
        total_time = time.time() - start_time
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"Simulation Complete!")
            print(f"Total time: {total_time:.2f}s")
            print(f"Average solve time: {np.mean(solve_times):.4f}s")
            print(f"Average cost per step: {np.mean(costs):.2f}")
        
        return {
            'X': X_traj,
            'U': U_traj,
            'costs': np.array(costs),
            'solve_times': np.array(solve_times),
            'solver_status': solver_status,
            'total_time': total_time,
            'params': self.params,
        }
    
    def plot_results(self, results: Dict, save_path: Optional[str] = None):
        """
        Plot simulation results.
        
        Args:
            results: Results dictionary from run_simulation()
            save_path: Path to save figure (if None, just show)
        """
        X = results['X']
        U = results['U']
        costs = results['costs']
        solve_times = results['solve_times']
        
        n_steps = X.shape[1] - 1
        time_steps = np.arange(n_steps + 1) * self.dt
        control_steps = np.arange(n_steps) * self.dt
        
        fig, axes = plt.subplots(4, 2, figsize=(7, 7))
        
        # State trajectories
        axes[0, 0].plot(time_steps, X[0, :], color = "black", linewidth=2, label='Battery Storage')
        # axes[0, 0].set_xlabel('Time (hours)')
        axes[0, 0].set_ylabel('Energy (kWh)')
        axes[0, 0].set_title('Battery Storage')
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(time_steps, X[1, :], color = "black", linewidth=2, label='Thermal Storage')
        # axes[0, 1].set_xlabel('Time (hours)')
        axes[0, 1].set_ylabel('Energy (kWh)')
        axes[0, 1].set_title('Thermal Storage')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Key control actions
        var_idx = self.dynamics.get_var_indices()
        
        # Battery charging/discharging
        battery_charge = U[var_idx['e_wr'], :] + U[var_idx['e_gr'], :]
        battery_discharge = U[var_idx['e_ru'], :] + U[var_idx['e_rf'], :] + U[var_idx['e_rg'], :]
        
        axes[1, 0].plot(control_steps, battery_charge, 'g-', linewidth=2, label='Charging')
        axes[1, 0].plot(control_steps, -battery_discharge, 'r-', linewidth=2, label='Discharging')
        # axes[1, 0].set_xlabel('Time (hours)')
        axes[1, 0].set_ylabel('Power (kW)')
        axes[1, 0].set_title('Battery Power Flow')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()
        axes[1, 0].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        
        # Thermal flows
        thermal_charge = U[var_idx['h_fr'], :]
        thermal_discharge = U[var_idx['h_ru'], :]
        
        axes[1, 1].plot(control_steps, thermal_charge, 'orange', linewidth=2, label='Waste Heat Capture')
        axes[1, 1].plot(control_steps, thermal_discharge, 'purple', linewidth=2, label='Heat to Urban')
        # axes[1, 1].set_xlabel('Time (hours)')
        axes[1, 1].set_ylabel('Power (kW)')
        axes[1, 1].set_title('Thermal Storage Flows')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
        
        # Grid interaction
        grid_import = U[var_idx['e_gu'], :] + U[var_idx['e_gf'], :] + U[var_idx['e_gr'], :]
        grid_export = U[var_idx['e_wg'], :] + U[var_idx['e_rg'], :]
        
        axes[2, 0].plot(control_steps, grid_import, 'r-', linewidth=2, label='Import')
        axes[2, 0].plot(control_steps, grid_export, 'g-', linewidth=2, label='Export')
        # axes[2, 0].set_xlabel('Time (hours)')
        axes[2, 0].set_ylabel('Power (kW)')
        axes[2, 0].set_title('Grid Interaction')
        axes[2, 0].grid(True, alpha=0.3)
        axes[2, 0].legend()
        
        # Solver performance
        axes[2, 1].plot(control_steps, solve_times * 1000, 'k-', linewidth=2)
        # axes[2, 1].set_xlabel('Time (hours)')
        axes[2, 1].set_ylabel('Solve Time (ms)')
        axes[2, 1].set_title('MPC Solve Time per Step')
        axes[2, 1].grid(True, alpha=0.3)

        # wind generation
        wind_available = self.forecast_gen.true_forecast["E_wind"][:n_steps]
        wind_generation = U[var_idx['e_wu'], :] + U[var_idx['e_wf'], :] + U[var_idx['e_wr'], :] + U[var_idx['e_wg'], :]
        axes[3, 0].plot(control_steps, wind_available, 'm--', linewidth=2, label='Available')
        axes[3, 0].plot(control_steps, wind_generation, 'm-', linewidth=2, label='Used')
        axes[3, 0].set_xlabel('Time (hours)')
        axes[3, 0].set_ylabel('Power (kW)')
        axes[3, 0].set_title('Wind Generation Usage')
        axes[3, 0].legend()

        # demand 
        demand_eu = self.forecast_gen.true_forecast["D_eu"][:n_steps]
        demand_hu = self.forecast_gen.true_forecast["D_h"][:n_steps]
        demand_ef = self.forecast_gen.true_forecast["D_f"][:n_steps]
        electricity_urban = U[var_idx['e_wu'], :] + U[var_idx['e_gu'], :] + U[var_idx['e_ru'], :]
        heat_urban = U[var_idx['h_fu'], :] + U[var_idx['h_gu'], :] + U[var_idx['h_ru'], :]
        electricity_foundry = U[var_idx['e_wf'], :] + U[var_idx['e_gf'], :] + U[var_idx['e_rf'], :]
        axes[3, 1].plot(control_steps, demand_eu - electricity_urban, 'blue', linewidth=2, label='$D_{eu} - P_{eu}$')
        axes[3, 1].plot(control_steps, demand_hu - heat_urban, 'purple', linewidth=2, label='$D_{hu} - P_{hu}$')
        axes[3, 1].plot(control_steps, demand_ef - electricity_foundry, 'darkblue', linewidth=2, label='$D_{ef} - P_{ef}$')
        axes[3, 1].set_xlabel('Time (hours)')   
        axes[3, 1].set_ylabel('Power (kW)')
        axes[3, 1].set_title('Satisfaction of Demand')
        axes[3, 1].legend()
        
        plt.suptitle(f'MPC Simulation Results (N_scenarios={self.mpc.N_scenarios}, α={self.mpc.alpha})', 
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Figure saved to {save_path}")
        
        plt.show()


# Example usage
if __name__ == "__main__":
    from energy_model.em_params import set_params
    
    # Get parameters
    params = set_params()
    
    # Override some parameters for testing
    params['optimization']["N_t_control"] = params['optimization'][
        "N_t_control_max"
    ]  # Default to max control horizon
    params['optimization']['alpha'] = params['optimization'].get('alpha_min', 0.7)
    
    print("="*60)
    print("MPC Simulation Test")
    print("="*60)
    print(f"Prediction horizon: {params['optimization']['N_t_prediction']} hours")
    print(f"Shared control steps: {params['optimization']['N_t_control']}")
    print(f"Number of scenarios: {params['optimization']['N_scenarios']}")
    print(f"Risk level (alpha): {params['optimization']['alpha']}")
    print("="*60)
    
    # Create simulator
    simulator = MPCSimulator(
        params=params,
        forecasting_params=params['forecasting'],
        use_perfect_foresight=False,  # Use realistic forecasts
        use_warm_start=True,
        seed=4215,
    )
    
    # Run simulation
    results = simulator.run_simulation(
        simulation_steps=5,  # N-timestep simulation
        verbose=True
    )
    
    # Plot results
    simulator.plot_results(results)
    
    # Print summary statistics
    print("\n" + "="*60)
    print("Summary Statistics")
    print("="*60)
    print(f"Total simulation time: {results['total_time']:.2f}s")
    print(f"Average solve time: {np.mean(results['solve_times']):.4f}s")
    print(f"Max solve time: {np.max(results['solve_times']):.4f}s")
    print(f"Average cost per step: {np.mean(results['costs']):.2f}")
    print(f"Total cost: {np.sum(results['costs']):.2f}")
    print(f"Final battery level: {results['X'][0, -1]:.3f} kWh")
    print(f"Final thermal storage: {results['X'][1, -1]:.2f} kWh")