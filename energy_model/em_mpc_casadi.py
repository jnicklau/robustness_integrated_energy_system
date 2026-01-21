import casadi as ca
import numpy as np
from typing import Dict, List, Tuple, Optional
import pandas as pd

from energy_model.em_dynamics import EnergySystemDynamics
from energy_model.em_casadi_costs import (
    build_stage_cost_casadi,
    build_terminal_cost_casadi,
    build_scenario_cost_casadi
)
from energy_model.em_casadi_constraints import add_all_mpc_constraints


class EnergySystemMPC:
    """
    CasADi-based MPC controller for integrated energy system optimization.
    Handles single-scenario and multi-scenario robust optimization.
    """
    
    def __init__(self, params: Dict):
        """
        Initialize MPC controller.
        
        Args:
            params: Dictionary containing system and optimization parameters
        """
        self.params = params
        self.dynamics = EnergySystemDynamics(params)
        
        # Extract key parameters
        self.N_t_pred = params['optimization']['N_t_prediction']
        self.N_t_ctrl = params['optimization']['N_t_control']
        self.N_scenarios = params['optimization'].get('N_scenarios', 1)
        self.alpha = params['optimization'].get('alpha', 1.0)
        self.calc_method = params['optimization'].get('calc_method', 'joint_strict_first')
        
        # Dimensions
        self.n_states = 2  # [SOC_battery, SOC_thermal]
        self.n_controls = 14  # Total control variables
        
        # Solver configuration
        self.solver_opts = {
            'ipopt.print_level': 0,
            'print_time': 0,
            'record_time': 1,
            'ipopt.max_iter': 3000,
            'ipopt.tol': 1e-6,
            'ipopt.acceptable_tol': 1e-4,
        }


        # Store optimization problem (built on first solve)
        self.opti = None
        self.is_initialized = False


    def build_single_scenario_problem(
        self,
        x0: np.ndarray,
        forecasts: Dict[str, pd.Series]
    ) -> ca.Opti:
        """
        Build optimization problem for single scenario.
        
        Args:
            x0: Initial state [SOC_battery, SOC_thermal]
            forecasts: Dictionary with keys 'E_wind', 'D_eu', 'D_f', 'D_h', 'P_e_g', 'P_h_g'
        
        Returns:
            casadi.Opti object ready to solve
        """
        opti = ca.Opti(record_time=True)
        
        # Decision variables: states and controls over horizon
        X = opti.variable(self.n_states, self.N_t_pred + 1)  # States [0, N]
        U = opti.variable(self.n_controls, self.N_t_pred)     # Controls [0, N-1]
        
        # Initial state constraint
        opti.subject_to(X[:, 0] == x0)
        
        # Build cost function
        total_cost = 0
        for t in range(self.N_t_pred):
            # Stage cost
            stage_cost = build_stage_cost_casadi(
                U[:, t],
                forecasts['P_e_g'][t],
                forecasts['P_h_g'][t],
                self.params
            )
            total_cost += stage_cost
            
            # Dynamics constraint
            x_next = self.dynamics.discrete_dynamics(X[:, t], U[:, t])
            opti.subject_to(X[:, t+1] == x_next)
        
        # Terminal cost
        terminal_cost = build_terminal_cost_casadi(
            X[:, -1],
            self.params
        )
        total_cost += terminal_cost
        
        # Add all MPC constraints (bounds, demand satisfaction, etc.)
        add_all_mpc_constraints(
            opti, X, U, forecasts, self.params, x0
        )
        
        # Set objective
        opti.minimize(total_cost)
        
        # Configure solver
        opti.solver('ipopt', self.solver_opts, 
                    # self.plugin_opts
                    )
        
        return opti, X, U


    def build_multi_scenario_problem(
        self,
        x0: np.ndarray,
        scenario_forecasts: List[Dict[str, pd.Series]]
    ) -> ca.Opti:
        """
        Build robust optimization problem with multiple scenarios.
        
        Args:
            x0: Initial state
            scenario_forecasts: List of forecast dictionaries, one per scenario
        
        Returns:
            casadi.Opti object with scenario tree
        """
        opti = ca.Opti()
        
        # Decision variables
        # Shared controls for first N_t_ctrl steps
        U_shared = opti.variable(self.n_controls, self.N_t_ctrl)
        
        # Scenario-specific variables
        X_scenarios = []
        U_scenarios = []  # Full control sequences (shared + specific)
        U_scenarios_specific = []  # Only scenario-specific parts
        costs = []
        
        for s in range(self.N_scenarios):
            # States for this scenario
            X_s = opti.variable(self.n_states, self.N_t_pred + 1)
            opti.subject_to(X_s[:, 0] == x0)
            
            # Controls: shared + scenario-specific
            U_scenario = opti.variable(self.n_controls, self.N_t_pred - self.N_t_ctrl)
            U_s = ca.horzcat(U_shared, U_scenario)  # Concatenate shared + specific
            
            X_scenarios.append(X_s)
            U_scenarios.append(U_s)
            U_scenarios_specific.append(U_scenario)  # Store the specific part
            
            # Build cost for this scenario
            scenario_cost = build_scenario_cost_casadi(
                U_s,
                X_s, 
                scenario_forecasts[s],
                self.params,
                self.N_t_pred
            )
            costs.append(scenario_cost)
            
            # Add dynamics constraints
            for t in range(self.N_t_pred):
                x_next = self.dynamics.discrete_dynamics(
                    X_s[:, t], 
                    U_s[:, t],
                    )
                opti.subject_to(X_s[:, t+1] == x_next)
            
            # Add all other constraints for this scenario
            add_all_mpc_constraints(
                opti, X_s, U_s, scenario_forecasts[s], 
                self.params, x0,
            )
        
        # Objective: depends on calculation method
        if self.calc_method == 'joint_strict_first':
            # All scenarios equally weighted
            total_cost = sum(costs) / self.N_scenarios
        elif self.calc_method == 'cvar':
            # CVaR-based objective (needs auxiliary variables)
            total_cost = self._build_cvar_objective(opti, costs)
        else:
            # Default: average cost
            total_cost = sum(costs) / self.N_scenarios
        
        opti.minimize(total_cost)
        opti.solver('ipopt', self.solver_opts)
        
        return opti, X_scenarios, U_shared, U_scenarios, U_scenarios_specific


    def _build_cvar_objective(self, opti: ca.Opti, costs: List) -> ca.MX:
        """
        Build CVaR objective function.
        
        Args:
            opti: Optimization object
            costs: List of scenario costs
        
        Returns:
            CVaR objective value
        """
        # VaR auxiliary variable
        var = opti.variable()
        
        # CVaR auxiliary variables (one per scenario)
        z = opti.variable(self.N_scenarios)
        opti.subject_to(z >= 0)
        
        # CVaR formulation
        for s in range(self.N_scenarios):
            opti.subject_to(z[s] >= costs[s] - var)
        
        cvar = var + (1 / ((1 - self.alpha) * self.N_scenarios)) * ca.sum1(z)
        
        return cvar


    def solve(
        self,
        x0: np.ndarray,
        forecasts: Dict[str, pd.Series] = None,
        scenario_forecasts: List[Dict[str, pd.Series]] = None,
        warm_start: Optional[Dict] = None
    ) -> Dict:
        """
        Solve MPC problem.
        
        Args:
            x0: Initial state
            forecasts: Single scenario forecasts (if N_scenarios=1)
            scenario_forecasts: Multiple scenario forecasts (if N_scenarios>1)
            warm_start: Optional warm start solution
        
        Returns:
            Dictionary with solution and metadata
        """
        # Build problem
        if self.N_scenarios == 1:
            opti, X, U = self.build_single_scenario_problem(x0, forecasts)
            
            # Warm start if provided
            if warm_start is not None:
                opti.set_initial(X, warm_start.get('X'))
                opti.set_initial(U, warm_start.get('U'))
            
            # Solve
            try:
                sol = opti.solve(
                )
                success = True
                status = sol.stats()['return_status']
            except RuntimeError as e:
                print(f"Solver failed: {e}")
                sol = opti.debug
                success = False
                status = "failed"
            
            return {
                'success': success,
                'status': status,
                'X': sol.value(X),
                'U': sol.value(U),
                'cost': sol.value(opti.f),
                'solve_time': sol.stats()['t_wall_total'],
                'opti': opti,
                'sol': sol
            }
        
        else:
            # Multi-scenario case
            opti, X_scenarios, U_shared, U_scenarios, U_scenarios_specific = self.build_multi_scenario_problem(
                x0, scenario_forecasts
            )
            
            # Warm start (more complex for multi-scenario)
            if warm_start is not None:
                # Warm start shared controls
                if 'U_shared' in warm_start:
                    opti.set_initial(U_shared, warm_start['U_shared'])
                
                # Warm start scenario-specific states and controls
                if 'X_scenarios' in warm_start:
                    for s, X_s in enumerate(X_scenarios):
                        if s < len(warm_start['X_scenarios']):
                            opti.set_initial(X_s, warm_start['X_scenarios'][s])
                
                if 'U_scenarios_specific' in warm_start:
                    for s, U_s_spec_var in enumerate(U_scenarios_specific):
                        if s < len(warm_start['U_scenarios_specific']):
                            # U_s_spec_var is the actual decision variable for scenario-specific controls
                            opti.set_initial(
                                U_s_spec_var, 
                                warm_start['U_scenarios_specific'][s]
                            )
            
            try:
                sol = opti.solve()
                success = True
                status = sol.stats()['return_status']
            except RuntimeError as e:
                print(f"Solver failed: {e}")
                sol = opti.debug
                success = False
                status = "failed"
            
            return {
                'success': success,
                'status': status,
                'X_scenarios': [sol.value(X_s) for X_s in X_scenarios],
                'U_shared': sol.value(U_shared),
                'U_scenarios': [sol.value(U_s) for U_s in U_scenarios],
                'cost': sol.value(opti.f),
                'solve_time': sol.stats()['t_wall_total'],
                'opti': opti,
                'sol': sol
            }


    def get_first_control(self, solution: Dict) -> np.ndarray:
        """
        Extract first control action from solution (for MPC implementation).
        
        Args:
            solution: Solution dictionary from solve()
        
        Returns:
            First control vector u[0]
        """
        if self.N_scenarios == 1:
            U = solution['U']
            if U.ndim == 1:
                return U
            else:
                return U[:, 0]
        else:
            U_shared = solution['U_shared']
            if U_shared.ndim == 1:
                return U_shared
            else:
                return U_shared[:, 0]


    def simulate_closed_loop(
        self,
        x0: np.ndarray,
        simulation_steps: int,
        forecast_generator,
        use_warm_start: bool = True
    ) -> Dict:
        """
        Run closed-loop MPC simulation.
        
        Args:
            x0: Initial state
            simulation_steps: Number of simulation steps
            forecast_generator: Function that returns forecasts at each step
            use_warm_start: Whether to use previous solution as warm start
        
        Returns:
            Dictionary with simulation results
        """
        # Initialize storage
        X_traj = np.zeros((self.n_states, simulation_steps + 1))
        U_traj = np.zeros((self.n_controls, simulation_steps))
        costs = []
        solve_times = []
        
        X_traj[:, 0] = x0
        warm_start = None
        
        for k in range(simulation_steps):
            print(f"MPC step {k+1}/{simulation_steps}")
            
            # Get forecasts for current step
            if self.N_scenarios == 1:
                forecasts = forecast_generator(k)
                solution = self.solve(X_traj[:, k], forecasts=forecasts, warm_start=warm_start)
            else:
                scenario_forecasts = forecast_generator(k, multi_scenario=True)
                solution = self.solve(X_traj[:, k], scenario_forecasts=scenario_forecasts, warm_start=warm_start)
            
            if not solution['success']:
                print(f"Warning: Solver failed at step {k}")
                break
            
            # Apply first control
            u_k = self.get_first_control(solution)
            U_traj[:, k] = u_k
            
            # Simulate system (using actual dynamics, could add disturbances here)
            X_traj[:, k+1] = self.dynamics.discrete_dynamics_numpy(
                X_traj[:, k], u_k
            )
            
            # Store metrics
            costs.append(solution['cost'])
            solve_times.append(solution['solve_time'])
            
            # Prepare warm start for next iteration
            if use_warm_start:
                warm_start = self._extract_warm_start(solution)
        
        return {
            'X': X_traj,
            'U': U_traj,
            'costs': costs,
            'solve_times': solve_times
        }


    def _extract_warm_start(self, solution: Dict) -> Dict:
        """
        Extract warm start from previous solution (shift horizon).
        
        For multi-scenario: shifts the scenario tree by one timestep.
        The idea is to use the previous solution as initialization for the next solve.
        
        Args:
            solution: Solution dictionary from solve()
        
        Returns:
            Dictionary with warm start values
        """
        warm_start = {}
        
        if self.N_scenarios == 1:
            # Single scenario: simple shift
            X = solution['X']
            U = solution['U']
            
            # Shift states: drop first column, duplicate last column
            warm_start['X'] = np.hstack([X[:, 1:], X[:, -1:]])
            
            # Shift controls: drop first column, duplicate last column
            warm_start['U'] = np.hstack([U[:, 1:], U[:, -1:]])
            
        else:
            # Multi-scenario: more complex
            U_shared = solution['U_shared']
            U_scenarios = solution['U_scenarios']
            X_scenarios = solution['X_scenarios']
            
            # Shift shared controls
            # Old U_shared: [u_0, u_1, ..., u_{N_ctrl-1}]  shape: (14, N_ctrl)
            # New U_shared: [u_1, u_2, ..., u_{N_ctrl}]    shape: (14, N_ctrl)
            # Take columns 1 to N_ctrl from the first scenario's full control sequence
            
            if self.N_t_ctrl > 1:
                # Extract the next N_ctrl controls from first scenario
                # U_scenarios[0] has shape (14, N_pred), we want columns [1:N_ctrl+1]
                warm_start['U_shared'] = U_scenarios[0][:, 1:self.N_t_ctrl+1]
            else:
                # If N_t_ctrl = 1, just use second control from first scenario
                warm_start['U_shared'] = U_scenarios[0][:, 1:2]
            
            # Shift scenario-specific parts
            X_scenarios_shifted = []
            U_scenarios_specific_shifted = []
            
            for s in range(self.N_scenarios):
                X_s = X_scenarios[s]
                U_s_full = U_scenarios[s]
                
                # Shift states: drop first, duplicate last
                X_s_shifted = np.hstack([X_s[:, 1:], X_s[:, -1:]])
                X_scenarios_shifted.append(X_s_shifted)
                
                # For scenario-specific controls:
                # Extract the part after N_ctrl from shifted full trajectory
                # U_s_full has shape (14, N_pred)
                # We want the scenario-specific part: columns [N_ctrl+1:N_pred] + duplicate last
                
                if self.N_t_pred > self.N_t_ctrl:
                    n_specific = self.N_t_pred - self.N_t_ctrl
                    if U_s_full.shape[1] > self.N_t_ctrl + 1:
                        # Shift: take [N_ctrl+1:] and duplicate last
                        U_s_specific_shifted = np.hstack([
                            U_s_full[:, self.N_t_ctrl+1:],
                            U_s_full[:, -1:]
                        ])
                    else:
                        # Edge case: just duplicate the last column
                        U_s_specific_shifted = np.tile(U_s_full[:, -1:], (1, n_specific))
                    
                    U_scenarios_specific_shifted.append(U_s_specific_shifted)
                else:
                    # No scenario-specific controls
                    U_scenarios_specific_shifted.append(np.array([]).reshape(self.n_controls, 0))
            
            warm_start['X_scenarios'] = X_scenarios_shifted
            warm_start['U_scenarios_specific'] = U_scenarios_specific_shifted
        
        return warm_start