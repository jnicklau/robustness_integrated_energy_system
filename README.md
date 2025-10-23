# Robustness Integrated Energy System

Optimization framework for integrated energy systems with robustness considerations.

## Project Structure

```
├── energy_model/              # Energy system optimization
│   ├── em_params.py          # System parameters
│   ├── em_forecasts.py       # Forecast generation
│   ├── em_constraints.py     # Optimization constraints
│   ├── em_costs.py           # Cost functions
│   ├── em_dynamics.py        # System dynamics
│   ├── em_solving.py         # Solver interface
│   ├── em_risk_metrics.py    # Risk metrics (CVaR)
│   └── integrated_energy_system_optimization.py  # Main script
└── README.md
```

## Installation

```bash
conda env create -f environment.yml
conda activate robustness_m
```

## Usage

```bash
cd energy_model
python integrated_energy_system_optimization.py
```

## MLflow Tracking

Start MLflow server:
```bash
mlflow ui --workers 1
```

Access UI at: http://localhost:5000