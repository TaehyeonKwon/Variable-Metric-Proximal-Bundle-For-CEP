# Variable Metric PBM for Capacity Expansion

Code for *A Variable Metric Proximal Bundle Method for Multi-Period Capacity Expansion Models* (T. Kwon, Penn State, IE585 Final Project, 2026).

## Requirements
Python 3.10+, Gurobi 10.0+ (license required), Pyomo.

## Run
```bash
sbatch main.sh
```
Runs EF, standard BD, and PBM on Reduced EMPIRE with 5/10/20 scenarios under a 7200s time limit. Results in `results/`.
