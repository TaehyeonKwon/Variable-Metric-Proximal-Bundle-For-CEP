# split_scenarios.py
import pandas as pd
import os

def split_stochastic_files(scenariopath, scenario_list):
    
    files = [
        "Stochastic_ElectricLoadRaw.tab",
        "Stochastic_StochasticAvailability.tab",
        "Stochastic_HydroGenMaxSeasonalProduction.tab",
    ]
    sce_col = "Scenario"

    for w in scenario_list:
        out_dir = os.path.join(scenariopath, w)
        os.makedirs(out_dir, exist_ok=True)

    for filename in files:
        filepath = os.path.join(scenariopath, filename)
        df = pd.read_csv(filepath, sep="\t")

        for w in scenario_list:
            df_w = df[df[sce_col] == w].copy()
            df_w[sce_col] = "scenario1"
            out_path = os.path.join(scenariopath, w, filename)
            df_w.to_csv(out_path, sep="\t", index=False)

    print(f"Split done: {len(scenario_list)} scenarios → {scenariopath}/<scenario_w>/")