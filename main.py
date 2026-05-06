
# main.py
import argparse
import json
import time
import os

from empire import run_empire, run_empire_single_scenario
from empire_decomp import run_empire_decomp, run_empire_single_scenario_decomp
from split_scenarios import split_stochastic_files
from scenario_random import generate_random_scenario
from datetime import datetime
from algorithm import proximal_bundle
from benders import plain_benders
from yaml import safe_load
import pyomo.environ as pyo


def scenario_generator(UserRunTimeConfig, SEED):
    version          = UserRunTimeConfig["version"]
    Horizon          = UserRunTimeConfig["Horizon"]
    NoOfScenarios    = UserRunTimeConfig["NoOfScenarios"]
    lengthRegSeason  = UserRunTimeConfig["lengthRegSeason"]
    lengthPeakSeason = UserRunTimeConfig["lengthPeakSeason"]
    fix_sample       = UserRunTimeConfig["fix_sample"]
    LOADCHANGEMODULE = UserRunTimeConfig["LOADCHANGEMODULE"]
    filter_make      = UserRunTimeConfig["filter_make"]
    filter_use       = UserRunTimeConfig["filter_use"]
    n_cluster        = UserRunTimeConfig["n_cluster"]
    moment_matching  = UserRunTimeConfig["moment_matching"]
    n_tree_compare   = UserRunTimeConfig["n_tree_compare"]

    regular_seasons     = ["winter", "spring", "summer", "fall"]
    LeapYearsInvestment = 5
    time_format         = "%d/%m/%Y %H:%M"
    north_sea           = version in ["europe_v51", "europe_reduced_v51"]

    if version in ["europe_v51", "europe_reduced_v51"]:
        dict_countries = {"AT": "Austria", "BA": "BosniaH", "BE": "Belgium",
                          "BG": "Bulgaria", "CH": "Switzerland", "CZ": "CzechR",
                          "DE": "Germany", "DK": "Denmark", "EE": "Estonia",
                          "ES": "Spain", "FI": "Finland", "FR": "France",
                          "GB": "GreatBrit.", "GR": "Greece", "HR": "Croatia",
                          "HU": "Hungary", "IE": "Ireland", "IT": "Italy",
                          "LT": "Lithuania", "LU": "Luxemb."}
    else:
        dict_countries = {"DE": "Germany", "DK": "Denmark", "FR": "France"}

    tab_file_path      = 'Data handler/' + version + '/seed_' + str(SEED) + '_' + str(NoOfScenarios)
    scenario_data_path = 'Data handler/' + version + '/ScenarioData'
    Period             = [i + 1 for i in range(int((Horizon - 2020) / LeapYearsInvestment))]

    generate_random_scenario(
        filepath           = scenario_data_path,
        tab_file_path      = tab_file_path,
        scenarios          = NoOfScenarios,
        seasons            = regular_seasons,
        Periods            = len(Period),
        regularSeasonHours = lengthRegSeason,
        peakSeasonHours    = lengthPeakSeason,
        dict_countries     = dict_countries,
        time_format        = time_format,
        filter_make        = filter_make,
        filter_use         = filter_use,
        n_cluster          = n_cluster,
        moment_matching    = moment_matching,
        n_tree_compare     = n_tree_compare,
        fix_sample         = fix_sample,
        north_sea          = north_sea,
        LOADCHANGEMODULE   = LOADCHANGEMODULE,
        seed               = SEED,
    )

    return tab_file_path


def main():
    parser = argparse.ArgumentParser(description="Run EMPIRE Optimization")
    parser.add_argument('--algo', type=str, required=True,
                        choices=['ef', 'benders', 'bundle'])
    parser.add_argument('--scen', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=None,
                        help="병렬 워커 수. 기본값: 시나리오 수와 동일")
    args = parser.parse_args()

    UserRunTimeConfig = safe_load(open("config_run.yaml"))
    UserRunTimeConfig["NoOfScenarios"] = args.scen
    

    # 워커 수 결정 (시나리오 수를 넘으면 의미 없음)
    n_workers = args.workers if args.workers else args.scen
    UserRunTimeConfig["_n_workers"] = n_workers
    
    # --- 1. 시나리오 생성 ---
    scenariopath = scenario_generator(UserRunTimeConfig, args.seed)
    print(f"Scenarios generated at: {scenariopath} with Seed {args.seed}")

    scenario_list = [f"scenario{i+1}" for i in range(args.scen)]

    # --- 2. 시나리오별 파일 분리 (폴더 없을 때만) ---
    first_sce_dir = os.path.join(scenariopath, scenario_list[0])
    if not os.path.exists(first_sce_dir):
        print("Splitting stochastic files by scenario...")
        split_stochastic_files(scenariopath, scenario_list)
    else:
        print("Scenario folders already exist, skipping split.")
    
    # --- 4. 알고리즘 실행 ---
    start_time   = time.time()
    results_data = {
        "algorithm":      args.algo,
        "scenarios":      args.scen,
        "seed":           args.seed,
        "n_workers":      n_workers,
        "history":        [],
        "best_obj":       None,
        "solve_time_sec": 0,
    }

    max_iter  = 100
    tolerance = 1e-4

    if args.algo == 'bundle':
        print("Building master instance...")
        base_model, data = run_empire_decomp(scenariopath, UserRunTimeConfig)
        instance = base_model.create_instance(data)
        instance.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
        best_ub, history = proximal_bundle(
            instance, scenariopath, UserRunTimeConfig,
            max_iter, tolerance, m_param=0.2, n_workers=n_workers
        )
        results_data["best_obj"] = best_ub
        results_data["history"]  = history

    elif args.algo == 'benders':
        print("Building master instance...")
        base_model, data = run_empire_decomp(scenariopath, UserRunTimeConfig)
        instance = base_model.create_instance(data)
        instance.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
        best_ub, history = plain_benders(
            instance, scenariopath, UserRunTimeConfig,
            max_iter, tolerance, n_workers=n_workers
        )
        results_data["best_obj"] = best_ub
        results_data["history"]  = history

    elif args.algo == 'ef':
        print("Building master instance...")
        base_model, data = run_empire(scenariopath, UserRunTimeConfig)
        instance = base_model.create_instance(data)
        instance.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
        print(f"Solving EF for {args.scen} scenarios (Seed {args.seed})...")
        opt_ef = pyo.SolverFactory('gurobi')
        opt_ef.options['Method']    = 2
        opt_ef.options['TimeLimit'] = 7200
        res_ef = opt_ef.solve(instance, tee=True)
        tc = res_ef.solver.termination_condition
        if tc == pyo.TerminationCondition.optimal:
            results_data["best_obj"] = pyo.value(instance.Obj)
            results_data["history"]  = [{"iter": 1, "gap": 0.0,
                                          "LB": results_data["best_obj"],
                                          "UB": results_data["best_obj"]}]
        elif tc == pyo.TerminationCondition.maxTimeLimit:
            print("Time Limit Reached for EF!")
            results_data["best_obj"] = "TimeOut"
        else:
            results_data["best_obj"] = "OOM or Failed"

    results_data["solve_time_sec"] = time.time() - start_time

    os.makedirs("results", exist_ok=True)
    filename = f"results/result_{args.algo}_scen{args.scen}_seed{args.seed}.json"
    with open(filename, 'w') as f:
        json.dump(results_data, f, indent=4)
    print(f"\nResults saved to {filename}")


if __name__ == "__main__":
    main()