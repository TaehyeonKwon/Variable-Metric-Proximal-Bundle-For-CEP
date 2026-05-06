# algorithm.py
import pyomo.environ as pyo
import gc
from multiprocessing import Process, Queue
from parallel_worker import worker_process
from utils import setup_master_problem


def assign_scenarios(scenario_list, n_workers):
    assigned = [[] for _ in range(n_workers)]
    for i, w in enumerate(scenario_list):
        assigned[i % n_workers].append(w)
    return assigned


def proximal_bundle(instance, scenariopath, UserRunTimeConfig,
                    max_iter, tolerance, m_param, n_workers):

    master_model = setup_master_problem(instance, UserRunTimeConfig)
    

    opt_qp = pyo.SolverFactory('gurobi')
    opt_qp.options['Method']    = 2
    opt_qp.options['TimeLimit'] = 7200
    opt_qp.options['Crossover'] = 0       
    opt_qp.options['BarConvTol'] = 1e-6   

    scenario_list      = list(master_model.ScenarioActive)
    assigned           = assign_scenarios(scenario_list, n_workers)
    best_upper_bound   = float('inf')
    center_initialized = False
    history            = []

    print("\nStarting Proximal Bundle Benders Decomposition (Parallel)...")
    print(f"  Workers: {n_workers}, Scenarios: {len(scenario_list)}")
    for i, a in enumerate(assigned):
        print(f"  Worker {i+1}: {a}")

    input_queues = [Queue() for _ in range(n_workers)]
    output_queue = Queue()

    processes = []
    for i in range(n_workers):
        p = Process(
            target=worker_process,
            args=(scenariopath, UserRunTimeConfig, assigned[i],
                  input_queues[i], output_queue)
        )
        p.start()
        processes.append(p)

    import time
    print("\nWaiting for workers to initialize...")
    time.sleep(5)  

    print("All workers initialized.\n")

    try:
        for iteration in range(max_iter):
            print(f"\n[Iteration {iteration+1}]")

            res_m = opt_qp.solve(master_model, tee=False)
            tc_m  = res_m.solver.termination_condition
            if tc_m != pyo.TerminationCondition.optimal:
                master_model.write(f"master_iter{iteration+1}.lp",
                                   io_options={"symbolic_solver_labels": True})
                raise RuntimeError(f"Master solve failed: {tc_m}")

            x_k_gen    = {(n,g,i):   pyo.value(master_model.genInstalledCap[n,g,i])
                          for (n,g) in master_model.GeneratorsOfNode
                          for i in master_model.PeriodActive}
            x_k_trans  = {(n1,n2,i): pyo.value(master_model.transmissionInstalledCap[n1,n2,i])
                          for (n1,n2) in master_model.BidirectionalArc
                          for i in master_model.PeriodActive}
            x_k_storPW = {(n,b,i):   pyo.value(master_model.storPWInstalledCap[n,b,i])
                          for (n,b) in master_model.StoragesOfNode
                          for i in master_model.PeriodActive}
            x_k_storEN = {(n,b,i):   pyo.value(master_model.storENInstalledCap[n,b,i])
                          for (n,b) in master_model.StoragesOfNode
                          for i in master_model.PeriodActive}
            theta_k    = {w: pyo.value(master_model.theta[w])
                          for w in master_model.ScenarioActive}
            inv_cost_k = pyo.value(master_model.investcost)
            master_model.solutions.clear()

            for i, w_list in enumerate(assigned):
                for w in w_list:
                    input_queues[i].put(
                        (w, x_k_gen, x_k_trans, x_k_storPW, x_k_storEN)
                    )

            raw_results = {}
            for _ in scenario_list:
                msg = output_queue.get()
                if msg[0] == "ERROR":
                    _, w, tc = msg
                    raise RuntimeError(f"Sub solve failed for {w}: {tc}")
                _, w, cost_w, d_gen, d_trans, d_storPW, d_storEN = msg
                raw_results[w] = (cost_w, d_gen, d_trans, d_storPW, d_storEN)

            Q_w = {}
            for w in scenario_list:
                cost_w, d_gen, d_trans, d_storPW, d_storEN = raw_results[w]
                Q_w[w] = cost_w

                cut = master_model.theta[w] >= cost_w \
                    + sum(d_gen[n,g,i] *
                          (master_model.genInstalledCap[n,g,i] - x_k_gen[n,g,i])
                          for (n,g) in master_model.GeneratorsOfNode
                          for i in master_model.PeriodActive) \
                    + sum(d_trans[n1,n2,i] *
                          (master_model.transmissionInstalledCap[n1,n2,i] - x_k_trans[n1,n2,i])
                          for (n1,n2) in master_model.BidirectionalArc
                          for i in master_model.PeriodActive) \
                    + sum(d_storPW[n,b,i] *
                          (master_model.storPWInstalledCap[n,b,i] - x_k_storPW[n,b,i])
                          for (n,b) in master_model.StoragesOfNode
                          for i in master_model.PeriodActive) \
                    + sum(d_storEN[n,b,i] *
                          (master_model.storENInstalledCap[n,b,i] - x_k_storEN[n,b,i])
                          for (n,b) in master_model.StoragesOfNode
                          for i in master_model.PeriodActive)
                master_model.BendersCuts.add(cut)

            gc.collect()

            # --- 4. UB / LB ---
            actual_second_stage = sum(
                pyo.value(master_model.sceProbab[w]) * Q_w[w]
                for w in master_model.ScenarioActive)
            upper_bound       = inv_cost_k + actual_second_stage
            model_value_at_xk = inv_cost_k + sum(
                pyo.value(master_model.sceProbab[w]) * theta_k[w]
                for w in master_model.ScenarioActive)
            lower_bound = model_value_at_xk
            gap = abs(upper_bound - lower_bound) / max(abs(upper_bound), 1e-10)

            history.append({
                "iter":    iteration + 1,
                "LB":      lower_bound,
                "UB":      upper_bound,
                "best_UB": min(best_upper_bound, upper_bound),
                "gap":     gap,
                "rho":     pyo.value(master_model.rho),
                "Q_w":     dict(Q_w),
            })

            if not center_initialized:
                for k, v in x_k_gen.items():    master_model.x_bar_gen[k]    = v
                for k, v in x_k_trans.items():  master_model.x_bar_trans[k]  = v
                for k, v in x_k_storPW.items(): master_model.x_bar_storPW[k] = v
                for k, v in x_k_storEN.items(): master_model.x_bar_storEN[k] = v
                best_upper_bound   = upper_bound
                center_initialized = True
                print(f"  Init  | UB: {upper_bound:14.2f} | LB: {lower_bound:14.2f} "
                      f"| Gap: {gap*100:7.3f}% | Rho: {pyo.value(master_model.rho)}")
                continue

            print(f"  LB: {lower_bound:14.2f} | UB: {upper_bound:14.2f} "
                  f"| BestUB: {best_upper_bound:14.2f} | Gap: {gap*100:7.3f}% "
                  f"| Rho: {pyo.value(master_model.rho)}")

            if gap < tolerance:
                print("\n*** Converged! ***")
                break

            predicted_descent = best_upper_bound - model_value_at_xk
            actual_descent    = best_upper_bound - upper_bound
            

            if predicted_descent <= 1e-10:
                print("  -> Predicted descent ≈ 0, stopping.")
                break

            if actual_descent >= m_param * predicted_descent:
                print("  -> Serious Step")
                best_upper_bound = upper_bound
                for k, v in x_k_gen.items():    master_model.x_bar_gen[k]    = v
                for k, v in x_k_trans.items():  master_model.x_bar_trans[k]  = v
                for k, v in x_k_storPW.items(): master_model.x_bar_storPW[k] = v
                for k, v in x_k_storEN.items(): master_model.x_bar_storEN[k] = v
                master_model.rho = max(1e-8, pyo.value(master_model.rho) * 0.5) 
            else:
                print("  -> Null Step")
                master_model.rho = min(1e4, pyo.value(master_model.rho) * 2.0)

    finally:
        for q in input_queues:
            q.put("STOP")
        for p in processes:
            p.join()

    print(f"\nOptimization Finished. Best UB: {best_upper_bound:.2f}")
    return best_upper_bound, history