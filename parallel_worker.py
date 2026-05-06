# parallel_worker.py
import pyomo.environ as pyo
from multiprocessing import Process, Queue
from empire_decomp import run_empire_single_scenario_decomp
from utils import prepare_subproblem, compute_scenario_cost


def worker_process(scenariopath, cfg, my_scenarios, input_q, output_q):
    sub_dict = {}
    opt_dict = {}

    for w in my_scenarios:
        raw         = run_empire_single_scenario_decomp(scenariopath, cfg, w)
        sub_dict[w] = prepare_subproblem(raw)
        opt_dict[w] = pyo.SolverFactory('gurobi_persistent')
        opt_dict[w].options['Method']    = 1
        opt_dict[w].options['TimeLimit'] = 7200
        opt_dict[w].options['Threads']   = 1
        opt_dict[w].set_instance(sub_dict[w])
        print(f"  [Worker] built sub for {w}", flush=True)

    while True:
        msg = input_q.get()

        if msg == "STOP":
            break

        w, x_k_gen, x_k_trans, x_k_storPW, x_k_storEN = msg
        sub = sub_dict[w]
        opt = opt_dict[w]

        
        for k, val in x_k_gen.items():
            sub.fixed_gen[k].setlb(val)
            sub.fixed_gen[k].setub(val)
            opt.update_var(sub.fixed_gen[k])
            
        for k, val in x_k_trans.items():
            sub.fixed_trans[k].setlb(val)
            sub.fixed_trans[k].setub(val)
            opt.update_var(sub.fixed_trans[k])
            
        for k, val in x_k_storPW.items():
            sub.fixed_storPW[k].setlb(val)
            sub.fixed_storPW[k].setub(val)
            opt.update_var(sub.fixed_storPW[k])
            
        for k, val in x_k_storEN.items():
            sub.fixed_storEN[k].setlb(val)
            sub.fixed_storEN[k].setub(val)
            opt.update_var(sub.fixed_storEN[k])

        res = opt.solve(save_results=False, load_solutions=True)
        tc  = res.solver.termination_condition
        if tc != pyo.TerminationCondition.optimal:
            output_q.put(("ERROR", w, str(tc)))
            continue

        cost_w = compute_scenario_cost(sub, w)

        d_gen    = {(n,g,i): -abs(sub.dual[sub.FixGenConstraint[n,g,i]])
                    for (n,g) in sub.GeneratorsOfNode
                    for i in sub.PeriodActive}
        d_trans  = {(n1,n2,i): -abs(sub.dual[sub.FixTransConstraint[n1,n2,i]])
                    for (n1,n2) in sub.BidirectionalArc
                    for i in sub.PeriodActive}
        d_storPW = {(n,b,i): -abs(sub.dual[sub.FixStorPWConstraint[n,b,i]])
                    for (n,b) in sub.StoragesOfNode
                    for i in sub.PeriodActive}
        d_storEN = {(n,b,i): -abs(sub.dual[sub.FixStorENConstraint[n,b,i]])
                    for (n,b) in sub.StoragesOfNode
                    for i in sub.PeriodActive}

        output_q.put(("OK", w, cost_w, d_gen, d_trans, d_storPW, d_storEN))