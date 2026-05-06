import pyomo.environ as pyo


def prepare_subproblem(instance_w):
    sub = instance_w

    sub.installedCapDefinitionGen.deactivate()
    sub.installedCapDefinitionStorEN.deactivate()
    sub.installedCapDefinitionStorPOW.deactivate()
    sub.installedCapDefinitionTrans.deactivate()

    for v in [sub.genInvCap, sub.transmisionInvCap,
              sub.storPWInvCap, sub.storENInvCap]:
        for idx in v:
            v[idx].fix(0.0)

    sub.investment_gen_cap.deactivate()
    sub.investment_trans_cap.deactivate()
    sub.investment_storage_power_cap.deactivate()
    sub.investment_storage_energy_cap.deactivate()
    sub.installed_gen_cap.deactivate()
    sub.installed_trans_cap.deactivate()
    sub.installed_storage_power_cap.deactivate()
    sub.installed_storage_energy_cap.deactivate()
    sub.power_energy_relate.deactivate()

    
    sub.fixed_gen    = pyo.Var(sub.GeneratorsOfNode, sub.PeriodActive,
                               domain=pyo.Reals, bounds=(0.0, 0.0))
    sub.fixed_trans  = pyo.Var(sub.BidirectionalArc, sub.PeriodActive,
                               domain=pyo.Reals, bounds=(0.0, 0.0))
    sub.fixed_storPW = pyo.Var(sub.StoragesOfNode, sub.PeriodActive,
                               domain=pyo.Reals, bounds=(0.0, 0.0))
    sub.fixed_storEN = pyo.Var(sub.StoragesOfNode, sub.PeriodActive,
                               domain=pyo.Reals, bounds=(0.0, 0.0))

    def fix_gen_rule(m, n, g, i):
        return m.genInstalledCap[n,g,i] <= m.fixed_gen[n,g,i]
    sub.FixGenConstraint = pyo.Constraint(
        sub.GeneratorsOfNode, sub.PeriodActive, rule=fix_gen_rule)

    def fix_trans_rule(m, n1, n2, i):
        return m.transmissionInstalledCap[n1,n2,i] <= m.fixed_trans[n1,n2,i]
    sub.FixTransConstraint = pyo.Constraint(
        sub.BidirectionalArc, sub.PeriodActive, rule=fix_trans_rule)

    def fix_storPW_rule(m, n, b, i):
        return m.storPWInstalledCap[n,b,i] <= m.fixed_storPW[n,b,i]
    sub.FixStorPWConstraint = pyo.Constraint(
        sub.StoragesOfNode, sub.PeriodActive, rule=fix_storPW_rule)

    def fix_storEN_rule(m, n, b, i):
        return m.storENInstalledCap[n,b,i] <= m.fixed_storEN[n,b,i]
    sub.FixStorENConstraint = pyo.Constraint(
        sub.StoragesOfNode, sub.PeriodActive, rule=fix_storEN_rule)

    # --- dual suffix ---
    if not hasattr(sub, 'dual'):
        sub.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)

    return sub


def setup_subproblem_for_scenario(sub_instances, scenario_w):
    return sub_instances[scenario_w]


def setup_master_problem(inst, user_cfg):
    master = inst.clone()

    master.FlowBalance.deactivate()
    master.maxGenProduction.deactivate()
    master.ramping.deactivate()
    master.storage_energy_balance.deactivate()
    master.storage_seasonal_net_zero_balance.deactivate()
    master.storage_operational_cap.deactivate()
    master.storage_power_discharg_cap.deactivate()
    master.storage_power_charg_cap.deactivate()
    master.hydro_gen_limit.deactivate()
    master.transmission_cap.deactivate()
    if user_cfg.get("EMISSION_CAP", False) and hasattr(master, "emission_cap"):
        master.emission_cap.deactivate()

    for v in [master.genOperational, master.storOperational,
              master.transmisionOperational, master.storCharge,
              master.storDischarge, master.loadShed]:
        for idx in v:
            v[idx].fix(0.0)

    master.theta = pyo.Var(master.ScenarioActive, domain=pyo.Reals,
                           bounds=(0.0, None))

    # master.rho = pyo.Param(initialize=1.0, mutable=True)
    master.rho = pyo.Param(initialize=0.001, mutable=True)
    
    master.x_bar_gen    = pyo.Param(master.GeneratorsOfNode, master.PeriodActive,
                                    initialize=0.0, mutable=True)
    master.x_bar_trans  = pyo.Param(master.BidirectionalArc, master.PeriodActive,
                                    initialize=0.0, mutable=True)
    master.x_bar_storPW = pyo.Param(master.StoragesOfNode, master.PeriodActive,
                                    initialize=0.0, mutable=True)
    master.x_bar_storEN = pyo.Param(master.StoragesOfNode, master.PeriodActive,
                                    initialize=0.0, mutable=True)

    master.Obj.deactivate()
    
    def master_qp_obj_rule(m):
        first_stage     = m.investcost
        expected_second = sum(m.sceProbab[w] * m.theta[w]
                              for w in m.ScenarioActive)
        
        prox_gen    = sum(max(pyo.value(m.genInvCost[g,i]), 1.0) * (m.genInstalledCap[n,g,i] - m.x_bar_gen[n,g,i])**2
                          for (n,g) in m.GeneratorsOfNode
                          for i in m.PeriodActive)
                          
        prox_trans  = sum(max(pyo.value(m.transmissionInvCost[n1,n2,i]), 1.0) * (m.transmissionInstalledCap[n1,n2,i] - m.x_bar_trans[n1,n2,i])**2
                          for (n1,n2) in m.BidirectionalArc
                          for i in m.PeriodActive)
                          
        prox_storPW = sum(max(pyo.value(m.storPWInvCost[b,i]), 1.0) * (m.storPWInstalledCap[n,b,i] - m.x_bar_storPW[n,b,i])**2
                          for (n,b) in m.StoragesOfNode
                          for i in m.PeriodActive)
                          
        prox_storEN = sum(max(pyo.value(m.storENInvCost[b,i]), 1.0) * (m.storENInstalledCap[n,b,i] - m.x_bar_storEN[n,b,i])**2
                          for (n,b) in m.StoragesOfNode
                          for i in m.PeriodActive)
                          
        return first_stage + expected_second + (m.rho / 2.0) * (
            prox_gen + prox_trans + prox_storPW + prox_storEN)

    master.MasterObj = pyo.Objective(rule=master_qp_obj_rule, sense=pyo.minimize)
    master.BendersCuts = pyo.ConstraintList()

    return master


def compute_scenario_cost(sub, w):
    return pyo.value(sub.Obj)