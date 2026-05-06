import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 300,       
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'  
})

RESULT_DIR = 'results'
TIME_LIMIT = 7200

def load_all_results(result_dir):
    data = []
    for filename in os.listdir(result_dir):
        if not filename.endswith('.json'):
            continue
            
        filepath = os.path.join(result_dir, filename)
        with open(filepath, 'r') as f:
            res = json.load(f)
            
        alg = res.get('algorithm', 'unknown').lower()
        if alg == 'bundle': alg_name = 'PBM'
        elif alg == 'ef': alg_name = 'EF'
        elif alg == 'benders': alg_name = 'BD'
        else: alg_name = alg.upper()
            
        scen = res.get('scenarios', 0)
        seed = res.get('seed', 0)
        time = res.get('solve_time_sec', TIME_LIMIT)
        history = res.get('history', [])
        
        iters = len(history) if history else 0
        final_gap = history[-1].get('gap', 1.0) if history else 1.0
        
        status = 'Optimal'
        if time >= TIME_LIMIT:
            status = 'Time Limit'
        if alg_name == 'EF' and scen >= 20 and iters == 0:
            status = 'Out of Memory'
            
        data.append({
            'Algorithm': alg_name,
            'Scenarios': scen,
            'Seed': seed,
            'Time(s)': time,
            'Iterations': iters,
            'Gap(%)': final_gap * 100,
            'Status': status,
            'history': history 
        })
        
    return pd.DataFrame(data)

def generate_latex_table(df):
    print("\n" + "="*60)
    print(" Table 1: Computational Performance (with Solved Count)")
    print("="*60)
    
    scen_order = [5, 10, 20]
    alg_order = ['EF', 'BD', 'PBM']
    
    table_data = []
    for scen in scen_order:
        for alg in alg_order:
            subset = df[(df['Scenarios'] == scen) & (df['Algorithm'] == alg)]
            
            if subset.empty:
                table_data.append([scen, alg, '0/0', 'N/A', '-', '-'])
                continue
                
            total_seeds = len(subset)
            solved_seeds = len(subset[subset['Status'] == 'Optimal'])
            solved_str = f"{solved_seeds}/{total_seeds}"
            
            avg_time = subset['Time(s)'].mean()
            avg_iter = subset['Iterations'].mean()
            avg_gap = subset['Gap(%)'].mean()
            
            if solved_seeds == 0:
                table_data.append([scen, alg, solved_str, 'Time Limit', f"{avg_iter:.0f}", f"> {avg_gap:.1f}"])
            elif solved_seeds < total_seeds:
                table_data.append([scen, alg, solved_str, f"{avg_time:.1f}*", f"{avg_iter:.0f}", f"{avg_gap:.3f}"])
            else:
                table_data.append([scen, alg, solved_str, f"{avg_time:.1f}", f"{avg_iter:.0f}", f"{avg_gap:.3f}"])
                
    res_df = pd.DataFrame(table_data, columns=['Scenarios', 'Method', 'Solved', 'Time (s)', 'Iterations', 'Gap (%)'])
    print(res_df.to_latex(index=False, column_format='c|c|c|c|c|c'))
    print("\nNote: '*' indicates that the average time includes instances that hit the time limit (7200s).")

def plot_convergence(df, target_scen=20):
    subset = df[(df['Scenarios'] == target_scen) & (df['Algorithm'].isin(['BD', 'PBM']))]
    
    if subset.empty:
        print(f"Convergence plot: No data for Scenario {target_scen}.")
        return

    plt.figure(figsize=(7, 4.5))
    
    colors = {'PBM': '#1f77b4', 'BD': '#ff7f0e'}
    styles = {'UB': '-', 'LB': '--'}
    
    seed_to_plot = subset['Seed'].iloc[0]
    plot_data = subset[subset['Seed'] == seed_to_plot]
    
    max_y_limit = 0 
    
    for _, row in plot_data.iterrows():
        alg = row['Algorithm']
        hist = row['history']
        if not hist: continue
            
        iters = [h['iter'] for h in hist]
        ubs = [h.get('UB', h.get('upper_bound')) for h in hist]
        lbs = [h.get('LB', h.get('lower_bound')) for h in hist]
        
        lbs = [max(val, 1e11) for val in lbs]
        
        plt.plot(iters, ubs, label=f'{alg} Upper Bound', 
                 color=colors[alg], linestyle=styles['UB'], linewidth=2)
        plt.plot(iters, lbs, label=f'{alg} Lower Bound', 
                 color=colors[alg], linestyle=styles['LB'], linewidth=2.5)

        if len(ubs) > 1:
            max_y_limit = max(max_y_limit, ubs[1])

    plt.yscale('log')
    
    if max_y_limit > 0:
        plt.ylim(top=max_y_limit * 1.5)
        plt.ylim(bottom=1e11) 

    plt.xlabel('Iterations')
    plt.ylabel('Objective Value (Log Scale)')
    plt.title(f'Convergence Trajectory Comparison ({target_scen} Scenarios)')
    
    plt.legend(loc='upper right', framealpha=0.9)
    plt.grid(True, which="both", linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig('fig_convergence.png')
    print("Saved 'fig_convergence.png'")
    plt.close()

def plot_stability(df):
    subset = df[df['Algorithm'] == 'PBM'].copy()
    if subset.empty:
        return
        
    plt.figure(figsize=(6, 4))
    
    sns.boxplot(x='Scenarios', y='Time(s)', data=subset, 
                width=0.4, color='lightgray', showmeans=True,
                meanprops={"marker":"o", "markerfacecolor":"white", "markeredgecolor":"black"})
    sns.stripplot(x='Scenarios', y='Time(s)', data=subset, 
                  color='black', alpha=0.5, size=4, jitter=True)

    plt.xlabel('Number of Scenarios')
    plt.ylabel('Solve Time (Seconds)')
    plt.title('Distribution of PBM Solve Times Across Random Seeds')
    plt.grid(True, axis='y', linestyle=':', alpha=0.7)
    
    plt.savefig('fig_stability.png')
    print("Saved 'fig_stability.png'")
    plt.close()
    
    
def plot_ablation_comparison(df, target_scen=20):
    subset = df[(df['Scenarios'] == target_scen) & (df['Algorithm'].isin(['PBM', 'STDBUNDLE']))]
    
    if subset.empty or len(subset['Algorithm'].unique()) < 2:
        print(f"Ablation plot: Missing data for comparison at Scenario {target_scen}.")
        return

    plt.figure(figsize=(7, 4.5))
    
    seed_to_plot = subset['Seed'].iloc[0]
    plot_data = subset[subset['Seed'] == seed_to_plot]
    
    for alg in ['STDBUNDLE', 'PBM']:
        row = plot_data[plot_data['Algorithm'] == alg]
        if row.empty: continue
        
        hist = row.iloc[0]['history']
        iters = [h['iter'] for h in hist]
        gaps = [h.get('gap', 1.0) for h in hist]
        
        label_name = 'Proposed PBM (Variable Metric)' if alg == 'PBM' else 'Standard PBM (Unit Metric)'
        color = '#1f77b4' if alg == 'PBM' else '#d62728'
        ls = '-' if alg == 'PBM' else '--'
        
        plt.plot(iters, gaps, label=label_name, color=color, linestyle=ls, linewidth=2)

    plt.yscale('log')
    plt.xlabel('Iterations')
    plt.ylabel('Optimality Gap (Log Scale)')
    plt.title(f'Ablation Study: Impact of Variable Metric ({target_scen} Scenarios)')
    plt.legend(loc='best')
    plt.grid(True, which="both", linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig('fig_ablation_pbm.png')
    print("Saved 'fig_ablation_pbm.png'")
    plt.close()

    avg_pbm = df[(df['Algorithm'] == 'PBM') & (df['Scenarios'] == target_scen)]['Iterations'].mean()
    avg_std = df[(df['Algorithm'] == 'STDBUNDLE') & (df['Scenarios'] == target_scen)]['Iterations'].mean()
    
    gap_pbm = df[(df['Algorithm'] == 'PBM') & (df['Scenarios'] == target_scen)]['Gap(%)'].mean()
    gap_std = df[(df['Algorithm'] == 'STDBUNDLE') & (df['Scenarios'] == target_scen)]['Gap(%)'].mean()

    if avg_std > 0:
        print(f"\n--- Statistical Evidence for Ablation Study ({target_scen} Scenarios) ---")
        print(f"Avg Iterations (Standard PBM): {avg_std:.1f}")
        print(f"Avg Iterations (Proposed PBM): {avg_pbm:.1f}")
        print(f"Convergence Acceleration: {(1 - avg_pbm/avg_std)*100:.1f}% faster")
        print(f"--- Gap Analysis ---")
        print(f"Mean Final Gap (Standard PBM): {gap_std:.3f}%")
        print(f"Mean Final Gap (Proposed PBM): {gap_pbm:.3f}%")

if __name__ == "__main__":
    if not os.path.exists(RESULT_DIR):
        print(f"Directory '{RESULT_DIR}' not found.")
    else:
        df_results = load_all_results(RESULT_DIR)
        if not df_results.empty:
            generate_latex_table(df_results)
            plot_convergence(df_results, target_scen=20)
            plot_stability(df_results)
            plot_ablation_comparison(df_results, target_scen=20) 
        else:
            print("No JSON files found to process.")