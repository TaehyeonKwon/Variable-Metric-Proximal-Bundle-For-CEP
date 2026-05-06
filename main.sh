#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32GB
#SBATCH --time=12:00:00        
#SBATCH --job-name=empire_opt
#SBATCH --output=logs/empire_%A_%a.out
#SBATCH --error=logs/empire_%A_%a.err
#SBATCH --account=open
#SBATCH --array=1-270          

USER_ID="tzk5446"
PROJECT_DIR="/storage/group/azs7266/default/${USER_ID}/PlasmoNN/EMPIRE_proximal"
RESULTS_DIR="${PROJECT_DIR}/results"
LOGS_DIR="${PROJECT_DIR}/logs"

source ~/.bashrc
conda activate myenv
module load gurobi/10.0.3
export GUROBI_HOME=/storage/icds/RISE/sw8/gurobi/gurobi1003/linux64
export GRB_LICENSE_FILE=/storage/icds/RISE/sw8/gurobi/gurobi1003/linux64/license/gurobi.lic
export PATH=$GUROBI_HOME/bin:$PATH
export LD_LIBRARY_PATH=$GUROBI_HOME/lib:$LD_LIBRARY_PATH

cd "$PROJECT_DIR"
mkdir -p "$RESULTS_DIR" "$LOGS_DIR"

ALGOS=("ef" "benders" "bundle")
SCENARIOS=(5 10 20)
NUM_SEEDS=30

TASK_ID=$((SLURM_ARRAY_TASK_ID - 1))
SEED_VAL=$(( (TASK_ID % NUM_SEEDS) + 1 ))
SCEN_IDX=$(( (TASK_ID / NUM_SEEDS) % 3 ))
ALGO_IDX=$(( TASK_ID / (NUM_SEEDS * 3) ))

CURRENT_ALGO=${ALGOS[$ALGO_IDX]}
CURRENT_SCEN=${SCENARIOS[$SCEN_IDX]}

if [ "$CURRENT_ALGO" == "ef" ]; then
    WORKERS=1
else
    WORKERS=$CURRENT_SCEN
fi

echo "============================================================"
echo "  Job Array ID: ${SLURM_ARRAY_TASK_ID}"
echo "  Algorithm:    ${CURRENT_ALGO}"
echo "  Scenarios:    ${CURRENT_SCEN}"
echo "  Workers:      ${WORKERS}"
echo "  Random Seed:  ${SEED_VAL}"
echo "  Node:         $(hostname)"
echo "  Started:      $(date)"
echo "============================================================"

python main.py --algo $CURRENT_ALGO --scen $CURRENT_SCEN --seed $SEED_VAL --workers $WORKERS

echo ""
echo "Finished: $(date)"
echo "============================================================"