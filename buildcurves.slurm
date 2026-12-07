#!/bin/bash
#SBATCH --job-name=curves
#SBATCH --partition=milliways-int
#SBATCH --nodelist=milliways03

#SBATCH --array=0-63%64          # 64 tasks, at most 16 running at once
#SBATCH --nodes=1
#SBATCH --ntasks=1               # ONE process per array task
#SBATCH --cpus-per-task=1        # CAMB uses OpenMP threads; the rest of the script is single-threaded
#SBATCH --mem=4G                 # tiny: check with  sacct -j <jobid> --format=JobID,MaxRSS,Elapsed
#SBATCH --time=24:00:00          # per task; must be <= the partition's limit (sinfo -o "%P %l")
#SBATCH --output=./logs/%x_%A.out
#SBATCH --error=./logs/%x_%A.err
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=camilo.crisman98@gmail.com

echo -e "\n## Job started $(date +'%d-%m-%Y as %T') #####################\n"
echo "Running in directory: $(pwd)"
echo "Node: $(hostname)"
echo -e "\n## Active jobs $USER: \n"
squeue -a -u $USER 
echo -e "\n## Execution node: $(hostname -s) \n"

echo -e "\n## Submit dir:   $SLURM_SUBMIT_DIR \n"
echo -e "\n## Scratch:     $SCRATCH \n"
echo -e "\n## input:                $INP \n"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export DESIGN_M=11               # 2**10 = 1024 points in total
export CURVE_DIR=curves_4d

cd "$SLURM_SUBMIT_DIR"
source /home/camilo/miniconda3/bin/activate
conda activate cocoa

python -u build_curves.py

echo -e "\n## Job done: $(date +'%d-%m-%Y as %T') ########"