#!/bin/bash
#SBATCH -J "de_qiskit_job"
#SBATCH --account=YOUR_ACCOUNT   # change to your cluster allocation
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=50
#SBATCH --cpus-per-task=1
#SBATCH --time=02:30:00
#SBATCH -o stdout.%J.out
#SBATCH -e stderr.%J.err

# Print job information
echo "=== Job Information ==="
echo "Launched at $(date)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node list: ${SLURM_NODELIST}"
echo "Submit dir.: ${SLURM_SUBMIT_DIR}"
echo "Number of tasks: ${SLURM_NTASKS}"
echo "Tasks per node: ${SLURM_NTASKS_PER_NODE}"
echo "CPUs per task: ${SLURM_CPUS_PER_TASK}"

# Load modules
module purge
module load intel/2023a

# Activate Conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate qiskit

# Run the Python script (note: removed mpiexec since we're using workers)
python de_run.py

# Check exit status
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "Job failed with exit code: $EXIT_CODE"
    exit $EXIT_CODE
fi

echo "=== Job completed at $(date) ==="
conda deactivate