#!/bin/bash
#SBATCH -J "pso_qiskit_job"
#SBATCH --account=YOUR_ACCOUNT   # change to your cluster allocation
#SBATCH --partition=short
#SBATCH --nodes=2
#SBATCH --ntasks=80
#SBATCH --cpus-per-task=1
#SBATCH --time=02:30:00
#SBATCH -o stdout.%J.out
#SBATCH -e stderr.%J.err

# Print start time and job information
echo "=== Job Information ===="
echo "Launched at $(date)"
echo "Job ID: ${SLURM_JOBID}"
echo "Node list: ${SLURM_NODELIST}"
echo "Submit dir.: ${SLURM_SUBMIT_DIR}"
echo "Number of tasks: ${SLURM_NTASKS}"

# Load modules
module purge
module load intel/2023a
module load mpi/2021.8.0

# Activate Conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate qiskit

# Set environment variables for Intel MPI
export I_MPI_DEBUG=4
export UCX_LOG_LEVEL=error
export I_MPI_PMI_LIBRARY=/usr/lib64/libpmi.so

# Create results directory
mkdir -p results

echo "=== Starting MPI Run at $(date) ==="

# Use mpiexec with specific parameters for Intel MPI
mpiexec.hydra -n ${SLURM_NTASKS} \
    -ppn ${SLURM_NTASKS} \
    -genv I_MPI_DEBUG=4 \
    -genv I_MPI_PIN=1 \
    python run.py

# Check exit status
EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "Job failed with exit code: $EXIT_CODE"
    exit $EXIT_CODE
fi

echo "=== Job completed at $(date) ==="
conda deactivate
