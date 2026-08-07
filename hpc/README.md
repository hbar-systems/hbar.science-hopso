# Distributed HOPSO (MPI + SLURM)

The version of HOPSO used for the large VQE runs on an HPC cluster. Each MPI rank owns
a subset of the independent optimization runs; results are written to HDF5 keyed by the
SLURM job ID so concurrent jobs never collide.

Contributed by Ijaz Ahamed Mohammad.

## Files

| file | role |
|---|---|
| `hopso_mpi4py.py` | Baseline MPI implementation. Ranks run independently and write their own HDF5 datasets. |
| `hopso_kill.py` | Adds a numerical-robustness guard: a particle whose amplitude update drives `arccos` out of domain produces an invalid `theta`, and is "killed" — its energy is set to infinity so it is excluded from the global best rather than poisoning the swarm with NaN. Uses `comm.Split` to give each run its own communicator. |
| `hopso_kill_internode.py` | Same guard, plus `MPI.COMM_TYPE_SHARED` node-local communicators so the swarm is split along the actual node topology instead of a flat rank list. |
| `hopso_result_handler.py` | HDF5 writing, SLURM job-ID resolution, output directory layout. |
| `hopso_result_analyser_tools.py` | Load a run back out of HDF5: energies, global-best history, velocity magnitudes. |
| `run.py` | Entry point — wires the cost function to the optimizer under MPI. |
| `job_script.slurm` | SLURM submission script for the HOPSO runs. |
| `cost_function_8qlih.py` | The 8-qubit LiH Hamiltonian used as the benchmark objective. |
| `de_run.py`, `de_job_script.slurm` | Differential-evolution comparison runs on the same objective. |

## Requirements

Beyond the base package:

```bash
pip install mpi4py h5py "qiskit>=1.0,<3.0"
```

`mpi4py` needs a working MPI installation (OpenMPI or MPICH) and is normally provided by
the cluster's module system rather than pip. Load it before installing:

```bash
module load openmpi
pip install mpi4py
```

## Running

Locally, for a smoke test:

```bash
mpirun -n 4 python run.py
```

On a SLURM cluster. The shipped `job_script.slurm` requests **2 nodes / 80 tasks** on a
`short` partition with a 2.5-hour wall time, against a specific project allocation. You
must change `--account` to your own allocation, and the partition name to one that exists
on your cluster, before it will run:

```bash
sbatch job_script.slurm
```

Results land in `results/` as HDF5 files tagged with the SLURM job ID. Read them back
with:

```python
from hopso_result_analyser_tools import load_run

final_energy, gbest_history, final_position, velocity_history = load_run(
    run_idx=0, job_id="123456", save_dir="results"
)
```

## Note

These scripts are archival — they are the code as run for the cluster experiments,
including hard-coded paths and cluster-specific settings in the SLURM headers. Read them
before submitting; they are not a general-purpose distributed optimizer.
