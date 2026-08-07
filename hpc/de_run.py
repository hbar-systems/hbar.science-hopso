# -*- coding: utf-8 -*-
"""
Created on Sun Nov 10 18:34:04 2024

@author: mirac
"""

import numpy as np
from scipy.optimize import differential_evolution
import h5py
import os
from cost_function_8qlih import cost_fn_8qlih

import time
from pathlib import Path

# Create results directory if it doesn't exist
Path("results").mkdir(exist_ok=True)



# Problem setup
dimension = 80
bounds = [(-np.pi, np.pi)] * dimension

# Start timing
start_time = time.time()

# Run optimization
result = differential_evolution(
    func=cost_fn_8qlih,
    bounds=bounds,
    maxiter=10000,
    popsize=1,
    workers=50,
    polish=True,
    updating='deferred'
)
# Print execution time
print(f"Execution time: {time.time() - start_time:.2f} seconds")

# Get job ID and save results
job_id = os.environ.get('SLURM_JOB_ID', 'no_jobid')
with h5py.File(f'results/results_{job_id}.h5', 'w') as f:
        f.create_dataset('function_value', data=result.fun)
        f.create_dataset('n_evaluations', data=result.nfev)