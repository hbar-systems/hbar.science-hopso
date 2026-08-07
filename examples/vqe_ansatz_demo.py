# -*- coding: utf-8 -*-
"""
Created on Tue Sep  2 10:54:16 2025

@author: mirac
"""
#%%
from qiskit.quantum_info import SparsePauliOp
import numpy as np
#%%
import qiskit_aer
print(qiskit_aer.__version__)
import qiskit
print("Qiskit version:", qiskit.__version__) 
#%% 2x2 Fermi Hubbard
H = SparsePauliOp(['XXIIIIII', 'YYIIIIII', 'IIIIXXII', 'IIIIYYII', 'XZXIIIII', 'YZYIIIII', 'IIIIXZXI', 'IIIIYZYI', 'IXZXIIII', 'IYZYIIII', 'IIIIIXZX', 'IIIIIYZY', 'IIXXIIII', 'IIYYIIII', 'IIIIIIXX', 'IIIIIIYY', 'IIIIIIII', 'ZIIIIIII', 'IIIIZIII', 'ZIIIZIII', 'IIIIIIII', 'IZIIIIII', 'IIIIIZII', 'IZIIIZII', 'IIIIIIII', 'IIZIIIII', 'IIIIIIZI', 'IIZIIIZI', 'IIIIIIII', 'IIIZIIII', 'IIIIIIIZ', 'IIIZIIIZ'],
              coeffs=[-0.5+0.j, -0.5+0.j, -0.5+0.j, -0.5+0.j, -0.5+0.j, -0.5+0.j, -0.5+0.j,
 -0.5+0.j, -0.5+0.j, -0.5+0.j, -0.5+0.j, -0.5+0.j, -0.5+0.j, -0.5+0.j,
 -0.5+0.j, -0.5+0.j,  0. +0.j, -0. +0.j, -0. +0.j,  0. +0.j,  0. +0.j,
 -0. +0.j, -0. +0.j,  0. +0.j,  0. +0.j, -0. +0.j, -0. +0.j,  0. +0.j,
  0. +0.j, -0. +0.j, -0. +0.j,  0. +0.j])

#Exact ground state energy of 4-spin subspace -4.00

#%%
from qiskit.circuit import QuantumCircuit, Parameter, QuantumRegister
# estimator = Estimator(approximation=True, run_options={"shots": None})
from qiskit.primitives import StatevectorEstimator
estimator = StatevectorEstimator()
# from qiskit_aer.primitives import Estimator
# estimator = Estimator(approximation=True, run_options={"shots": 1000})
#%%
qc = QuantumCircuit(8)

qc.h(0)           
qc.h(2)           
qc.h(4)           
qc.h(6)           
qc.x(1)           
qc.x(3)           
qc.x(5)           
qc.x(7)           
qc.cx(0, 1)   
qc.cx(2, 3)    
qc.cx(4, 5)    
qc.cx(6, 7)    
qc.cx(1, 2)    
qc.cx(5, 6)    
qc.cry(np.pi/2, 2, 1)   
qc.cry(np.pi/2, 6, 5)   
qc.cx(1, 2)   
qc.cx(5, 6)    
qc.cz(2, 3)    
qc.cz(6, 7)    

qc.barrier()

def add_ansatz_layer(qc, theta):
    assert len(theta) == 20, "Each layer requires exactly 20 parameters."

    # Section 1: On-site CRZ (Coulomb interaction)
    qc.crz(theta[0], 4, 0)
    qc.crz(theta[1], 5, 1)
    qc.crz(theta[2], 6, 2)
    qc.crz(theta[3], 7, 3)
    qc.barrier()
    # Section 2: Sequential hopping
    for a, b in [(0, 1), (2, 3), (4, 5), (6, 7)]:
        qc.cx(a, b)
    qc.crx(theta[4], 1, 0)
    qc.crx(theta[5], 3, 2)
    qc.crx(theta[6], 5, 4)
    qc.crx(theta[7], 7, 6)
    for a, b in [(0, 1), (2, 3), (4, 5), (6, 7)]:
        qc.cx(a, b)
    qc.crz(theta[8], 0, 1)
    qc.crz(theta[9], 2, 3)
    qc.crz(theta[10], 4, 5)
    qc.crz(theta[11], 6, 7)
    qc.barrier()
    # Cross links
    for a, b in [(1, 2), (5, 6)]:
        qc.cx(a, b)
    qc.crx(theta[12], 2, 1)
    qc.crx(theta[13], 6, 5)
    for a, b in [(1, 2), (5, 6)]:
        qc.cx(a, b)
    qc.crz(theta[14], 1, 2)
    qc.crz(theta[15], 5, 6)
    qc.barrier()
    # Vertical links (non-sequential)
    for a, b in [(0, 3), (4, 7)]:
        qc.cx(a, b)
    qc.crx(theta[16], 3, 0)
    qc.crx(theta[17], 7, 4)
    for a, b in [(0, 3), (4, 7)]:
        qc.cx(a, b)
    qc.crz(theta[18], 0, 3)
    qc.crz(theta[19], 7, 4)
    qc.barrier()

num_layers = 2

theta = [Parameter(f'theta_{i}') for i in range(20 * num_layers)]

for i in range(num_layers):
    theta_block = theta[i * 20 : (i + 1) * 20]
    add_ansatz_layer(qc, theta_block)  # from previous definition

def apply_hopping(qc, q1, q2):
    qc.cx(q1, q2)
    qc.ch(q2,q1)
    qc.cx(q1, q2)

apply_hopping(qc, 0, 1)
apply_hopping(qc, 2, 3)
apply_hopping(qc, 4, 5)
apply_hopping(qc, 6, 7)
qc.barrier()
apply_hopping(qc, 1,2)
apply_hopping(qc, 5,6)
qc.barrier()
apply_hopping(qc, 0,3)
apply_hopping(qc, 4,7)

ansatz = qc

#%%
def objective_function_1(angle):
    bound_circuit = ansatz.assign_parameters(angle)
   
    # Create the input for the StatevectorEstimator
    estimator_input = [(bound_circuit, H)]
   
    # Run the estimator
    job = estimator.run(estimator_input)
    result = job.result()
   
    # Based on the inspection output, the correct way to access the value is:
    # result[0].data.evs
    pub_result = result[0]
    data_bin = pub_result.data
    energy = float(np.real(data_bin.evs))
   
    return energy
#%%
def velocities_for_target_amplitude(positions, attractors, A_target, omega=1.0, lamb=0.05, rng=None):
    """
    positions, attractors: shape (num_particles, dimension)
    A_target: scalar or array broadcastable to positions.shape (radians)
    """
    if rng is None:
        rng = np.random.default_rng()
    dx  = positions - attractors
    rad = np.sqrt(np.maximum(A_target**2 - dx**2, 0.0))
    sign = np.where(rng.random(positions.shape) < 0.5, -1.0, 1.0)
    v = -lamb*dx + sign * omega * rad
    return v
#%%
def circ_diff(x, y):
    """Signed shortest angular difference in (-π, π]."""
    return (x - y + np.pi) % (2*np.pi) - np.pi

def circ_dist(x, y):
    """Unsigned shortest angular distance in [0, π]."""
    return np.abs(circ_diff(x, y))

def wrap_pi(x):
    return (x + np.pi) % (2*np.pi) - np.pi

def attractor_calc(p, g, w1, w2):
    alpha = w1 / (w1 + w2)
    diff  = wrap_pi(p - g)     # (-π, π]
    a     = g + alpha * diff
    return wrap_pi(a)          # keep in (-π, π]
#%%
def hopso(
    cost_fn,
    hp,
    num_particles,
    runs,
    dimension,
    max_cut,
    e_min,
    init_positions=None,
    max_iterations=500
):
    """
    Demonstration: each particle updates its attractor/amplitude/theta
    IMMEDIATELY after it finds a better personal best.
    Then, at the end of each iteration, we check global best and do
    a SWARM-WIDE attractor/amplitude/theta update if there's a new global best.
    """

    import numpy as np
    from tqdm import tqdm

    # Unpack hyperparameters
    w1, w2, tm, lamb = hp

    omega = 1.0

    for run_idx in range(runs):

        # Initialize positions and velocities
        positions = np.random.uniform(-np.pi, np.pi, size=(num_particles, dimension))
        A_target = np.pi 
        #particle_vels = np.random.uniform(-np.pi/2, np.pi/2, size=(num_particles, dimension))
        

        # Personal best
        personal_best_positions = positions.copy()
        personal_best_values = np.array([cost_fn(p) for p in positions])

        # Global best
        gbest_idx = np.argmin(personal_best_values)
        global_best_value = personal_best_values[gbest_idx]
        global_best_position = personal_best_positions[gbest_idx].copy()

        # Histories
        gb_run_history = []


        # Particle time, amplitude, attractors, theta
        t        = np.zeros((num_particles, dimension))
        dead     = np.zeros(num_particles, dtype=bool)

        # Compute initial attractors

        attractors = attractor_calc(personal_best_positions, global_best_position, w1, w2)
        particle_vels = velocities_for_target_amplitude(positions, attractors, A_target, omega=1.0, lamb=hp[3])


        # Initial amplitude
        A = np.sqrt((positions - attractors)**2 + (1/omega)**2 * (particle_vels + lamb*(positions - attractors))**2)
        d_wrap = circ_dist(personal_best_positions, global_best_position)  # [0, π]
        a_floor_1 = (d_wrap/2.0) * max_cut
        A = np.maximum(A, a_floor_1)

        # Initial theta
        cos_theta = (positions - attractors)/A
        theta = np.zeros_like(cos_theta)
        for i in range(num_particles):
            # If out of bounds => kill
            if (np.any(cos_theta[i] < -1) or np.any(cos_theta[i] > 1) or np.isnan(cos_theta[i]).any()):
                personal_best_values[i] = np.inf
                dead[i] = True
                print(f"[Run {run_idx}] Particle {i} killed at init.")
            else:
                theta[i] = np.arccos(cos_theta[i])

        for iteration in tqdm(range(max_iterations),desc=f"Run {run_idx}"):   
            # -------------
            # (A) Evolve each particle
            # -------------
            for i in range(num_particles):
                if dead[i]:
                    continue

                # Evolve time & amplitude
                delta_t = np.random.rand(dimension)*tm
                t[i] += delta_t
                A[i] *= np.exp(-lamb * delta_t)

                # Enforce min distance
                # Based on that particle's pbest vs global best
                d_j = circ_dist(personal_best_positions[i], global_best_position)
                a_floor_j = (d_j/2.0)*max_cut
                A[i] = np.maximum(A[i], a_floor_j)

                # Update position & velocity
                positions[i] = A[i]*np.cos(omega*t[i] + theta[i]) + attractors[i]
                particle_vels[i] = A[i]*(-omega*np.sin(omega*t[i] + theta[i])
                                         - lamb*np.cos(omega*t[i] + theta[i]))

                # Evaluate cost
                current_value = cost_fn(positions[i])
                #print(current_value,i)

                # -------------
                # (A.1) If there's a personal best update, 
                # we IMMEDIATELY recalc attractors/amplitude/theta 
                # for that single particle
                # -------------
                if current_value < personal_best_values[i]: 
                    personal_best_values[i] = current_value       
                    personal_best_positions[i] = wrap_pi(positions[i])
                    t[i] = 0  # reset time
                    

                    # Now update attractor dimensionwise for this particle
                    attractors[i] =attractor_calc(personal_best_positions[i], global_best_position, w1, w2)

                    # Recompute amplitude for that particle
                    A1_i = np.sqrt(
                        (positions[i] - attractors[i])**2
                        + (1/omega)**2 * (particle_vels[i] + lamb*(positions[i] - attractors[i]))**2
                    )
                    # also enforce min distance again
                    d_i = circ_dist(personal_best_positions[i], global_best_position)
                    a_floor_i = (d_i/2.0) * max_cut
                    A[i] = np.maximum(np.maximum(A[i], A1_i), a_floor_i)

                    # Recompute cos_theta for that particle
                    cos_th_i = (positions[i] - attractors[i])/A[i]
                    # Kill if invalid
                    if (np.any(cos_th_i < -1) or np.any(cos_th_i > 1) or np.isnan(cos_th_i).any()):
                        personal_best_values[i] = np.inf
                        dead[i] = True
                        print(f"[Run {run_idx}] Particle {i} killed at iteration {iteration} after pbest update.")
                    else:
                        theta[i] = np.arccos(cos_th_i)

            # -------------
            # (B) After all personal best updates, check global best
            # -------------
            current_best_idx = np.argmin(personal_best_values)
            gbest_idx = current_best_idx
            current_best_val = personal_best_values[current_best_idx]
            if current_best_val < global_best_value:
                global_best_value    = current_best_val
                global_best_position = personal_best_positions[current_best_idx].copy()
                # Reset all times
                t[:] = 0

                # -------------
                # (B.1) Now do a swarm-wide attractor & amplitude update
                # because the global best changed
                # -------------
                attractors = attractor_calc(personal_best_positions, global_best_position, w1, w2)
                
                # Recompute amplitude & kill invalid
                A_all = np.sqrt(
                    (positions - attractors)**2
                    + (1/omega)**2 * (particle_vels + lamb*(positions - attractors))**2
                )
                d = circ_dist(personal_best_positions, global_best_position)
                a_floor = (d/2.0) * max_cut
                A = np.maximum(np.maximum(A, A_all), a_floor)

                # Update cos_theta for all
                cos_theta = (positions - attractors)/A
                for i in range(num_particles):
                    if dead[i]:
                        continue
                    if (np.any(cos_theta[i] < -1) or np.any(cos_theta[i] > 1) or np.isnan(cos_theta[i]).any()):
                        personal_best_values[i] = np.inf
                        dead[i] = True
                        print(f"[Run {run_idx}] Particle {i} killed after global best updated.")
                    else:
                        theta[i] = np.arccos(cos_theta[i])

            gb_run_history.append(global_best_value)

            


            

        
        e_min.append(global_best_value)

        print(f"[Run {run_idx}] Best value: {global_best_value}")

#%%
e_min = []

hopso(
    objective_function_1,
    [1,1,2*np.pi,0.05],
    10, 10,
    ansatz.num_parameters,
    2.05,
    e_min,

)

