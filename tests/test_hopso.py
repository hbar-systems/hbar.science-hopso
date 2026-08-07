"""
Behavioural tests for the reference HOPSO implementation.

These pin down what the published code does. They are deliberately written against
the algorithm as released -- if a change to hopso.py makes any of these fail, that
change alters the published behaviour and needs to be justified, not absorbed.

Note both implementations sample initial positions from [0, pi] and clip to that
box (see the "CHANGE BOUNDS ACCORDINGLY" comments in the source), so test objectives
must place their optimum inside that interval.
"""
import numpy as np


from hopso import hopso as hopso_reference
from hopso_periodicity import hopso as hopso_periodic

# hp = [w1, w2, tm, lambda]
HP = [1.0, 1.0, 2 * np.pi, 0.05]
OPTIMUM = 1.5  # inside [0, pi]


def sphere(x):
    return float(np.sum((np.asarray(x) - OPTIMUM) ** 2))


def rastrigin(x):
    z = np.asarray(x) - OPTIMUM
    return float(10 * len(z) + np.sum(z**2 - 10 * np.cos(2 * np.pi * z)))


def run(fn, dimension=4, num_particles=10, runs=4, iterations=120, seed=0, max_cut=2.0):
    """Invoke the reference signature, which returns results via output lists."""
    np.random.seed(seed)
    e_min, vectors, velocities, vel_mag, gbest, amps, pos = [], [], [], [], [], [], []
    hopso_reference(fn, HP, num_particles, runs, dimension, max_cut,
                    e_min, vectors, velocities, vel_mag, gbest, amps, pos,
                    max_iterations=iterations)
    return np.array(e_min), np.array(vectors), gbest


def test_converges_on_a_convex_objective():
    """On a sphere the swarm must get close to the optimum."""
    e_min, vectors, _ = run(sphere)
    assert e_min.min() < 1e-2
    assert np.allclose(vectors[np.argmin(e_min)], OPTIMUM, atol=0.15)


def test_beats_random_search_on_rastrigin():
    """A multimodal objective: HOPSO must do better than uniform random sampling."""
    e_min, _, _ = run(rastrigin, seed=1)
    rng = np.random.default_rng(1)
    random_best = min(rastrigin(p) for p in rng.uniform(0, np.pi, size=(10 * 120, 4)))
    assert e_min.min() < random_best


def test_global_best_is_monotonically_non_increasing():
    """The recorded global best may never get worse within a run."""
    _, _, gbest = run(sphere, runs=3)
    for history in gbest:
        h = np.asarray(history)
        assert np.all(np.diff(h) <= 1e-12), "global best increased during a run"


def test_output_shapes_match_requested_run_count():
    runs, dimension = 5, 3
    e_min, vectors, gbest = run(sphere, dimension=dimension, runs=runs, iterations=40)
    assert e_min.shape == (runs,)
    assert vectors.shape == (runs, dimension)
    assert len(gbest) == runs


def test_results_are_reproducible_under_a_fixed_seed():
    a, _, _ = run(sphere, seed=7, iterations=60)
    b, _, _ = run(sphere, seed=7, iterations=60)
    assert np.array_equal(a, b)


def test_no_nan_or_inf_in_results():
    e_min, vectors, _ = run(rastrigin, seed=3, iterations=80)
    assert np.all(np.isfinite(e_min))
    assert np.all(np.isfinite(vectors))


def test_particles_respect_the_hardcoded_box():
    """Positions are clipped to [0, pi]; returned optima must lie inside it."""
    _, vectors, _ = run(rastrigin, seed=5, iterations=60)
    assert vectors.min() >= -1e-9
    assert vectors.max() <= np.pi + 1e-9


def test_periodic_variant_runs_and_converges():
    """
    The periodicity variant takes no amps/pos output lists and defaults to 500
    iterations. It updates each particle's attractor immediately on improvement.
    """
    np.random.seed(0)
    e_min, vectors, velocities, vel_mag, gbest = [], [], [], [], []
    hopso_periodic(sphere, HP, 10, 3, 4, 2.0,
                   e_min, vectors, velocities, vel_mag, gbest,
                   max_iterations=100)
    assert len(e_min) == 3
    assert np.all(np.isfinite(np.array(e_min)))
    assert min(e_min) < 1e-1
