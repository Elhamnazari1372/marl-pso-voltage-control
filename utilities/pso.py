from collections import namedtuple

import numpy as np


# default values are the ones used in the paper
PSOConfig = namedtuple(
    "PSOConfig",
    ["pop_size", "max_iter", "c1", "c2", "w", "w_damp", "lower", "upper"],
)
PSOConfig.__new__.__defaults__ = (10, 10, 1.5, 2.0, 1.0, 0.995, 0.0, 0.2)


def pso_minimize(cost_function, initial_guess, config=PSOConfig(), rng=np.random):
    """minimise cost_function with PSO, the first particle starts from initial_guess

    returns the best position and the best cost after each iteration
    """
    initial_guess = np.array(initial_guess, dtype=float)
    n_particles, n_var = config.pop_size, initial_guess.shape[0]

    # init particles
    positions = np.empty((n_particles, n_var))
    positions[0] = initial_guess
    for i in range(1, n_particles):
        positions[i] = rng.uniform(config.lower, config.upper, n_var)
    velocities = np.zeros_like(positions)

    best_positions = positions.copy()
    best_costs = np.array([cost_function(p) for p in positions], dtype=float)
    leader = np.argmin(best_costs)
    global_position = best_positions[leader].copy()
    global_cost = best_costs[leader]

    history = []
    w = config.w
    for _ in range(config.max_iter):
        for i in range(n_particles):
            velocities[i] = (
                w * velocities[i]
                + config.c1 * rng.rand(n_var) * (best_positions[i] - positions[i])
                + config.c2 * rng.rand(n_var) * (global_position - positions[i])
            )
            positions[i] = np.clip(positions[i] + velocities[i], config.lower, config.upper)

            cost = cost_function(positions[i])
            if cost < best_costs[i]:
                best_positions[i] = positions[i]
                best_costs[i] = cost
                if cost < global_cost:
                    global_position = positions[i].copy()
                    global_cost = cost

        history.append(global_cost)
        w *= config.w_damp

    return global_position, history
