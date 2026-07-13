import numpy as np
from numba import njit
import random

random.seed()

@njit
def neighbors(L):
    """
    Get neighbor indexes for every lattice and store in an array

    Args:
        L (int): lattices per side

    Returns:
        np.ndarray: index of neighbor cells
    """
    neighbor_list = np.zeros((L, L, 4, 2), dtype=np.int64)

    for i in range(L):
        for j in range(L):
            neighbor_list[i, j, 0, 0] = (i + 1) % L
            neighbor_list[i, j, 0, 1] = j

            neighbor_list[i, j, 1, 0] = (i - 1) % L
            neighbor_list[i, j, 1, 1] = j

            neighbor_list[i, j, 2, 0] = i
            neighbor_list[i, j, 2, 1] = (j + 1) % L

            neighbor_list[i, j, 3, 0] = i
            neighbor_list[i, j, 3, 1] = (j - 1) % L

    return neighbor_list

@njit
def build_events(lattice, neighbor_list, dep_rate, diff_rate, L):
    """
    Build event possibilities for each lattice

    Args:
        lattice (np.ndarray): lattice array
        neighbor_list (np.ndarray): neighbor array
        dep_rate (float): deposition rate
        diff_rate (float): diffusion rate
        L (int): lattices per side

    Returns:
        np.ndarray: deposition rates per lattice
        np.ndarray: diffusion rates per lattice
    """

    dep_events = np.zeros((L, L), dtype=np.float64)
    diff_events = np.zeros((L, L, 4), dtype=np.float64)

    for i in range(L):
        for j in range(L):
            if lattice[i, j] == 0:
                dep_events[i, j] = dep_rate
            else:
                for k in range(4):
                    ni, nj = neighbor_list[i][j][k]
                    if lattice[ni, nj] == 0:
                        diff_events[i, j, k] = diff_rate

    return dep_events, diff_events

def pick_event(dep_events, diff_events, L):
    """
    Pick an event to be performed

    Args:
        dep_events (np.ndarray): deposition rates per lattice
        diff_events (np.ndarray): diffusion rates per lattice

    Returns:
        event: event type
        idx: event index
        rate_sum: total rate sum
    """

    # Flatten event arrays for total rates
    flat_dep = dep_events.ravel()
    flat_diff = diff_events.ravel()
    all_rates = np.concatenate([flat_dep, flat_diff])

    rate_sum = all_rates.sum()

    if rate_sum == 0:
        return "none", -1, rate_sum

    rando_num = np.random.rand()
    flat_idx = np.searchsorted(np.cumsum(all_rates), rando_num * rate_sum)

    if flat_idx < flat_dep.size:
        # Convert idx from flat index to (L, L) index for deposition event
        event = "deposition"
        i = flat_idx // L
        j = flat_idx % L
        idx = (i, j)
    else:
        # Convert idx from flat index to (L, L, 4) index for diffusion event
        event = "diffusion"
        flat_idx -= flat_dep.size
        i = flat_idx // (L * 4)
        j = (flat_idx // 4) % L
        k = flat_idx % 4
        part_idx = (i, j)
        neighbor_idx = (i, j, k)
        idx = (part_idx, neighbor_idx)

    return event, idx, rate_sum

def simulate(max_time, L, dep_rate, diff_rate):
    """
    Simulate the KMC deposition system

    Args:
         max_time (float): maximum simulation time
         L (int): lattices per side
         dep_rate (float): deposition rate
         diff_rate (float): diffusion rate

    Returns:
        list: system state list
    """

    Y = []
    lattice = np.zeros((L, L), dtype=np.int64)
    neighbor_list = neighbors(L)

    # Initial state
    Y.append(lattice.copy())

    t = 0

    # Simulation loop
    while t < max_time:
        dep_events, diff_events = build_events(lattice, neighbor_list, dep_rate, diff_rate, L)
        event, idx, rate_sum = pick_event(dep_events, diff_events, L)

        # Check type of event
        if event == "none":
            break
        elif event == "deposition":
            lattice[idx] = 1
        else:
            i, j = idx[0]
            ni, nj = neighbor_list[idx[1]]

            lattice[i, j] = 0
            lattice[ni, nj] = 1

        # Store lattice state in system list
        Y.append(lattice.copy())

        # Advance time
        dt = -np.log(np.random.rand()) / rate_sum
        t += dt

    return Y

if __name__ == "__main__":

    # Lattices per side
    L = 50

    # Event variables
    dep_rate = 1.0
    diff_rate = 5.0

    # Max simulation time
    max_time = 1000.0

    Y = simulate(max_time, L, dep_rate, diff_rate)

    print(Y)



