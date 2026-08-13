from binary_tree import *
import numpy as np
from numba import njit
from emt import get_frequencies
from rate_constants import tst_rate
import random

# Seed random number generator with system time
random.seed()

# Lattice Labels
VACANT = 0
FILLED = 1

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
        np.ndarray: system state array
    """
    # Preallocate a chunk of memory
    Y = np.empty((1000, L, L), dtype=np.int64)
    counter = 0

    lattice = np.zeros((L, L), dtype=np.int64)
    neighbor_list = neighbors(L)

    t = 0

    # Initialize binary tree
    events, locations, rates = build_node_lists(lattice, neighbor_list, dep_rate, diff_rate, L)
    root, nodes = build_tree(events, locations, rates)

    # Simulation loop
    while t < max_time:

        rate_sum = root.subtree_sum

        if rate_sum <= 0:
            break

        x = random.random()*rate_sum

        node = select_node(root, x)

        if node.process == DEPOSITION:
            si, sj = node.location[0]
            lattice[si, sj] = FILLED
        elif node.process == DIFFUSION:
            si, sj = node.location[0]
            di, dj = node.location[1]
            lattice[si, sj] = VACANT
            lattice[di, dj] = FILLED

        update_tree(node, nodes, lattice, neighbor_list, L, dep_rate, diff_rate)

        # Store lattice state in system array
        Y[counter] = lattice
        counter += 1

        # If no more space in array, allocate more
        if counter >= Y.shape[0]:
            Y = np.concatenate((Y, np.empty_like(Y)))

        # Advance time
        dt = -np.log(np.random.rand()) / rate_sum
        t += dt

    return Y

if __name__ == "__main__":

    # Lattices per side
    L = 50

    # System temperature
    T = 1

    # Event variables
    dep_rate = 1.0

    e_bar, freq_min, freq_shift = get_frequencies()
    print(len(freq_min), freq_min)
    print(len(freq_shift), freq_shift)
    diff_rate = tst_rate(T, e_bar, freq_min, freq_shift)
    #print(diff_rate)

    # Max simulation time
    max_time = 0.1

    Y = simulate(max_time, L, dep_rate, diff_rate)

    print(Y)
    print(Y.shape)



