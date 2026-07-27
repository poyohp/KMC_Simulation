import numpy as np
from numba import njit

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