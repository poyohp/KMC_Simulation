import numpy as np

# Boltzmann constant
kb = 8.617333262e-5

# Planck's Constant
h = 4.135667696e-15

def zero_point_energy(frequencies):
    """
    Zero point energy of a set of frequencies

    Args:
        frequencies (np.ndarray): mode frequencies in Hz

    Returns:
        float: Zero point energy in eV
    """

    return 0.5 * h * np.sum(frequencies)

def vib_part_func(frequencies, T):
    """
    Vibrational partition function

    Args:
        frequencies (np.ndarray): mode frequencies in Hz
        T (float): temperature in K

    Returns:
        float: product of single-mode partition functions
    """

    q = 1.0
    for nu in frequencies:
        x = (h*nu)/(kb*T)
        q *= 1.0 / (1.0 - np.exp(-x))

    return q

def tst_rate(T, e_bar, freq_min, freq_shift, include_zpe=True):
    """
    Produce transition-state theory rate constant with vibrational partition functions and zpe correction

    Args:
        T (float): temperature in K
        e_bar (float): classical barrier height in eV
        freq_min (np.ndarray): vibrational frequencies at minimum state in Hz
        freq_shift (np.ndarray): vibrational frequencies at saddle point of function for q_tilda in Hz
        include_zpe (bool): include zpe correction

    Returns:
        float: rate constant in 1/s

    """
    # Determine whether to include sero point error correction
    if include_zpe:
        e_zp = zero_point_energy(freq_shift) - zero_point_energy(freq_min)
    else:
        e_zp = 0.0



    # Obtain TST partition functions
    q = vib_part_func(freq_min, T)
    q_tilda = vib_part_func(freq_shift, T)

    return ((kb*T)/h)*(q_tilda/q)*np.exp(-(e_bar + e_zp)/(kb*T))