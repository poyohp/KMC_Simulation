import numpy as np
from ase.build import fcc100, add_adsorbate
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.optimize import BFGS
from ase.mep import NEB
from ase.vibrations import Vibrations

# Planck's Constant
h = 4.135667696e-15

# For unit conversions
cm_per_s = 2.99792458e10

def build_slab():
    """
    Create an FCC 100 Copper slab

    Returns:
         slab: FCC 100 Copper slab
    """

    slab = fcc100("Cu", size=(4, 4, 4), vacuum=10.0)

    # Use effective medium theory for potentials, cheaper version of density functional theory
    slab.calc = EMT()

    # Fix the bottom two layers so they behave like semi-infinite rigid bulk support
    mask = [atom.tag >= 3 for atom in slab]
    slab.set_constraint(FixAtoms(mask=mask))

    return slab

def relax(slab, fmax=0.01):
    """
    Relax slab into its minimum energy state

    Args:
        slab (slab): FCC 100 Copper slab
        fmax (float): maximum energy state

    Returns:
        slab: relaxed slab below lowest energy state
    """

    # Use BFGS function to run algorithm that relaxes slab below lowest energy state
    opt = BFGS(slab)
    opt.run(fmax=fmax)
    return slab

def get_hollow_spacing(slab):
    """
    Find the distance between neighboring hollow sites on slab, assuming a non-rotated square lattice with equal spacing on all axes

    Args:
        slab (slab): slab of atoms to find hollow site spacing on

    Returns:
        float: spacing between hollow sites
    """
    surface_atoms = [atom for atom in slab if atom.tag == 1]
    xs = sorted(set(round(atom.x, 2) for atom in surface_atoms))

    # Get every spacing between atoms
    diffs = []
    for i in range(len(xs) - 1):
        gap = xs[i + 1] - xs[i]
        if gap > 0.5:
            diffs.append(gap)

    return min(diffs)

def add_cu_adatom(slab, site_offset=(0, 0)):
    """
    Place adatom onto slab copy

    Args:
        slab (slab): slab of atoms to copy and place adatoms on
        site_offset (tuple): location for adatom to be placed

    Returns:
        slab: slab copy with adatom placed
    """
    slab_with_adatom = slab.copy()
    slab_with_adatom.calc = EMT()
    add_adsorbate(slab_with_adatom, "Cu", height=1.7, position=site_offset)
    return slab_with_adatom

def run_neb(initial, final, n_images=5, fmax=0.05):
    """
    Perform nudged elastic band calculation to find minimum energy path and transition state between two states

    Args:
        initial (slab): initial state
        final (slab): final state
        n_images (int): number of intermediate images/states between initial and final
        fmax (float): maximum force (criteria for convergence)

    Returns:
        float: energy barrier
        slab: transition state image
    """
    # Create list of all states/images, intermediate images are initialized as copies of the initial image
    images = [initial]
    for i in range(n_images):
        images.append(initial.copy())
    images.append(final)

    # Provide each intermediate image with an effective medium theory calculator
    for image in images[1:-1]:
        image.calc = EMT()

    # Use the nudged elastic band algorithm to linearly interpolate from initial to final and provide values for intermediate images
    neb = NEB(images)
    neb.interpolate()

    # Optimize until force is below f_max
    opt = BFGS(neb, trajectory="neb.traj")
    opt.run(fmax=fmax)

    # Refine with climbing image for an accurate saddle point
    neb.climb = True
    opt = BFGS(neb, trajectory="neb_ci.traj")
    opt.run(fmax=fmax)

    # Compute energies
    energies = []
    for image in images:
        energies.append(image.get_potential_energy())

    # Compute energy barrier
    e_bar = max(energies) - energies[0]

    # Find transition state image
    ts_index = energies.index(max(energies))
    ts_image = images[ts_index]

    return e_bar, ts_image

def to_hz_real_only(freqs_cm):
    """
    Convert frequency units into Hz and discard any imaginary or negative values

    Args:
        freqs_cm (list): frequencies in cm^(-1)

    Returns:
        np.ndarray: converted and filtered frequencies in Hz
    """
    freqs_cm = np.asarray(freqs_cm)
    real_positive = freqs_cm[(freqs_cm.imag == 0) & (freqs_cm.real > 0)].real
    return real_positive * cm_per_s

def get_adatom_frequencies(slab, name="vib"):
    """
    Compute vibrational frequency of adatom specifically

    Args:
        slab (slab): slab of atoms to find adatom frequencies on
        name (string): name for files created

    Returns:
        np.ndarray: adatom frequencies
    """

    adatom_index = len(slab) - 1
    vib = Vibrations(slab, indices=[adatom_index], name=name)
    vib.run()
    freqs_cm = vib.get_frequencies()
    vib.clean() # remove the finite-difference displacement files once done
    return to_hz_real_only(freqs_cm)

def get_frequencies():
    """
    Calculate diffusion barrier and vibrational frequencies

    Returns:
        float: diffusion barrier
        float: vibrational frequency at minima
        float: vibrational frequency at saddle point
    """

    # Build initial state: adatom at hollow site A
    initial = build_slab()
    add_adsorbate(initial, "Cu", height=1.7, position="hollow")
    a_nn = get_hollow_spacing(initial)
    initial = relax(initial)

    # Build final state: adatom at the neighboring hollow site B
    final = build_slab()
    add_adsorbate(final, "Cu", height=1.7, position=(initial[-1].x + a_nn, initial[-1].y))
    final = relax(final)

    # Locate the transition state and barrier via NEB
    e_bar, ts_structure = run_neb(initial, final)

    # Extract vibrational frequencies at each stationary point
    freq_min = get_adatom_frequencies(initial, name="vib_initial")
    freq_shift = get_adatom_frequencies(ts_structure, name="vib_ts")

    return e_bar, freq_min, freq_shift