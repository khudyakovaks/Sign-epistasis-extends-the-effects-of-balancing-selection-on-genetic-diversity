"""
Plot equilibrium linkage disequilibrium D_eq vs selection strength s
for the haploid two‑locus model, including analytical and numerical values.

This script computes D_eq(s, r) for fixed t, pA0, pB0 and plots:
- analytical D_eq
- numerical D_eq from iterating the haploid selection–recombination equations.
"""

import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# Parameters and configuration
# =============================================================================

plt.rcParams.update({"font.size": 45})

t = 0.3                   # NFDS parameter
res = np.arange(0.0, 0.3, 0.05)   # recombination rates
ses = np.arange(0.0, 0.3, 0.01)   # epistatic selection strengths s

n_gen = 15000              # number of generations in iteration
pA0 = 0.1                 # initial allele frequency at locus A
pB0 = 0.1                 # initial allele frequency at locus B
D0 = 0.0                  # initial linkage disequilibrium

n_r = len(res)
n_s = len(ses)

Deq_numerics = np.zeros((n_r, n_s))
Deq_analytical = np.zeros((n_r, n_s))
pA_eq = np.zeros((n_r, n_s))
pB_eq = np.zeros((n_r, n_s))

colors = ['b', 'c', 'g', 'm', 'r', 'y']  # one per r


# =============================================================================
# Haploid model functions
# =============================================================================

def mean_fitness(pA, pB, D, s, t):
    """
    Compute mean fitness of the haploid population at given (pA, pB, D, s, t).

    Parameters
    ----------
    pA : float
        Allele frequency at locus A (freq of A1).
    pB : float
        Allele frequency at locus B (freq of B1).
    D : float
        Linkage disequilibrium (A1B1 freq excess).
    s : float
        Selection strength parameter.
    t : float
        Imprinting‑like parameter modulating fitness.

    Returns
    -------
    mean_w : float
        Mean fitness computed from the four genotype classes.
    """
    pA0B0 = (1 - pA) * (1 - pB) + D
    pA0B1 = (1 - pA) * pB - D
    pA1B0 = pA * (1 - pB) - D
    pA1B1 = pA * pB + D

    w00 = 1 - t * (1 - pA)
    w10 = 1 - t * pA - s
    w01 = 1 - t * (1 - pA) - s
    w11 = 1 - t * pA

    return (
        pA0B0 * w00 +
        pA1B0 * w10 +
        pA0B1 * w01 +
        pA1B1 * w11
    )


def new_pApBD_selection_equations(pA, pB, D, s, t, r, mean_fitness_val):
    """
    Compute updated (pA, pB, D) after one generation under selection and recombination in haploids.

    Parameters
    ----------
    pA : float
        Current allele frequency at locus A.
    pB : float
        Current allele frequency at locus B.
    D : float
        Current linkage disequilibrium.
    s : float
        Selection strength.
    t : float
        Imprinting‑like parameter.
    r : float
        Recombination rate.
    mean_fitness_val : float
        Mean fitness of the current state (to normalize).

    Returns
    -------
    pA_new, pB_new, D_new : floats
    """
    pA0B1 = (1 - pA) * pB - D
    pA1B0 = pA * (1 - pB) - D
    pA1B1 = pA * pB + D

    w10 = 1 - t * pA - s
    w11 = 1 - t * pA
    w01 = 1 - t * (1 - pA) - s

    pA_new = (1 / mean_fitness_val) * (pA1B0 * w10 + pA1B1 * w11)
    pB_new = (1 / mean_fitness_val) * (pA0B1 * w01 + pA1B1 * w11)
    D_new = (1 - r) * ((1 / mean_fitness_val) * w11 * pA1B1 - pA_new * pB_new)

    return pA_new, pB_new, D_new


# =============================================================================
# Main computation: analytical and numerical D_eq
# =============================================================================

if __name__ == "__main__":
    print("Computing D_eq(s, r) for haploid model (t = {:.3f})...".format(t))

    # Analytical D_eq (weak‑selection approximation)
    for i in range(n_r):
        r = res[i]
        for j in range(n_s):
            s = ses[j]
            Deq_analytical[i, j] = 0.25 * (
                np.sqrt((r * (2 - s - t) / (2 * s))**2 + (1 - r))
                - r * (2 - s - t) / (2 * s)
            )

    # Numerical iteration of the selection–recombination equations
    for i in range(n_r):
        r = res[i]
        for j in range(n_s):
            s = ses[j]
            print("r = {:.3f}, s = {:.3f}".format(r, s))

            pA_traj = np.zeros(n_gen)
            pB_traj = np.zeros(n_gen)
            D_traj = np.zeros(n_gen)

            pA_traj[0] = pA0
            pB_traj[0] = pB0
            D_traj[0] = D0

            for g in range(n_gen - 1):
                mean_ftn = mean_fitness(pA_traj[g], pB_traj[g], D_traj[g], s, t)
                pA_traj[g + 1], pB_traj[g + 1], D_traj[g + 1] = new_pApBD_selection_equations(
                    pA_traj[g], pB_traj[g], D_traj[g], s, t, r, mean_ftn
                )

                if D_traj[g + 1] < 0.00001:
                    D_traj[g + 1] = 0.0
                    break

            Deq_numerics[i, j] = D_traj[-1]
            pA_eq[i, j] = pA_traj[-1]
            pB_eq[i, j] = pB_traj[-1]

    # =============================================================================
    # Plot D_eq vs s (analytical vs numerical)
    # =============================================================================

    plt.figure(figsize=(20, 15))
    for i in range(n_r):
        plt.plot(
            ses,
            Deq_analytical[i],
            linestyle='--',
            color=colors[i],
            linewidth=6,
            alpha=0.5,
        )
        plt.plot(
            ses,
            Deq_numerics[i],
            label=r"$r = {:.2f}$".format(res[i]),
            linestyle='-',
            color=colors[i],
            linewidth=3,
        )

    plt.xlabel(r"$s$", fontsize=45)
    plt.ylabel(r"$D_{eq}$", fontsize=45)
    plt.legend(fontsize=36, frameon=True, fancybox=True)
    plt.title(
        r"$t = {:.2f}$".format(t),
        fontsize=45
    )
    plt.savefig(
        "Deq_vs_s_haploids_pA0_{}_pB0_{}_D0_{}_t_{}.png".format(pA0, pB0, D0, t),
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()