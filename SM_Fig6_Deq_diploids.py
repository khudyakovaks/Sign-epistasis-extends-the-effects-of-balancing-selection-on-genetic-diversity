"""
Plot equilibrium linkage disequilibrium D_eq vs alpha for the diploid two‑locus model,
including analytical result and numerical iteration of the selection equations.

This script computes D_eq(alpha, r) for fixed t, s, pA0, pB0, and plots
- analytical (weak‑selection) D_eq
- numerical D_eq from iterating the selection–recombination equations.
"""

import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# Parameters and configuration
# =============================================================================

# Grids
alphas = np.arange(0.0, 0.5, 0.01)  # parameter that controls the dominance at locus B
# alphas = np.arange(0.0, 0.05, 0.001)   # fine grid for zoom

res = np.arange(0.0, 0.6, 0.1)   # recombination rates

# Model parameters
t = 0.2          # NFDS parameter
s = 0.1          # epistatic strength parameter
n_gen = 5000     # number of generations in iteration

pA0 = 0.1        # initial allele frequency at locus A
pB0 = 0.1        # initial allele frequency at locus B
D0 = 0.0         # initial linkage disequilibrium

qA0 = 1 - pA0
qB0 = 1 - pB0

# Plot style
plt.rcParams.update({"font.size": 45})


# =============================================================================
# Mean fitness function
# =============================================================================

def mean_fitness(pA, pB, D, alpha):
    """
    Compute mean fitness of the population at given (pA, pB, D, alpha).

    Parameters
    ----------
    pA : float
        Allele frequency at locus A.
    pB : float
        Allele frequency at locus B.
    D : float
        Linkage disequilibrium.
    alpha : float
        Imprinting‑like parameter modulating fitness.

    Returns
    -------
    mean_w : float
        Mean fitness, computed as W = G' · M · G where G is the
        genotype frequency vector and M is the fitness matrix.
    """
    qA = 1.0 - pA
    qB = 1.0 - pB

    fitness_matrix = np.array([
        [1 - t * qA + s / 2, 1 - t * qA + alpha, 1 - t / 2, 1 - t / 2 + alpha],
        [1 - t * qA + alpha, 1 - t * qA - s / 2, 1 - t / 2 + alpha, 1 - t / 2],
        [1 - t / 2, 1 - t / 2 + alpha, 1 - t * pA - s / 2, 1 - t * pA + alpha],
        [1 - t / 2 + alpha, 1 - t / 2, 1 - t * pA + alpha, 1 - t * pA + s / 2]
    ])

    genotype_frequencies = np.array([
        (1 - pA) * (1 - pB) + D,
        (1 - pA) * pB - D,
        pA * (1 - pB) - D,
        pA * pB + D
    ])

    return np.dot(genotype_frequencies, np.dot(genotype_frequencies, fitness_matrix))


# =============================================================================
# Selection–recombination update
# =============================================================================

def new_pApBD_sel_eqs(pA, pB, D, r, mean_fitness_val, alpha):
    """
    Compute updated (pA, pB, D) after one generation under selection and recombination.

    Returns the components (pA_new, pB_new, D_new). The input mean_fitness_val
    is used to normalize the fitness matrix.

    Parameters
    ----------
    pA : float
        Current allele frequency at locus A.
    pB : float
        Current allele frequency at locus B.
    D : float
        Current linkage disequilibrium.
    r : float
        Recombination rate.
    mean_fitness_val : float
        Mean fitness of the current state (to normalize).
    alpha : float
        Imprinting‑like parameter.

    Returns
    -------
    pA_new, pB_new, D_new : floats
    """
    qA = 1.0 - pA
    qB = 1.0 - pB

    fitness_matrix = np.array([
        [1 - t * qA + s / 2, 1 - t * qA + alpha, 1 - t / 2, 1 - t / 2 + alpha],
        [1 - t * qA + alpha, 1 - t * qA - s / 2, 1 - t / 2 + alpha, 1 - t / 2],
        [1 - t / 2, 1 - t / 2 + alpha, 1 - t * pA - s / 2, 1 - t * pA + alpha],
        [1 - t / 2 + alpha, 1 - t / 2, 1 - t * pA + alpha, 1 - t * pA + s / 2]
    ])

    genotype_frequencies = np.array([
        (1 - pA) * (1 - pB) + D,
        (1 - pA) * pB - D,
        pA * (1 - pB) - D,
        pA * pB + D
    ])

    # Recombination matrix: M[g1][g2][g_out] gives probability of offspring
    # genotype g_out given parental genotypes g1 and g2.
    M = np.array([
        # Parental genotype 00
        [
            [1, 0, 0, 0],
            [1/2, 1/2, 0, 0],
            [1/2, 0, 1/2, 0],
            [(1 - r)/2, r/2, r/2, (1 - r)/2]
        ],
        # Parental genotype 01
        [
            [1/2, 1/2, 0, 0],
            [0, 1, 0, 0],
            [r/2, (1 - r)/2, (1 - r)/2, r/2],
            [0, 1/2, 0, 1/2]
        ],
        # Parental genotype 10
        [
            [1/2, 0, 1/2, 0],
            [r/2, (1 - r)/2, (1 - r)/2, r/2],
            [0, 0, 1, 0],
            [0, 0, 1/2, 1/2]
        ],
        # Parental genotype 11
        [
            [(1 - r)/2, r/2, r/2, (1 - r)/2],
            [0, 1/2, 0, 1/2],
            [0, 0, 1/2, 1/2],
            [0, 0, 0, 1]
        ]
    ])

    # Relative fitness matrix
    W = fitness_matrix / mean_fitness_val

    g00_selRec = np.dot(genotype_frequencies, np.dot(genotype_frequencies, W * M[:, :, 0]))
    g01_selRec = np.dot(genotype_frequencies, np.dot(genotype_frequencies, W * M[:, :, 1]))
    g10_selRec = np.dot(genotype_frequencies, np.dot(genotype_frequencies, W * M[:, :, 2]))
    g11_selRec = np.dot(genotype_frequencies, np.dot(genotype_frequencies, W * M[:, :, 3]))

    pA_new = g10_selRec + g11_selRec
    pB_new = g01_selRec + g11_selRec
    D_new  = g00_selRec * g11_selRec - g10_selRec * g01_selRec

    return pA_new, pB_new, D_new


# =============================================================================
# Analytical and numerical D_eq
# =============================================================================

if __name__ == "__main__":
    n_r = len(res)
    n_alpha = len(alphas)

    D_analytical = np.zeros((n_r, n_alpha))
    D_numerics = np.zeros((n_r, n_alpha))
    pB_numerics = np.zeros((n_r, n_alpha))

    # Analytical D_eq (weak‑selection regime)
    for i in range(n_r):
        r = res[i]
        D_analytical[i] = 0.25 * (
            np.sqrt(((2 * r * (2 - t + 2 * alphas)) / s)**2 + 1)
            - (2 * r * (2 - t + 2 * alphas)) / s
        )

    # Numerical iteration of the selection–recombination equations
    print("Computing numerical D_eq and pB_eq...")
    for i in range(n_r):
        r = res[i]
        for j in range(n_alpha):
            alpha = alphas[j]

            pA_traj = np.zeros(n_gen)
            pB_traj = np.zeros(n_gen)
            D_traj = np.zeros(n_gen)

            pA_traj[0] = pA0
            pB_traj[0] = pB0
            D_traj[0] = D0

            mean_ftn = np.zeros(n_gen)
            mean_ftn[0] = mean_fitness(pA0, pB0, D0, alpha)

            for g in range(n_gen - 1):
                pA_traj[g + 1], pB_traj[g + 1], D_traj[g + 1] = new_pApBD_sel_eqs(
                    pA_traj[g], pB_traj[g], D_traj[g], r, mean_ftn[g], alpha
                )
                mean_ftn[g + 1] = mean_fitness(
                    pA_traj[g + 1], pB_traj[g + 1], D_traj[g + 1], alpha
                )

                # Clamp boundary behavior
                if pA_traj[g + 1] < 0.001:
                    pA_traj[g + 1] = 0.0
                    D_traj[g + 1] = 0.0
                    break
                elif pA_traj[g + 1] > 0.999:
                    pA_traj[g + 1] = 1.0
                    D_traj[g + 1] = 0.0
                    break

                if pB_traj[g + 1] < 0.001:
                    pB_traj[g + 1] = 0.0
                    D_traj[g + 1] = 0.0
                    break
                elif pB_traj[g + 1] > 0.999:
                    pB_traj[g + 1] = 1.0
                    D_traj[g + 1] = 0.0
                    break

            D_numerics[i, j] = D_traj[-1]
            pB_numerics[i, j] = pB_traj[-1]

        # Optional: print progress per r
        print("r = {:.2f}:".format(r))
        print("Analytical D_eq:", D_analytical[i])
        print("Numerical D_eq: ", D_numerics[i])

    # =============================================================================
    # Plot D_eq vs alpha (analytical vs numerical)
    # =============================================================================

    colors = ['b', 'c', 'g', 'm', 'r', 'y']  # one per r

    plt.figure(figsize=(20, 12))
    for i in range(n_r):
        plt.plot(
            alphas,
            D_analytical[i],
            linestyle='--',
            color=colors[i],
            linewidth=6,
            alpha=0.5
        )
        plt.plot(
            alphas,
            D_numerics[i],
            label=r"$r={:.2f}$".format(res[i]),
            linestyle='-',
            color=colors[i],
            linewidth=3
        )
    plt.xlabel(r"$\alpha$", fontsize=45)
    plt.ylabel(r"$D_{eq}$", fontsize=45)
    plt.legend(fontsize=36, frameon=True, fancybox=True)
    plt.title(
        r"$t = {:.2f}$, $s = {:.2f}$".format(t, s),
        fontsize=45
    )
    plt.savefig(
        "Deq_vs_alpha_pA0_{}_pB0_{}_D0_{}_s_{}_t_{}.png".format(pA0, pB0, D0, s, t),
        dpi=150, bbox_inches="tight"
    )
    plt.close()