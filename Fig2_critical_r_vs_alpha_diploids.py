"""
Computes critical recombination rate r_c for a diploid two-locus model,
comparing numerical (eigenvalue‑based) and analytical results.

This script implements selection dynamics in a diploid two-locus model with
recombination rate r and imprinting‑like parameter alpha, then finds the
smallest r such that the internal equilibrium becomes stable (i.e., r_c).
The numerical result is compared to an analytical expression derived in Khudiakova et al. (2026).

"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


# =============================================================================
# Model parameters and configuration
# =============================================================================

t = 0.2          # NFDS parameter
s = 0.1          # epistatic selection parameter
P_A_INIT = 0.5   # initial allele frequency at locus A
P_B_INIT = 0.5   # initial allele frequency at locus B
STEP_SIZE = 0.00001  # finite‑difference step size for derivatives

# Alpha, the dominance at locus B, range: one of the two blocks should be active
ALPHAS = np.arange(0.000, 0.0234, 0.0001)   # for t > s
# ALPHAS = np.arange(0.05, 0.181, 0.001)    # for s > t

# =============================================================================
# Helper functions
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


def new_pApBD_sel_eqs(pA, pB, D, r, mean_fitness_val, alpha):
    """
    Compute updated (pA, pB, D) after one generation under selection and recombination.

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
    tuple of floats : (g10_selRec + g11_selRec, g01_selRec + g11_selRec,
                      g00_selRec*g11_selRec - g10_selRec*g01_selRec)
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

    # Compute frequency‑weighted fitness contributions for each offspring genotype.
    # fitness_matrix / mean_fitness_val gives relative fitness.
    W = fitness_matrix / mean_fitness_val

    g00_selRec = np.dot(genotype_frequencies, np.dot(genotype_frequencies, W * M[:, :, 0]))
    g01_selRec = np.dot(genotype_frequencies, np.dot(genotype_frequencies, W * M[:, :, 1]))
    g10_selRec = np.dot(genotype_frequencies, np.dot(genotype_frequencies, W * M[:, :, 2]))
    g11_selRec = np.dot(genotype_frequencies, np.dot(genotype_frequencies, W * M[:, :, 3]))

    # pA_new = g10_selRec + g11_selRec
    # pB_new = g01_selRec + g11_selRec
    # D_new = g00_selRec * g11_selRec - g10_selRec * g01_selRec
    return g10_selRec + g11_selRec, g01_selRec + g11_selRec, g00_selRec * g11_selRec - g10_selRec * g01_selRec


def der_in_pA(pA, pB, D, step_size, alpha, r):
    """
    Numerically compute derivative of the selection–recombination map with respect
    to pA at the point (pA, pB, D, alpha, r).

    Returns the finite‑difference approximation of
        ∂(ΔpA, ΔpB, ΔD) / ∂pA.
    """
    mean_ftn1 = mean_fitness(pA, pB, D, alpha)
    pA_next1, pB_next1, D_next1 = new_pApBD_sel_eqs(
        pA, pB, D, r, mean_ftn1, alpha
    )
    vec1 = np.array([pA_next1 - pA, pB_next1 - pB, D_next1 - D])

    mean_ftn2 = mean_fitness(pA + step_size, pB, D, alpha)
    pA_next2, pB_next2, D_next2 = new_pApBD_sel_eqs(
        pA + step_size, pB, D, r, mean_ftn2, alpha
    )
    vec2 = np.array([pA_next2 - (pA + step_size), pB_next2 - pB, D_next2 - D])

    return (vec2 - vec1) / step_size


def der_in_pB(pA, pB, D, step_size, alpha, r):
    """
    Numerically compute derivative with respect to pB.
    """
    mean_ftn1 = mean_fitness(pA, pB, D, alpha)
    pA_next1, pB_next1, D_next1 = new_pApBD_sel_eqs(
        pA, pB, D, r, mean_ftn1, alpha
    )
    vec1 = np.array([pA_next1 - pA, pB_next1 - pB, D_next1 - D])

    mean_ftn2 = mean_fitness(pA, pB + step_size, D, alpha)
    pA_next2, pB_next2, D_next2 = new_pApBD_sel_eqs(
        pA, pB + step_size, D, r, mean_ftn2, alpha
    )
    vec2 = np.array([pA_next2 - pA, pB_next2 - (pB + step_size), D_next2 - D])

    return (vec2 - vec1) / step_size


def der_in_D(pA, pB, D, step_size, alpha, r):
    """
    Numerically compute derivative with respect to D.
    """
    mean_ftn1 = mean_fitness(pA, pB, D, alpha)
    pA_next1, pB_next1, D_next1 = new_pApBD_sel_eqs(
        pA, pB, D, r, mean_ftn1, alpha
    )
    vec1 = np.array([pA_next1 - pA, pB_next1 - pB, D_next1 - D])

    mean_ftn2 = mean_fitness(pA, pB, D + step_size, alpha)
    pA_next2, pB_next2, D_next2 = new_pApBD_sel_eqs(
        pA, pB, D + step_size, r, mean_ftn2, alpha
    )
    vec2 = np.array([pA_next2 - pA, pB_next2 - pB, D_next2 - (D + step_size)])

    return (vec2 - vec1) / step_size


# =============================================================================
# Main numerical computation
# =============================================================================

if __name__ == "__main__":
    critical_r_numerics = np.zeros(len(ALPHAS))

    print("Computing numerical r_c values...")
    for i, alpha in enumerate(ALPHAS):
        for j, r in enumerate(np.flip(np.arange(0.0, 0.505, 0.001))):
            # Compute D corresponding to the internal equilibrium
            D = np.sqrt(
                (r * (1 - 0.5 * t + alpha))**2 / s**2 + 1/16
            ) - r * (1 - 0.5 * t + alpha) / s

            # Build the Jacobian matrix numerically
            jacobian = np.array([
                der_in_pA(P_A_INIT, P_B_INIT, D, STEP_SIZE, alpha, r),
                der_in_pB(P_A_INIT, P_B_INIT, D, STEP_SIZE, alpha, r),
                der_in_D(P_A_INIT, P_B_INIT, D, STEP_SIZE, alpha, r)
            ])

            # Find the largest eigenvalue
            eigvals = np.linalg.eigvals(jacobian)
            max_eig = np.max(eigvals.real)  # max real part

            if max_eig < 0:
                critical_r_numerics[i] = r
                break
    else:
        print("Finished numerical r_c computation.")

    # Analytical critical recombination rate
    numerator = (
        s * np.sqrt((4 * t * ALPHAS)**2 + (s * (t - 2 * ALPHAS))**2)
        - (t + 2 * ALPHAS) * (s**2 - 4 * t * ALPHAS)
    )
    denominator = (2 - t + 2 * ALPHAS) * (s**2 - 2 * t * ALPHAS)

    critical_r_analytical = (s**2 / (16 * ALPHAS * t)) * (numerator / denominator)

    # =============================================================================
    # Generate figure
    # =============================================================================

    plt.rcParams.update({
        "font.size": 16,
        "axes.labelsize": 18,
        "axes.titlesize": 20,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
    })

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.plot(
        ALPHAS,
        critical_r_analytical,
        linestyle="--",
        linewidth=3,
        color="C0",
        label=r"Analytical $r_c$"
    )
    ax.plot(
        ALPHAS,
        critical_r_numerics,
        linestyle="-",
        linewidth=1,
        color="C1",
        label=r"Numeric $r_c$"
    )

    # Horizontal line for the special case alpha=0
    ax.axhline(
        y=(t**2 - s**2) / (4 * t * (2 - t)),
        linestyle="-",
        linewidth=1,
        color="black",
        label=r"$\frac{t^2 - s^2}{4t(2 - t)}$"
    )

    ax.set_xlabel(r"$\alpha$", fontsize=18)
    ax.set_ylabel(r"$r_c$", fontsize=18)
    ax.set_title(
        r"Diploid two‑locus model: critical recombination rate $r_c$ "
        r"($t = %.1f$, $s = %.1f$)" % (t, s),
        fontsize=18
    )
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    ax.legend(fontsize=14, loc="best")

    # Use tight layout and save in a standard publishing‑friendly format.
    plt.tight_layout()
    fig.savefig(
        "r_crit_vs_alpha_numerical_eigenvalues_s_{:.2f}_t_{:.2f}.pdf".format(s, t),
        dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

