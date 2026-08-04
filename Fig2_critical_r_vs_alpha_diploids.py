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
ALPHAS = np.arange(0.000, 0.2, 0.001)   # for t > s
#ALPHAS = np.arange(0.05, 0.19, 0.001)    # for s > t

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


"""
Compute and plot the critical recombination fraction r_c(kappa) for the
frequency-independent (constant-fitness / Wright 1952, l=0) analogue of the
manuscript's model, using ONLY Bodmer & Felsenstein's (1967) own equations:

  - Table 4 fitness scheme (alpha_BF, beta, gamma, delta)
  - eq. (20): D_eq(r) for the l=0 (Wright) special case
  - eq. (27): necessary stability condition on r (general l, m)
  - eq. (28): characteristic equation (as a 2x2 matrix / its eigenvalues)
    whose roots must both have modulus < 1 for sufficient stability

Mapping used (derived earlier from the manuscript's constant-fitness
analogue, with h = t/2, i.e. evaluated at pA = qA = 1/2):

    beta      = 0
    gamma     = kappa / (1 - h + kappa)
    delta     = (kappa - s/2) / (1 - h + kappa)
    alpha_BF  = (kappa + s/2) / (1 - h + kappa)

which gives l = 2*(beta+gamma) - (alpha_BF+delta) = 0 identically
(B&F's "case considered by WRIGHT (1952)"), and m = delta - alpha_BF
= -s / (1 - h + kappa).
"""


# ---------------------------------------------------------------------------
# 1. Table 4 parameters from (t, s, kappa), at h = t/2
# ---------------------------------------------------------------------------
def bf_parameters(t, s, kappa):
    """Return (alpha_BF, beta, gamma, delta) via the derived mapping."""
    h = t / 2.0
    denom = 1.0 - h + kappa
    beta = 0.0
    gamma = kappa / denom
    delta = (kappa - s / 2.0) / denom
    alpha_bf = (kappa + s / 2.0) / denom
    return alpha_bf, beta, gamma, delta


def l_and_m(alpha_bf, beta, gamma, delta):
    l = 2.0 * (beta + gamma) - (alpha_bf + delta)
    m = delta - alpha_bf
    return l, m


# ---------------------------------------------------------------------------
# 2. Equilibrium D for the l = 0 (Wright 1952) special case, eq. (20):
#       16 m D^2 - 32 r D - m = 0
#    Physical branch: D = 1/4 at r = 0, decreasing towards 0 as r grows.
# ---------------------------------------------------------------------------
def D_eq_wright(r, m):
    if abs(m) < 1e-14:
        return 0.0
    return (4.0 * r - np.sqrt(16.0 * r**2 + m**2)) / (4.0 * m)


# ---------------------------------------------------------------------------
# 3. Stability check at a given r: condition (27) AND eq. (28) Bodmer and Felsenstein 1967.
# ---------------------------------------------------------------------------
def is_stable(r, alpha_bf, beta, gamma, delta, l, m):
    D = D_eq_wright(r, m)
    if not (-0.25 <= D <= 0.25):
        return False  # unphysical equilibrium
    x = D + 0.25

    # --- condition (27), p.247, Bodmer and Felsenstein 1967 ---
    cond27 = r > -(l + m) / 4.0 + (3.0 * l + m) * x - 6.0 * l * x**2

    # --- w_e, p.247 ---
    w_e = (1.0 - 2.0 * delta * x**2 - 2.0 * alpha_bf * (0.5 - x) ** 2
           - 4.0 * (beta + gamma) * x * (0.5 - x))
    if w_e <= 0:
        return False  # unphysical mean fitness

    # --- eq. (28), p.248, Bodmer and Felsenstein 1967 verbatim coefficients for A*lambda^2+B*lambda+C=0 ---
    A_coef = w_e**2
    B_coef = -w_e * (2.0 - 2.0 * delta * x - 2.0 * alpha_bf * (0.5 - x)
                      - 0.5 * (beta + gamma))
    C_coef = (1.0
              + 4.0 * x * (0.5 - x) * beta * gamma
              + 4.0 * delta * alpha_bf * x * (0.5 - x)
              - 2.0 * delta * x
              - 2.0 * alpha_bf * (0.5 - x)
              - 0.5 * (beta + gamma)
              + 2.0 * (beta + gamma) * (delta * x**2 + alpha_bf * (0.5 - x) ** 2))

    roots = np.roots([A_coef, B_coef, C_coef])
    cond28 = np.all(np.abs(roots) < 1.0)

    return bool(cond27 and cond28)


# ---------------------------------------------------------------------------
# 4. For a given (t, s, kappa), scan r from 0 to r_max in steps of dr and
#    return the smallest r at which stability first holds (or NaN if none).
# ---------------------------------------------------------------------------
def find_rc_BF(t, s, alpha, n_rs=5000):
    alpha_bf, beta, gamma, delta = bf_parameters(t, s, alpha)
    l, m = l_and_m(alpha_bf, beta, gamma, delta)

    r_grid = np.linspace(0.5, 0, n_rs)
    for r in r_grid:
        if is_stable(r, alpha_bf, beta, gamma, delta, l, m):
            return r
    return np.nan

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

    rcs_BF = np.array([find_rc_BF(t, s, alpha, n_rs=5000) for alpha in ALPHAS])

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

    # Horizontal line for the special case alpha=0, comment out for s > t
    ax.axhline(
        y=(t**2 - s**2) / (4 * t * (2 - t)),
        linestyle="--",
        linewidth=0.5,
        color="black",
        label=r"$\frac{t^2 - s^2}{4t(2 - t)}$"
    )

    ax.axhline(
        y=0,
        linestyle="-",
        linewidth=0.5,
        color="black"
    )

    ax.plot(ALPHAS, rcs_BF, linestyle='dotted', color='black', linewidth=2, label=r'B&F(1967)')
    ax.axvline(s / 2, linestyle="--", linewidth=1)

    ax.set_xlabel(r"$\alpha$", fontsize=18)
    ax.set_ylabel(r"$r_c$", fontsize=18)
    ax.set_title(
        r"($t = %.1f$, $s = %.1f$)" % (t, s),
        fontsize=18
    )
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    #ax.legend(fontsize=14, loc="best")

    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    # After all ax.plot / ax.axhline / ax.axvline calls, before tight_layout/save
    ax.set_ylim(0.0, 0.5)

    # Use tight layout and save in a standard publishing‑friendly format.
    plt.tight_layout()
    fig.savefig(
        "r_crit_vs_alpha_numerical_eigenvalues_s_{:.2f}_t_{:.2f}.png".format(s, t),
        dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

