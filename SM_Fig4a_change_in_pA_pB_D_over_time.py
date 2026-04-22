"""
Compare haploid dynamics from the machinery approximation and the full
selection–recombination equations.

The script tracks allele frequencies pA and pB, linkage disequilibrium D,
and mean fitness across generations for both update rules, then plots the
trajectories for direct visual comparison.
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 45})


# -------------------------------------------------------------------
# Update rules
# -------------------------------------------------------------------

def new_pApBD_machinery(pA, pB, D, s, t, r):
    """
    One-generation update using the machinery approximation.
    """
    qB = 1 - pB
    qA = 1 - pA

    wbar = 1 + 2 * D * s - pB * s - pA * (qB - pB) * s - t * (1 - 2 * pA * qA)
    aA = (t * (qA - pA) - s * (qB - pB)) / wbar
    aB = (-s * (qA - pA)) / wbar
    aAB = 2 * s / wbar

    delta_pA = aA * pA * qA + aB * D + aAB * (qA - pA) * D
    delta_pB = aA * D + aB * pB * qB + aAB * (qB - pB) * D

    delta_D = (
        (1 - r) * (
            aA * (qA - pA) * D
            + aB * (qB - pB) * D
            + aAB * (
                pA * qA * pB * qB
                + (qA - pA) * (qB - pB) * D
                - D**2
            )
            - delta_pA * delta_pB
        )
        - r * D
    )

    return pA + delta_pA, pB + delta_pB, D + delta_D


def mean_fitness(pA, pB, D, s, t):
    """
    Mean fitness for the haploid two-locus model.

    Here pA and pB are the frequencies of alleles A1 and B1.
    """
    pA0B0 = (1 - pA) * (1 - pB) + D
    pA0B1 = (1 - pA) * pB - D
    pA1B0 = pA * (1 - pB) - D
    pA1B1 = pA * pB + D

    return (
        pA0B0 * (1 - t * (1 - pA))
        + pA1B0 * (1 - t * pA - s)
        + pA0B1 * (1 - t * (1 - pA) - s)
        + pA1B1 * (1 - t * pA)
    )


def new_pApBD_selection_equations(pA, pB, D, s, t, r, mean_fitness):
    """
    One-generation update using the full selection–recombination equations.
    """
    pA0B1 = (1 - pA) * pB - D
    pA1B0 = pA * (1 - pB) - D
    pA1B1 = pA * pB + D

    pA_new = (1 / mean_fitness) * (
        pA1B0 * (1 - t * pA - s) + pA1B1 * (1 - t * pA)
    )
    pB_new = (1 / mean_fitness) * (
        pA0B1 * (1 - t * (1 - pA) - s) + pA1B1 * (1 - t * pA)
    )
    D_new = (1 - r) * (
        (1 / mean_fitness) * (1 - t * pA) * (pA * pB + D) - pA_new * pB_new
    )

    return pA_new, pB_new, D_new


# -------------------------------------------------------------------
# Parameters and initial conditions
# -------------------------------------------------------------------

n_gen = 1500
pA = 0.1
pB = 0.1
D = 0
s = 0.15
t = 0.3
r = 0.25

# Trajectories from the machinery approximation
pAs_machinery = np.zeros(n_gen)
pBs_machinery = np.zeros(n_gen)
Ds_machinery = np.zeros(n_gen)

pAs_machinery[0] = pA
pBs_machinery[0] = pB
Ds_machinery[0] = D

# Trajectories from the full selection equations
pAs_sel_eqs = np.zeros(n_gen)
pBs_sel_eqs = np.zeros(n_gen)
Ds_sel_eqs = np.zeros(n_gen)

pAs_sel_eqs[0] = pA
pBs_sel_eqs[0] = pB
Ds_sel_eqs[0] = D

# Mean-fitness trajectories for the two update rules
mean_fitnesses_machinery = np.zeros(n_gen)
mean_fitnesses_sel_eqs = np.zeros(n_gen)

mean_fitnesses_machinery[0] = mean_fitness(pA, pB, D, s, t)
mean_fitnesses_sel_eqs[0] = mean_fitness(pA, pB, D, s, t)


# -------------------------------------------------------------------
# Forward iteration through generations
# -------------------------------------------------------------------

for g in range(n_gen - 1):
    # Machinery approximation
    pAs_machinery[g + 1], pBs_machinery[g + 1], Ds_machinery[g + 1] = new_pApBD_machinery(
        pAs_machinery[g],
        pBs_machinery[g],
        Ds_machinery[g],
        s,
        t,
        r
    )
    mean_fitnesses_machinery[g + 1] = mean_fitness(
        pAs_machinery[g + 1],
        pBs_machinery[g + 1],
        Ds_machinery[g + 1],
        s,
        t
    )

    if pAs_machinery[g + 1] < 0.001:
        pAs_machinery[g + 1] = 0
    elif pAs_machinery[g + 1] > 0.999:
        pAs_machinery[g + 1] = 1

    if pBs_machinery[g + 1] < 0.001:
        pBs_machinery[g + 1] = 0
    elif pBs_machinery[g + 1] > 0.999:
        pBs_machinery[g + 1] = 1

    # Full selection–recombination equations
    pAs_sel_eqs[g + 1], pBs_sel_eqs[g + 1], Ds_sel_eqs[g + 1] = new_pApBD_selection_equations(
        pAs_sel_eqs[g],
        pBs_sel_eqs[g],
        Ds_sel_eqs[g],
        s,
        t,
        r,
        mean_fitnesses_sel_eqs[g]
    )
    mean_fitnesses_sel_eqs[g + 1] = mean_fitness(
        pAs_sel_eqs[g + 1],
        pBs_sel_eqs[g + 1],
        Ds_sel_eqs[g + 1],
        s,
        t
    )

    if pAs_sel_eqs[g + 1] < 0.001:
        pAs_sel_eqs[g + 1] = 0
    elif pAs_sel_eqs[g + 1] > 0.999:
        pAs_sel_eqs[g + 1] = 1

    if pBs_sel_eqs[g + 1] < 0.001:
        pBs_sel_eqs[g + 1] = 0
    elif pBs_sel_eqs[g + 1] > 0.999:
        pBs_sel_eqs[g + 1] = 1


# -------------------------------------------------------------------
# Plot trajectories
# -------------------------------------------------------------------

plt.figure(figsize=(20, 15))

plt.plot(range(n_gen), mean_fitnesses_sel_eqs)
plt.plot(range(n_gen), mean_fitnesses_machinery, label='mean fitness')

plt.plot(range(n_gen), pAs_machinery, label=r'$p_A$')
plt.plot(range(n_gen), pAs_sel_eqs)

plt.plot(range(n_gen), pBs_machinery, label=r'$p_B$')
plt.plot(range(n_gen), pBs_sel_eqs)

plt.plot(range(n_gen), Ds_machinery, label=r'$D$')
plt.plot(range(n_gen), Ds_sel_eqs)

plt.xlabel("generation")
plt.title(r'$r = {}, s = {}, t = {}$'.format(r, s, t))
plt.legend()

plt.savefig(
    "pA_pB_D_over_time_haploids_pA0_{}_pB0_{}_D0_{}_s_{}_t_{}_r_{}.png".format(
        pA, pB, D, s, t, r
    )
)
plt.close()