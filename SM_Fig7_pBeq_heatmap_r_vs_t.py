"""
Diploid two-locus model (fitness table as in the paper).

Plots the equilibrium frequency pB as a heatmap over (r, t) space for fixed
sign epistasis coefficient s and dominance at locus B (alpha).

Parameters
----------
s : float
    Sign epistasis selection coefficient.
t : float
    NFDS (negative frequency-dependent selection) coefficient.
alpha : float
    Dominance parameter at locus B.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import StrMethodFormatter

# -------------------------------------------------------------------
# Global parameters and grids
# -------------------------------------------------------------------

plt.rcParams.update({'font.size': 55})

n_gen = 5000          # number of generations iterated per (r, t) point
pA = 0.1              # initial allele frequency at locus A
pB = 0.1              # initial allele frequency at locus B
D = 0                 # initial linkage disequilibrium
s = 0.1               # sign epistasis selection coefficient

res = np.arange(0, 0.12, 0.001)   # recombination rates r (x-axis)
tes = np.arange(0, 0.31, 0.001)   # NFDS coefficients t (y-axis)
alpha = 0.01                      # dominance at locus B

qA = 1 - pA
qB = 1 - pB


# -------------------------------------------------------------------
# Diploid fitness and selection–recombination update
# -------------------------------------------------------------------

def mean_fitness(pA, pB, D, alpha):
    """
    Mean fitness at the internal two-locus state (pA, pB, D).

    Uses the diploid fitness matrix from the paper with NFDS coefficient t,
    sign epistasis s, and dominance parameter alpha at locus B.
    """
    qA = 1 - pA
    qB = 1 - pB

    FitnessMatrix = np.array([
        [1 - t * qA + s / 2, 1 - t * qA + alpha,      1 - t / 2,          1 - t / 2 + alpha],
        [1 - t * qA + alpha, 1 - t * qA - s / 2,      1 - t / 2 + alpha,  1 - t / 2],
        [1 - t / 2,          1 - t / 2 + alpha,       1 - t * pA - s / 2, 1 - t * pA + alpha],
        [1 - t / 2 + alpha,  1 - t / 2,              1 - t * pA + alpha,  1 - t * pA + s / 2]
    ])

    # Genotype frequencies in the order: A0B0, A0B1, A1B0, A1B1
    genotype_frequencies = [
        (1 - pA) * (1 - pB) + D,
        (1 - pA) * pB - D,
        pA * (1 - pB) - D,
        pA * pB + D
    ]

    return np.dot(genotype_frequencies,
                  np.dot(genotype_frequencies, FitnessMatrix))


def new_pApBD_sel_eqs(pA, pB, D, r, mean_fitness, alpha):
    """
    One-generation update of (pA, pB, D) under selection and recombination.

    Parameters
    ----------
    pA, pB : float
        Allele frequencies at loci A and B.
    D : float
        Linkage disequilibrium.
    r : float
        Recombination rate.
    mean_fitness : float
        Mean fitness at (pA, pB, D).
    alpha : float
        Dominance at locus B.
    """
    qA = 1 - pA
    qB = 1 - pB

    FitnessMatrix = np.array([
        [1 - t * qA + s / 2, 1 - t * qA + alpha,      1 - t / 2,          1 - t / 2 + alpha],
        [1 - t * qA + alpha, 1 - t * qA - s / 2,      1 - t / 2 + alpha,  1 - t / 2],
        [1 - t / 2,          1 - t / 2 + alpha,       1 - t * pA - s / 2, 1 - t * pA + alpha],
        [1 - t / 2 + alpha,  1 - t / 2,              1 - t * pA + alpha,  1 - t * pA + s / 2]
    ])

    genotype_frequencies = np.array([
        (1 - pA) * (1 - pB) + D,
        (1 - pA) * pB - D,
        pA * (1 - pB) - D,
        pA * pB + D
    ])

    # Recombination tensor M[g1, g2, g_offspring]
    M = np.array([
        [[1,           0,           0,           0],
         [1 / 2,       1 / 2,       0,           0],
         [1 / 2,       0,           1 / 2,       0],
         [(1 - r) / 2, r / 2,       r / 2,       (1 - r) / 2]],

        [[1 / 2,       1 / 2,       0,           0],
         [0,           1,           0,           0],
         [r / 2,       (1 - r) / 2, (1 - r) / 2, r / 2],
         [0,           1 / 2,       0,           1 / 2]],

        [[1 / 2,       0,           1 / 2,       0],
         [r / 2,       (1 - r) / 2, (1 - r) / 2, r / 2],
         [0,           0,           1,           0],
         [0,           0,           1 / 2,       1 / 2]],

        [[(1 - r) / 2, r / 2,       r / 2,       (1 - r) / 2],
         [0,           1 / 2,       0,           1 / 2],
         [0,           0,           1 / 2,       1 / 2],
         [0,           0,           0,           1]]
    ])

    # Selection and recombination acting together:
    # FitnessMatrix / mean_fitness rescales to relative fitness.
    g00_selRec = np.dot(genotype_frequencies,
                        np.dot(genotype_frequencies,
                               FitnessMatrix / mean_fitness * M[:, :, 0]))
    g01_selRec = np.dot(genotype_frequencies,
                        np.dot(genotype_frequencies,
                               FitnessMatrix / mean_fitness * M[:, :, 1]))
    g10_selRec = np.dot(genotype_frequencies,
                        np.dot(genotype_frequencies,
                               FitnessMatrix / mean_fitness * M[:, :, 2]))
    g11_selRec = np.dot(genotype_frequencies,
                        np.dot(genotype_frequencies,
                               FitnessMatrix / mean_fitness * M[:, :, 3]))

    # Updated allele frequencies and LD
    pA_next = g10_selRec + g11_selRec
    pB_next = g01_selRec + g11_selRec
    D_next = g00_selRec * g11_selRec - g10_selRec * g01_selRec

    return pA_next, pB_next, D_next


# -------------------------------------------------------------------
# Iterate dynamics on (r, t) grid and store equilibria
# -------------------------------------------------------------------

pAs_sel_eqs_2d = np.zeros((len(tes), len(res)))
pBs_sel_eqs_2d = np.zeros((len(tes), len(res)))
Ds_sel_eqs_2d = np.zeros((len(tes), len(res)))
mean_fitnesses_sel_eqs_2d = np.zeros((len(tes), len(res)))

for i in range(len(tes)):
    t = tes[i]
    print("i:", i, "out of", len(tes))

    for j in range(len(res)):
        r = res[j]
        print("  j:", j, "out of", len(res))

        # Trajectories for this (t, r)
        pAs_sel_eqs = np.zeros(n_gen)
        pBs_sel_eqs = np.zeros(n_gen)
        Ds_sel_eqs = np.zeros(n_gen)

        pAs_sel_eqs[0] = pA
        pBs_sel_eqs[0] = pB
        Ds_sel_eqs[0] = D

        mean_ftn = np.zeros(n_gen)
        mean_ftn[0] = mean_fitness(pA, pB, D, alpha)

        # Forward iteration until equilibrium or boundary fixation
        for g in range(n_gen - 1):
            pAs_sel_eqs[g + 1], pBs_sel_eqs[g + 1], Ds_sel_eqs[g + 1] = new_pApBD_sel_eqs(
                pAs_sel_eqs[g],
                pBs_sel_eqs[g],
                Ds_sel_eqs[g],
                r,
                mean_ftn[g],
                alpha
            )
            mean_ftn[g + 1] = mean_fitness(
                pAs_sel_eqs[g + 1],
                pBs_sel_eqs[g + 1],
                Ds_sel_eqs[g + 1],
                alpha
            )

            # Absorbing boundaries: loss or fixation at either locus
            if pAs_sel_eqs[g + 1] < 0.001:
                pAs_sel_eqs[g + 1] = 0
                Ds_sel_eqs[g + 1] = 0
                break
            elif pAs_sel_eqs[g + 1] > 0.999:
                pAs_sel_eqs[g + 1] = 1
                Ds_sel_eqs[g + 1] = 0
                break

            if pBs_sel_eqs[g + 1] < 0.001:
                pBs_sel_eqs[g + 1] = 0
                Ds_sel_eqs[g + 1] = 0
                break
            elif pBs_sel_eqs[g + 1] > 0.999:
                pBs_sel_eqs[g + 1] = 1
                Ds_sel_eqs[g + 1] = 0
                break

        # Store last state as equilibrium for this (t, r)
        pAs_sel_eqs_2d[i, j] = pAs_sel_eqs[g + 1]
        pBs_sel_eqs_2d[i, j] = pBs_sel_eqs[g + 1]
        Ds_sel_eqs_2d[i, j] = Ds_sel_eqs[g + 1]
        mean_fitnesses_sel_eqs_2d[i, j] = mean_ftn[g + 1]


# -------------------------------------------------------------------
# Save arrays and build DataFrames for plotting
# -------------------------------------------------------------------

np.save(
    'pA_sel_eqs_final_fitness_table_heatmap_r_vs_t_alpha_{}_s_{}.npy'
    .format(round(alpha, 2), round(s, 2)),
    np.transpose(pAs_sel_eqs_2d)
)
np.save(
    'pB_sel_eqs_final_fitness_table_heatmap_r_vs_t_alpha_{}_s_{}.npy'
    .format(round(alpha, 2), round(s, 2)),
    np.transpose(pBs_sel_eqs_2d)
)
np.save(
    'D_sel_eqs_final_fitness_table_heatmap_r_vs_t_alpha_{}_s_{}.npy'
    .format(round(alpha, 2), round(s, 2)),
    np.transpose(Ds_sel_eqs_2d)
)
np.save(
    'mean_ftn_final_fitness_table_heatmap_r_vs_t_alpha_{}_s_{}.npy'
    .format(round(alpha, 2), round(s, 2)),
    np.transpose(mean_fitnesses_sel_eqs_2d)
)

pAs_sel_eqs_2d_pd = pd.DataFrame(
    np.transpose(pAs_sel_eqs_2d),
    columns=np.around(tes, 3),
    index=np.around(res, 3)
)
pBs_sel_eqs_2d_pd = pd.DataFrame(
    np.transpose(pBs_sel_eqs_2d),
    columns=np.around(tes, 3),
    index=np.around(res, 3)
)
Ds_sel_eqs_2d_pd = pd.DataFrame(
    np.transpose(Ds_sel_eqs_2d),
    columns=np.around(tes, 3),
    index=np.around(res, 3)
)
mean_fitnesses_sel_eqs_2d_pd = pd.DataFrame(
    np.transpose(mean_fitnesses_sel_eqs_2d),
    columns=np.around(tes, 3),
    index=np.around(res, 3)
)

# -------------------------------------------------------------------
# Plotting
# -------------------------------------------------------------------

#r crit when alpha=0:
#boundary = (tes**2 - s**2) / (8*tes*(1-tes/2))
#r crit when alpha>0:
boundary = ((s**2)*((s**2)*((1/16)*tes + (1/8)*alpha) - tes*alpha*((1/4)*tes + (1/2)*alpha) - (1/16)*s*np.sqrt(16*(tes**2)*(alpha**2) + (s**2)*(tes -2*alpha)**2)))/(2*tes*alpha*((s**2)*((1/2)*tes - alpha -1) + tes*alpha*(2-tes+2*alpha)))
palette = sns.color_palette("coolwarm")

fig, ax = plt.subplots(figsize=(27, 27))
palette = sns.color_palette("coolwarm")
ax = sns.heatmap(pBs_sel_eqs_2d_pd, linewidth=0.5, cmap=palette)
ax2 = plt.twinx()
sns.lineplot(data=boundary, linewidth=5, color='black', linestyle='dashed', ax=ax2)
plt.ylim(res[0], res[-1])
ax.invert_yaxis()
ax2.set_yticks([])
#plt.ylabel(r'$r$')
#plt.xlabel(r'$t$')
plt.title(
        r"$\alpha = {}, s = {}$".format(round(alpha, 2), round(s, 2)))
plt.savefig('pB_sel_eq_old_fitness_table_heatmap_r_vs_t_alpha_{}_s_{}.png'.format(round(alpha,2), round(s,2)))
plt.close()