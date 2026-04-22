# haploids. plots equilibrium pB as a heatmap on (r,t) space.

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

plt.rcParams.update({'font.size': 55})


def mean_fitness(pA, pB, D, s, t):  # pA, pB = freqs of A1, B1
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
    pA0B1 = (1 - pA) * pB - D
    pA1B0 = pA * (1 - pB) - D
    pA1B1 = pA * pB + D

    pA_new = (1 / mean_fitness) * (pA1B0 * (1 - t * pA - s) + pA1B1 * (1 - t * pA))
    pB_new = (1 / mean_fitness) * (pA0B1 * (1 - t * (1 - pA) - s) + pA1B1 * (1 - t * pA))
    D_new = (1 - r) * ((1 / mean_fitness) * (1 - t * pA) * (pA * pB + D) - pA_new * pB_new)

    return pA_new, pB_new, D_new


n_gen = 5000
pA = 0.1
pB = 0.1
D = 0
s = 0.2

res = np.arange(0, 0.51, 0.01)
tes = np.arange(0, 0.31, 0.01)

qA = 1 - pA
qB = 1 - pB

pAs_sel_eqs_2d = np.zeros((len(tes), len(res)))
pBs_sel_eqs_2d = np.zeros((len(tes), len(res)))
Ds_sel_eqs_2d = np.zeros((len(tes), len(res)))
mean_fitnesses_sel_eqs_2d = np.zeros((len(tes), len(res)))

for i in range(len(tes)):
    t = tes[i]
    print("i: ", i, " , out of: ", len(tes))

    for j in range(len(res)):
        r = res[j]
        print("j: ", j, " out of: ", len(res))

        pAs_machinery = np.zeros(n_gen)
        pAs_machinery[0] = pA
        pBs_machinery = np.zeros(n_gen)
        pBs_machinery[0] = pB
        Ds_machinery = np.zeros(n_gen)
        Ds_machinery[0] = D

        pAs_sel_eqs = np.zeros(n_gen)
        pAs_sel_eqs[0] = pA
        pBs_sel_eqs = np.zeros(n_gen)
        pBs_sel_eqs[0] = pB
        Ds_sel_eqs = np.zeros(n_gen)
        Ds_sel_eqs[0] = D

        mean_ftn = np.zeros(n_gen)
        mean_ftn[0] = mean_fitness(pA, pB, D, s, t)

        for g in range(n_gen - 1):
            pAs_sel_eqs[g + 1], pBs_sel_eqs[g + 1], Ds_sel_eqs[g + 1] = new_pApBD_selection_equations(
                pAs_sel_eqs[g],
                pBs_sel_eqs[g],
                Ds_sel_eqs[g],
                s,
                t,
                r,
                mean_ftn[g]
            )

            mean_ftn[g + 1] = mean_fitness(
                pAs_sel_eqs[g + 1],
                pBs_sel_eqs[g + 1],
                Ds_sel_eqs[g + 1],
                s,
                t
            )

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

        pAs_sel_eqs_2d[i, j] = pAs_sel_eqs[g + 1]
        pBs_sel_eqs_2d[i, j] = pBs_sel_eqs[g + 1]
        Ds_sel_eqs_2d[i, j] = Ds_sel_eqs[g + 1]
        mean_fitnesses_sel_eqs_2d[i, j] = mean_ftn[g + 1]

np.save(
    'pA_sel_eqs_haploids_heatmap_r_vs_t_s_{}.npy'.format(round(s, 2)),
    np.transpose(pAs_sel_eqs_2d)
)
np.save(
    'pB_sel_eqs_haploids_heatmap_r_vs_t_s_{}.npy'.format(round(s, 2)),
    np.transpose(pBs_sel_eqs_2d)
)
np.save(
    'D_sel_eqs_haploids_heatmap_r_vs_t_s_{}.npy'.format(round(s, 2)),
    np.transpose(Ds_sel_eqs_2d)
)
np.save(
    'mean_ftn_haploids_heatmap_r_vs_t_s_{}.npy'.format(round(s, 2)),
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

# r crit:
critical_r_analytical = (2 * tes * (-2 + s + np.sqrt(s**2 + tes**2))) / (-4 + 4 * s + tes**2)

palette = sns.color_palette("coolwarm")

fig, ax = plt.subplots(figsize=(27, 27))
palette = sns.color_palette("coolwarm")
ax = sns.heatmap(pBs_sel_eqs_2d_pd, linewidth=0.5, cmap=palette)
ax2 = plt.twinx()
sns.lineplot(data=critical_r_analytical, ax=ax2, linewidth=5, color='black', linestyle='dashed')
plt.ylim(res[0], res[-1])
ax.invert_yaxis()

ax2.set_yticks([])

# plt.ylabel(r'$r$')
# plt.xlabel(r'$t$')

plt.title(
    r"$s = {}$".format(round(s, 2))
)
plt.savefig(
    'pB_sel_eq_haploids_heatmap_r_vs_t_s_{}.png'.format(round(s, 2))
)
plt.close()