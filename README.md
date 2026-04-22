This repository contains the analysis code for the two‑locus population‑genetic models used in

    Khudiakova et al., “Sign epistasis extends the effects of balancing selection on genetic diversity” (preprint).
    [bioRxiv: https://www.biorxiv.org/content/10.1101/2025.04.09.647826v1](https://doi.org/10.1101/2025.04.09.647826)

The scripts reproduce the numerical results and figures from the main text and Supplementary Material, comparing analytical predictions to simulations for both haploid and diploid models.

The models focus on:

    A two‑locus, two‑allele system with recombination rate r

    Sign epistasis selection coefficient s

    Negative frequency‑dependent selection (NFDS) coefficient t

    Dominance at locus B (α, in the diploid model)

    Equilibrium allele frequencies pA,pB, linkage disequilibrium D, and critical recombination rate r_c

Repository contents

The main scripts are named by the figure they reproduce:

    Fig2_critical_r_vs_alpha_diploids.py
    Computes the critical recombination rate r_c(α) for the diploid model by numerical stability analysis (eigenvalues of the Jacobian) and compares it with the analytical expression used in Figure 2.

    SM_Fig4a_change_in_pA_pB_D_over_time.py
    Simulates the temporal dynamics of pA​, pB​, D, and mean fitness over generations, comparing the “machinery” approximation to the full selection–recombination recursion (Supplementary Figure 4a).

    SM_Fig4b_Deq_haploids.py
    Computes and plots equilibrium linkage disequilibrium Deq in the haploid model as a function of the sign epistasis coefficient s and other parameters (Supplementary Figure 4b).

    SM_Fig5_heatmap_pBeq_r_vs_t.py
    Produces a heatmap of equilibrium pB on the (r,t) plane for the haploid model, including the analytical critical recombination boundary where available (Supplementary Figure 5).

    SM_Fig6_Deq_diploids.py
    Computes and plots equilibrium linkage disequilibrium DeqDeq​ for the diploid model as a function of α, r, and t (Supplementary Figure 6).

    SM_Fig7_pBeq_heatmap_r_vs_t.py
    Produces a heatmap of equilibrium pB​ on the (r,t) plane for the diploid model with dominance α (Supplementary Figure 7).

Each script:

    Defines the relevant fitness function (mean_fitness) from the fitness table in the paper

    Implements the corresponding recursion for (pA,pB,D) (e.g. new_pApBD_selection_equations / new_pApBD_sel_eqs)

    Iterates the dynamics on a 1D or 2D parameter grid

    Saves numerical results (e.g. .npy arrays) and generates the figure used in the paper

Model parameters

Across the scripts, the main parameters are:

    s: sign epistasis selection coefficient

    t: NFDS coefficient

    alpha: dominance parameter at locus B (diploid models only)

    r: recombination rate between the two loci

    pA, pB: allele frequencies at loci A and B

    D: linkage disequilibrium

Initial conditions, grid ranges, and iteration lengths are defined near the top of each script (e.g. n_gen, res, ses, tes, alphas).
Requirements

All scripts use the standard scientific Python stack:

    Python ≥ 3.8

    NumPy

    Matplotlib

    pandas (for data tables / heatmaps)

    Seaborn (for heatmaps)

You can install the dependencies with:

bash
pip install numpy matplotlib pandas seaborn

or via conda / mamba:

bash
conda install numpy matplotlib pandas seaborn

How to run the scripts

From the repository root, run individual figure scripts with Python. For example:

bash
# Critical recombination rate r_c versus alpha (Figure 2)
python Fig2_critical_r_vs_alpha_diploids.py

# SM Figure 4a: trajectories of pA, pB, D and mean fitness over time
python SM_Fig4a_change_in_pA_pB_D_over_time.py

# SM Figure 4b: Deq in haploids
python SM_Fig4b_Deq_haploids.py

# SM Figure 5: heatmap of pB_eq in haploids on (r,t)
python SM_Fig5_heatmap_pBeq_r_vs_t.py

# SM Figure 6: Deq in diploids
python SM_Fig6_Deq_diploids.py

# SM Figure 7: heatmap of pB_eq in diploids on (r,t)
python SM_Fig7_pBeq_heatmap_r_vs_t.py

Each script writes its output to:

    Figure files (e.g. .png / .pdf) with filenames that encode the key parameter values

    .npy arrays containing the underlying equilibrium surfaces and trajectories

You can adjust parameters such as s, t, alpha, r, and n_gen directly in the script headers to explore additional regimes beyond those shown in the paper.
Reproducing the figures in the preprint

To reproduce the figures in the preprint as closely as possible:

    Ensure you are using a recent version of Matplotlib (≥ 3.7) and Seaborn.

    Run each Fig* or SM_Fig* script without modifying the default parameters.

    The resulting figures should match the corresponding panels in the main text and Supplementary Material up to minor differences in font rendering.

If you change parameter ranges, grid resolution, or plotting styles, you may obtain slightly different visualizations, but the qualitative behaviour should remain the same.
Citation

If you use this code, please cite:

    Khudiakova et al., “Sign epistasis extends the effects of balancing selection on genetic diversity” (2025).
    [bioRxiv 2025.04.09.647826. https://www.biorxiv.org/content/10.1101/2025.04.09.647826v1](https://doi.org/10.1101/2025.04.09.647826)


License

This code is released under the MIT License, a permissive open‑source license that allows reuse, modification, and redistribution with attribution.

Contact

For questions, comments, or bug reports, please contact:

    Ksenia Khudiakova — <khudyakovaks@gmail.com>

You are welcome to open an issue or pull request if you find a problem or would like to contribute improvements.
