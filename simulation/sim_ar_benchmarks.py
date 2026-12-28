# -*- coding: utf-8 -*-
"""
Benchmarks for the AR(1) simulations with one change point: Bai-Perron and Wild Binary Segmentation.

The series are simulated exactly as in Bai_Perron-Wild_Benchmark (same seed, same steps), and the two
detection functions are the ones from that script:

  Bai-Perron: for every candidate k between 15% and 85% of the sample, an AR(1) regression is fitted
              before k and from k onwards; the k with the smallest total sum of squared residuals wins.
  Wild:       200 random sub-intervals; in each, the largest CUSUM statistic for a change in the mean;
              the location with the largest statistic overall is the estimate. If that location is
              outside 15%-85% of the sample, 0 is stored.

Neither method makes a test decision, so the "rejection rate" sheet is 0, as in the existing files.
The Excel files have the same sheets as the existing benchmark files plus two run-time sheets.
"""
import os
from time import perf_counter

import numpy as np
import pandas as pd

np.random.seed(10)

########################################################################################
########################################################################################
#
#   SETTINGS  -  everything you need to change is in this section
#
#   Part 1: number of replications and output folder.  Always active.
#   Part 2: one block for each case (sample size, change location, parameter values).
#           Exactly ONE block must be active. As delivered, BLOCK 2 is active.
#           A block between three quotation marks is switched OFF.
#           To switch a block ON,  delete the line of three quotation marks above it and the one below it.
#           To switch a block OFF, put a line of three quotation marks above it and one below it.
#           If two blocks are on, the LAST one is used.
#
########################################################################################
########################################################################################

# ===== Part 1: always active ==========================================================

Num = 100                               # number of replications
path_1 = "results/benchmarks/"
                                        # main folder; files go into sub-folders T=.../beta=.../ inside it (created automatically; keep the / at the end)
methods = ["Bai_Perron", "Wild"]        # benchmarks to run on the same simulated series; delete one to run only the other
trim = 0.15                             # candidates for the change point: from 15% to 85% of the sample
n_intervals = 200                       # Wild: number of random sub-intervals
wild_seed = 10                          # Wild: seed for the random sub-intervals (None = different every run)

# ===== Part 2: one block ON, the others OFF ===========================================

# ============================== BLOCK 1 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 100, change at 60   |   change in the MEAN: 0 -> each value in after_values, with phi = 0.3
# --------------------------------------------------------------------------------------
T = 100                                 # length of the series
tau_change = np.array([60])             # location of the change
change_in = "mean"                      # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.3                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [-0.6, -0.3, 0, 0.3, 0.6]
                                        # values of the MEAN AFTER the change; one Excel file per value
"""

# ============================== BLOCK 2 ==============================
# --------------------------------------------------------------------------------------
# T = 200, change at 120   |   change in the MEAN: 0 -> each value in after_values, with phi = 0.3
# --------------------------------------------------------------------------------------
T = 200                                 # length of the series
tau_change = np.array([120])            # location of the change
change_in = "mean"                      # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.3                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [-0.6, -0.3, 0, 0.3, 0.6]
                                        # values of the MEAN AFTER the change; one Excel file per value

# ============================== BLOCK 3 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 300, change at 180   |   change in the MEAN: 0 -> each value in after_values, with phi = 0.3
# --------------------------------------------------------------------------------------
T = 300                                 # length of the series
tau_change = np.array([180])            # location of the change
change_in = "mean"                      # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.3                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [-0.6, -0.3, 0, 0.3, 0.6]
                                        # values of the MEAN AFTER the change; one Excel file per value
"""

# ============================== BLOCK 4 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 100, change at 60   |   change in PHI: 0.3 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 100                                 # length of the series
tau_change = np.array([60])             # location of the change
change_in = "phi"                       # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.3                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [-0.3, 0, 0.6, 0.9]
                                        # values of PHI AFTER the change; one Excel file per value
"""

# ============================== BLOCK 5 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 200, change at 120   |   change in PHI: 0.3 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 200                                 # length of the series
tau_change = np.array([120])            # location of the change
change_in = "phi"                       # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.3                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [-0.3, 0, 0.6, 0.9]
                                        # values of PHI AFTER the change; one Excel file per value
"""

# ============================== BLOCK 6 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 300, change at 180   |   change in PHI: 0.3 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 300                                 # length of the series
tau_change = np.array([180])            # location of the change
change_in = "phi"                       # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.3                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [-0.3, 0, 0.6, 0.9]
                                        # values of PHI AFTER the change; one Excel file per value
"""

# ============================== BLOCK 7 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 100, change at 60   |   change in SIGMA: 0.5 -> each value in after_values, with phi = 0.3
# --------------------------------------------------------------------------------------
T = 100                                 # length of the series
tau_change = np.array([60])             # location of the change
change_in = "sigma"                     # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.3                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [0.1, 0.3, 0.7, 0.9]
                                        # values of SIGMA AFTER the change; one Excel file per value
"""

# ============================== BLOCK 8 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 200, change at 120   |   change in SIGMA: 0.5 -> each value in after_values, with phi = 0.3
# --------------------------------------------------------------------------------------
T = 200                                 # length of the series
tau_change = np.array([120])            # location of the change
change_in = "sigma"                     # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.3                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [0.1, 0.3, 0.7, 0.9]
                                        # values of SIGMA AFTER the change; one Excel file per value
"""

# ============================== BLOCK 9 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 300, change at 180   |   change in SIGMA: 0.5 -> each value in after_values, with phi = 0.3
# --------------------------------------------------------------------------------------
T = 300                                 # length of the series
tau_change = np.array([180])            # location of the change
change_in = "sigma"                     # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.3                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [0.1, 0.3, 0.7, 0.9]
                                        # values of SIGMA AFTER the change; one Excel file per value
"""

# ============================== BLOCK 10 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 100, change at 60   |   change in the MEAN: 0 -> each value in after_values, with phi = 0.5
# --------------------------------------------------------------------------------------
T = 100                                 # length of the series
tau_change = np.array([60])             # location of the change
change_in = "mean"                      # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.5                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [-0.6, -0.3, 0, 0.3, 0.6]
                                        # values of the MEAN AFTER the change; one Excel file per value
"""

# ============================== BLOCK 11 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 200, change at 120   |   change in the MEAN: 0 -> each value in after_values, with phi = 0.5
# --------------------------------------------------------------------------------------
T = 200                                 # length of the series
tau_change = np.array([120])            # location of the change
change_in = "mean"                      # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.5                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [-0.6, -0.3, 0, 0.3, 0.6]
                                        # values of the MEAN AFTER the change; one Excel file per value
"""

# ============================== BLOCK 12 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 300, change at 180   |   change in the MEAN: 0 -> each value in after_values, with phi = 0.5
# --------------------------------------------------------------------------------------
T = 300                                 # length of the series
tau_change = np.array([180])            # location of the change
change_in = "mean"                      # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.5                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [-0.6, -0.3, 0, 0.3, 0.6]
                                        # values of the MEAN AFTER the change; one Excel file per value
"""

# ============================== BLOCK 13 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 100, change at 60   |   change in PHI: 0.5 -> each value in after_values (1.1 is explosive)
# --------------------------------------------------------------------------------------
T = 100                                 # length of the series
tau_change = np.array([60])             # location of the change
change_in = "phi"                       # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.5                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [-0.1, 0.2, 0.5, 0.8, 1.1]
                                        # values of PHI AFTER the change; one Excel file per value
"""

# ============================== BLOCK 14 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 200, change at 120   |   change in PHI: 0.5 -> each value in after_values (1.1 is explosive)
# --------------------------------------------------------------------------------------
T = 200                                 # length of the series
tau_change = np.array([120])            # location of the change
change_in = "phi"                       # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.5                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [-0.1, 0.2, 0.5, 0.8, 1.1]
                                        # values of PHI AFTER the change; one Excel file per value
"""

# ============================== BLOCK 15 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 300, change at 180   |   change in PHI: 0.5 -> each value in after_values (1.1 is explosive)
# --------------------------------------------------------------------------------------
T = 300                                 # length of the series
tau_change = np.array([180])            # location of the change
change_in = "phi"                       # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.5                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [-0.1, 0.2, 0.5, 0.8, 1.1]
                                        # values of PHI AFTER the change; one Excel file per value
"""

# ============================== BLOCK 16 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 100, change at 60   |   change in SIGMA: 0.5 -> each value in after_values, with phi = 0.5
# --------------------------------------------------------------------------------------
T = 100                                 # length of the series
tau_change = np.array([60])             # location of the change
change_in = "sigma"                     # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.5                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [0.1, 0.3, 0.7, 0.9]
                                        # values of SIGMA AFTER the change; one Excel file per value
"""

# ============================== BLOCK 17 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 200, change at 120   |   change in SIGMA: 0.5 -> each value in after_values, with phi = 0.5
# --------------------------------------------------------------------------------------
T = 200                                 # length of the series
tau_change = np.array([120])            # location of the change
change_in = "sigma"                     # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.5                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [0.1, 0.3, 0.7, 0.9]
                                        # values of SIGMA AFTER the change; one Excel file per value
"""

# ============================== BLOCK 18 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 300, change at 180   |   change in SIGMA: 0.5 -> each value in after_values, with phi = 0.5
# --------------------------------------------------------------------------------------
T = 300                                 # length of the series
tau_change = np.array([180])            # location of the change
change_in = "sigma"                     # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.5                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [0.1, 0.3, 0.7, 0.9]
                                        # values of SIGMA AFTER the change; one Excel file per value
"""

# ===== end of the SETTINGS section ====================================================

try:
    T, tau_change
except NameError:
    raise SystemExit("No settings block is ON. Switch one block on in Part 2 of the SETTINGS section.")
# One sub-folder per sample size and pre-change phi, as in the earlier benchmark archive. Without this, the runs
# for phi = 0.3 and phi = 0.5 would write files with the same names (changes in the mean and in sigma) into one folder.
out_dir = path_1 + "T=%d/beta=%g/" % (T, phi_before)
os.makedirs(out_dir, exist_ok=True)

_file_word = {"mean": "mean", "phi": "beta", "sigma": "sigma"}[change_in]
_before_value = {"mean": mean_before, "phi": phi_before, "sigma": sigma_before}[change_in]
output_names = ["T=%d_AR_%s_%g_to_%g" % (T, _file_word, _before_value, v) for v in after_values]
print("Settings: T =", T, "| change at", int(tau_change[0]), "| replications:", Num)
print("Excel files:", [m + "_" + n + ".xlsx" for m in methods for n in output_names])
print("Folder:", out_dir)


def simulate_ar1(T, tau, alpha, beta, sigma_ts):
    """AR(1) series of length T whose parameters change at observation tau (same steps as the SBS-CE script)."""
    x1 = np.zeros(tau)
    x1[0] = alpha[0] / (1 - beta[0])
    x2 = np.zeros(T - tau)
    x2[0] = alpha[1] / (1 - beta[1])
    eps1 = np.random.normal(0.0, sigma_ts[0], tau + 2)
    eps2 = np.random.normal(0.0, sigma_ts[1], T - tau)
    for i in range(1, tau):
        x1[i] = alpha[0] + beta[0] * x1[i - 1] + eps1[i - 1]
    for i in range(1, T - tau):
        x2[i] = alpha[1] + beta[1] * x2[i - 1] + eps2[i - 1]
    return np.concatenate((x1, x2))


def ar1_ssr(z):
    """Sum of squared residuals of the regression of z[t] on a constant and z[t-1]."""
    X = np.column_stack([np.ones(len(z) - 1), z[:-1]])
    coef = np.linalg.lstsq(X, z[1:], rcond=None)[0]
    resid = z[1:] - X @ coef
    return float(resid @ resid)


def bai_perron_single_break(series, trim_frac=0.15, p=1):
    """Least-squares estimate of one change point (first observation of the second regime)."""
    T_len = len(series)
    lo = int(trim_frac * T_len)
    hi = T_len - int(trim_frac * T_len)
    best_ssr, best_tau = np.inf, -1
    for cand_tau in range(max(lo, p + 2), min(hi, T_len - p - 2)):
        ssr = ar1_ssr(series[:cand_tau]) + ar1_ssr(series[cand_tau:])
        if ssr < best_ssr:
            best_ssr, best_tau = ssr, cand_tau
    return best_tau


def wild_binary_segmentation_single_break(series, rng, n_intervals=200, trim_frac=0.15):
    """Wild Binary Segmentation for one change in the mean; -1 if the estimate is outside the trimmed region."""
    T_len = len(series)
    lo = int(trim_frac * T_len)
    hi = T_len - int(trim_frac * T_len)
    best_stat, best_tau = -np.inf, -1
    for _ in range(n_intervals):
        s = rng.integers(0, T_len - 1)
        e = rng.integers(s + 1, T_len + 1)
        if e - s < 4:
            continue
        sub = series[s:e]
        n_sub = len(sub)
        cum = np.cumsum(sub)
        k = np.arange(1, n_sub)
        left_mean = cum[k - 1] / k
        right_mean = (cum[-1] - cum[k - 1]) / (n_sub - k)
        cusum_stat = np.sqrt(k * (n_sub - k) / n_sub) * np.abs(left_mean - right_mean)
        idx = np.argmax(cusum_stat)
        if cusum_stat[idx] > best_stat:
            best_stat, best_tau = cusum_stat[idx], s + k[idx]
    if best_tau < lo or best_tau > hi:
        return -1
    return int(best_tau)


wild_rng = np.random.default_rng(wild_seed)
for after_value, csv_name in zip(after_values, output_names):
    alpha = np.array([mean_before, mean_before], dtype=float)
    beta = np.array([phi_before, phi_before], dtype=float)
    sigma_ts = np.array([sigma_before, sigma_before], dtype=float)
    if change_in == "mean":
        alpha[1] = after_value
    elif change_in == "phi":
        beta[1] = after_value
    elif change_in == "sigma":
        sigma_ts[1] = after_value
    else:
        raise SystemExit('change_in must be "mean", "phi" or "sigma"')

    tau = int(tau_change[0])
    Mu = {m: [] for m in methods}
    run_time = {m: [] for m in methods}
    Matrix_x_real = np.zeros((T, Num))
    for i1 in range(Num):
        x = simulate_ar1(T, tau, alpha, beta, sigma_ts)
        Matrix_x_real[:, i1] = x
        for m in methods:
            t0 = perf_counter()
            if m == "Bai_Perron":
                est = bai_perron_single_break(x, trim_frac=trim)
            elif m == "Wild":
                est = wild_binary_segmentation_single_break(x, wild_rng, n_intervals=n_intervals, trim_frac=trim)
            else:
                raise SystemExit('methods may contain only "Bai_Perron" and "Wild"')
            run_time[m].append(perf_counter() - t0)
            Mu[m].append(est if est > 0 else 0)          # 0 = no location stored, as in the existing files

    for m in methods:
        with pd.ExcelWriter(out_dir + m + "_" + csv_name + ".xlsx") as writer:
            pd.DataFrame({"column1": Mu[m]}).to_excel(writer, sheet_name="loc")
            pd.DataFrame(np.zeros((T, Num))).to_excel(writer, sheet_name="fitted_data")
            pd.DataFrame(Matrix_x_real).to_excel(writer, sheet_name="simulated_data")
            pd.DataFrame({"alpha": [np.nan] * Num, "beta": [np.nan] * Num, "sigma": [np.nan] * Num}).to_excel(writer, sheet_name="params")
            pd.DataFrame({"rejection rate": [0]}).to_excel(writer, sheet_name="rejection rate")
            pd.DataFrame({"seconds": run_time[m]}).to_excel(writer, sheet_name="run time")
            pd.DataFrame({"replications": [Num], "total seconds": [float(np.sum(run_time[m]))], "mean seconds": [float(np.mean(run_time[m]))],
                          "std seconds": [float(np.std(run_time[m]))]}).to_excel(writer, sheet_name="run time summary")
        loc = np.array(Mu[m]); err = loc[loc > 0] - tau
        if len(err):
            print("%s_%s: location stored in %d of %d; bias %.1f, RMSE %.1f, within 5%% of T: %.0f%%" % (m, csv_name, len(err), Num, err.mean(), np.sqrt((err ** 2).mean()), 100 * (np.abs(err) <= 0.05 * T).mean()))
        else:
            print("%s_%s: location stored in 0 of %d" % (m, csv_name, Num))
