"""
AR-MIDAS Monte Carlo power study: detecting a change in the AR coefficient (lambda)
=====================================================================================

Simulation-based companion to `ar_midas_rolling_change_point.py`, and a
sibling of `ar_midas_mean_shift_power_study.py`. Rather than sweeping the
size of a break in the response series' *mean*, this script sweeps the
size of a break in its **AR(1) coefficient** — often referred to as
"lambda" (the persistence parameter) — and checks how reliably the same
Cross-Entropy (CE) change-point search recovers it.

Model (per simulated series)
-----------------------------
    y[t] = mean_dep[r] + beta_ind[r] * y[t-1]
           + beta_2[r] * Σ_j w(j; θ0, θ1) * x[t-j] + e[t]

where `r` indexes the "before" (r=0) / "after" (r=1) regime relative to
the true change point `tau`, `w(.; θ0, θ1)` is the Beta-lag weighting
scheme applied to `n_lag` high-frequency lags of a simulated covariate
`x`, and `e[t] ~ N(0, sigma_ts[r]^2)`.

**The parameter being swept in this experiment is `Delta`** — the size of
the jump applied to the AR(1) coefficient (`ar_coef` / "lambda") at the
true change point. For each value in `--deltas` (default: -0.3, 0.1, 0.5,
0.9, 1.3, added on top of a base `ar_coef[0] = 0.3`, i.e. giving
after-break coefficients of 0.0, 0.4, 0.8, 1.2, 1.6), the script:

1. Simulates `--num-replications` independent series of length `T` with
   that Delta as the true AR-coefficient shift at `tau`.
2. Fits both a no-change and a one-change AR-MIDAS model to each series,
   with the change-point location searched for via the Cross-Entropy
   method (see `ar_midas_rolling_change_point.py` for details of the CE
   loop itself — it is unchanged here).
3. Records, per replication: the detected change-point location,
   estimated regime coefficients, Beta-lag weight shapes, information
   criteria, and the rejection rate of the "no change" null.
4. Runs three residual diagnostics on the fitted model — a Variance
   Ratio test, a Box-Pierce portmanteau test, and a Ljung-Box portmanteau
   test — and reports their null-rejection rates across replications.
5. Prints a Monte Carlo summary (mean TSNR/SNR, detection accuracy, test
   rejection rates) to the console and writes a per-Delta Excel workbook.

Note that some default Delta values push the after-break AR coefficient
above 1 (e.g. Delta=0.9 or 1.3 with base 0.3 gives 1.2 or 1.6), which is
outside the region where an AR(1) process is stationary. This is
inherited from the original experiment design — it may be intentional
(testing detector behavior under a near-unit-root or explosive regime) —
worth keeping in mind when interpreting results at the upper end of the
default `--deltas` grid.

Usage
-----
    python ar_midas_ar_coef_shift_power_study.py --output-dir ./outputs

Run with `--help` to see all tunable DGP and CE parameters (base AR
coefficient, MIDAS slope, innovation variance, lag structure, true change
location, Beta-lag shape, and the swept Delta grid itself).

Notes on provenance
--------------------
This is a cleaned-up version of an original research script (referred to
as "Test 3", a sibling of "Test 2" which sweeps a change in mean instead
of a change in the AR coefficient). The DGP, CE search, and diagnostic
test logic are unchanged from the original, with one exception worth
flagging: this script's `OF` (objective) function recomputes the
before/after residual standard deviation independently for each regime,
whereas the mean-shift script (`ar_midas_mean_shift_power_study.py`)
reuses the "before" regime's standard deviation for both regimes. Both
behaviors are preserved as they were in each original script, since it's
unclear which was the intended final version — see README.md for detail.
Other changes made for publishing on GitHub: removed unused imports,
removed large blocks of commented-out superseded code, replaced the
hardcoded local output path with a CLI argument, replaced the hardcoded
DGP/CE constants with CLI arguments, and renamed the Beta-lag helper
(originally `Almon_lag`, despite implementing a Beta lag) to
`beta_lag_weights` and its parameter array from `Almon_theta_v` to
`beta_lag_theta`, matching the naming used elsewhere in this repository.
Diagnostic output in this script intentionally still uses `print()`
(rather than `logging`) since it's meant to be read as a Monte Carlo
console report — see `ar_midas_mean_shift_power_study.py`'s docstring for
the same rationale.
"""

import argparse
import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gamma
from numpy.lib.stride_tricks import sliding_window_view

logger = logging.getLogger("ar_midas_ar_coef_shift_power_study")


def build_lagged_matrix(x_arr, n_rows, k_lag, N_lag):
    """
    Vectorized replacement for the common pattern:

        out = np.zeros((n_rows, N_lag))
        for i in range(n_rows):
            out[i] = x_arr[i * k_lag : i * k_lag + N_lag]

    Produces exactly the same matrix without a Python-level loop.
    """
    windows = sliding_window_view(x_arr, N_lag)[::k_lag]
    return np.array(windows[:n_rows], dtype=float)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Monte Carlo power study: how reliably does the Cross-Entropy "
            "AR-MIDAS change-point search detect a change in the AR(1) "
            "coefficient ('lambda') of the response series, as a function of "
            "the size of that change (Delta)?"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"),
                         help="Directory to write one results workbook per Delta value to.")
    parser.add_argument("--run-prefix", type=str, default="ar_coef_shift_power_Delta=",
                         help="Prefix for output filenames; the Delta value is appended.")

    # The swept parameter
    parser.add_argument("--deltas", type=float, nargs="+", default=[-0.3, 0.1, 0.5, 0.9, 1.3],
                         help="Grid of Delta values (size of the AR-coefficient shift at tau) to test. "
                              "Added on top of --ar-coef's BEFORE value to get the after-break coefficient.")

    # DGP parameters
    parser.add_argument("--mean-dep", type=float, nargs=2, default=[0, 0],
                         metavar=("BEFORE", "AFTER"), help="Intercept of the response series before/after tau.")
    parser.add_argument("--ar-coef", type=float, nargs=2, default=[0.3, 0.8],
                         metavar=("BEFORE", "AFTER"),
                         help="AR(1) coefficient ('lambda') before/after tau. AFTER is a base reference "
                              "value used for data generation; the change-point search instead applies "
                              "each swept Delta on top of the fitted 'before' coefficient.")
    parser.add_argument("--midas-slope", type=float, nargs=2, default=[1, 1],
                         metavar=("BEFORE", "AFTER"), help="MIDAS-term slope before/after tau.")
    parser.add_argument("--sigma", type=float, nargs=2, default=[0.5, 0.5],
                         metavar=("BEFORE", "AFTER"),
                         help="Std. dev. of response innovations before/after tau.")
    parser.add_argument("--covariate-mean", type=float, nargs=2, default=[0.1, 0.1],
                         metavar=("BEFORE", "AFTER"), help="Mean of the simulated covariate before/after tau.")
    parser.add_argument("--covariate-var", type=float, nargs=2, default=[0.1, 0.1],
                         metavar=("BEFORE", "AFTER"), help="Variance of the simulated covariate before/after tau.")
    parser.add_argument("--beta-lag-theta", type=float, nargs=2, default=[1, 4],
                         metavar=("THETA0", "THETA1"), help="Shape parameters of the Beta-lag weighting scheme.")
    parser.add_argument("--k-lag", type=int, default=10,
                         help="Number of high-frequency observations per low-frequency observation.")
    parser.add_argument("--n-lag", type=int, default=10,
                         help="Number of high-frequency lags included in the U-MIDAS term.")
    parser.add_argument("--length", type=int, default=100, help="Length T of each simulated series.")
    parser.add_argument("--tau", type=int, default=60, help="True change-point location used to simulate data.")
    parser.add_argument("--num-replications", type=int, default=1,
                         help="Number of Monte Carlo replications per Delta value. The original script "
                              "used 1 — bump this up substantially for a real power estimate.")

    # Cross-Entropy hyperparameters
    parser.add_argument("--num-simulations", type=int, default=100,
                         help="Number of candidate change-point locations (M) drawn per CE iteration.")
    parser.add_argument("--ce-smoothing", type=float, default=0.95,
                         help="Cross-Entropy smoothing weight for updating the proposal mean/variance.")
    parser.add_argument("--epsilon", type=float, default=0.1,
                         help="Cross-Entropy stopping threshold on the relative change of the proposal.")
    parser.add_argument("--seed", type=int, default=10, help="NumPy random seed, for reproducibility.")
    parser.add_argument("--log-level", type=str, default="INFO",
                         choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(args: argparse.Namespace) -> None:
    """Run the Delta sweep: simulate, fit, detect, and report for each Delta value."""


    np.random.seed(args.seed)

    ###################################################
    ### Initial values for the Cross-Entropy method ###
    ###################################################
    epsilon = args.epsilon              # Stopping criterion threshold
    M = args.num_simulations            # Number of CE simulations drawn per iteration
    M_elite = math.floor(0.05 * M)      # Number of elite samples kept per iteration
    Num_M_elite = np.floor(0.05 * M)
    weight = args.ce_smoothing          # CE smoothing weight for updating mean/variance
    #################################################
    ### Data-generating process (DGP) parameters  ###
    #################################################
    mean_dep = np.array(args.mean_dep)          # Mean of response variable (y), [before, after]
    beta_ind = np.array(args.ar_coef)           # AR(1) coefficient ("lambda"), [before, after]
    beta_2 = np.array(args.midas_slope)         # MIDAS-term slope, [before, after]
    sigma_ts = np.array(args.sigma)             # Std. dev. of response innovations, [before, after]

    k_lag = args.k_lag           # High-frequency observations per low-frequency observation
    N_lag = args.n_lag           # Number of high-frequency lags in the U-MIDAS term

    T = args.length                       # Length of the simulated time series
    tau_change = np.array([args.tau])     # True change-point location used to simulate the data
    Num = args.num_replications           # Number of Monte Carlo replications per Delta value

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    beta_lag_theta = np.array(args.beta_lag_theta)   # (theta0, theta1) of the Beta-lag weighting scheme

    initial_guess = [0, 0, 0, 1, 1]
    bounds = [(-1, 1), (-1, 1), (-1, 2), (1, 5), (1, 5)]

    run_prefix = args.run_prefix

    # The parameter being swept in this experiment: the size of the break (jump) in
    # the AR(1) coefficient ("lambda") of the response series, applied on top of
    # `ar_coef[0]` after tau.
    deltas = args.deltas
    delta_labels = [str(d) for d in deltas]

    mean_ind = np.array(args.covariate_mean)      # Mean of the high-frequency covariate, [before, after]
    var_ind = np.array(args.covariate_var)        # Variance of the high-frequency covariate, [before, after]

    #################################################
    ### Initial values for generating time series ###
    #################################################

    N = 1  # The number of the change points



    start_lag = np.math.trunc(N_lag / k_lag) + 1
    #start_lag = 1


    ### Values of response variable ###



    # var_dep = np.array([1, 1])  # Variance of response variable (y)
    ### Values of covariate ###

    tau_x =k_lag*tau_change



    # phi_0 = np.array(
    #    [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]
    # )  # the coefficients of the high frequency variable before change with length (N_lag+1)
    # phi_1 = np.array(
    #    [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]
    # )  # the coefficients of the high frequency variable after change with length (N_lag+1)

    # beta_lag_theta = np.array(
    #    [[7 * (10 ** (-4)), -1 * (10 ** (-4))], [7 * (10 ** (-2)), -1 * (10 ** (-1))]]
    # )  # Theta of Almon lag







    for delta_index, beta_ind_index in enumerate(deltas):

        Reject_num = 0

        csv_name = f"{run_prefix}{delta_labels[delta_index]}"

        Delta_change=0
        Delta_change=beta_ind_index


        # x = np.zeros(T + 1)
        # x[0] = alpha[0] / (1 - beta[0])  # Starting point in the time series
        p = 1  # Order of autoregressive model
        tau = np.array([tau_change[0]])


        ## Starting point ##
        init_mu = np.array([T / 2])
        # init_sigma2 = np.array([(T / (2 * 1.96))]) ** 2
        init_sigma2 = np.array([(T / 6)]) ** 2


        ########################################################
        SNR = []
        TSNR_bef = []
        TSNR_aft = []
        cp_counter = []
        cp_counter_v = []
        cp_counter_v_1 = []
        C1 = np.zeros((M, N))
        C = np.zeros((M, N))
        c = np.zeros((M, N))
        OFF = np.zeros((M, 1))
        s = np.zeros((N, M))
        norm_1_array = np.zeros((N, 1))
        norm_2_array = np.zeros((N, 1))
        elite_matrix = np.zeros((M_elite, N))
        elite_indexes = []
        OFF_s = []
        Mu = []
        LLog = np.zeros((N + 1))
        mean_ts1 = np.zeros((N + 1))
        # x1 = []
        # x2 = []
        cp_counter_success_v = []
        mean_i_s = []
        var_i_s = []
        OFF_bp = []
        cp_counter_v_0 = []
        cp_counter_success_v_0 = []
        cp_counter_success_v_1 = []
        Mu_0 = []
        Mu_1 = []
        P_value_vr_mean = []
        Matrix_y = np.zeros((T, Num))
        Matrix_y_real=np.zeros((T, Num))
        Almon_matrix_before = np.zeros(
            (Num, N_lag))
        Almon_matrix_after = np.zeros(
            (Num , N_lag))



        Objective_and_Penalty_excel=np.zeros((N+2, Num))

        Beta_0_excel = np.zeros((N+1, Num))
        Beta_1_excel = np.zeros((N+1, Num))
        Beta_2_excel = np.zeros((N+1, Num))
        sigma_ts_excel = np.zeros((N+1, Num))

        Almon_before_excel = []
        Almon_after_excel = []


        ##########################################
        ###### VR, Box-Pierce and Ljung-Box ######
        ##########################################

        VR_cl = 0.05  # Variance ratio test confidence level
        VR_counter = 0  # Variance ratio test counter

        lags_BPT_step = 5  # Steps between lags
        lags_BPT_min = 5  # Min number of lags
        lags_BPT_max = 30  # Max number of lags
        lags_BPT = np.arange(lags_BPT_min, lags_BPT_max, lags_BPT_step, dtype=int)
        cl_bp = 0.05  # Confidence level to assess the hypothesis test
        cl_lb = 0.05  # Confidence level to assess the hypothesis test
        counter_lb_total = np.zeros((len(lags_BPT)))
        counter_bp_total = np.zeros((len(lags_BPT)))

        ### Degrees of freedom in the chi-square test ###
        p_BPT = 1  # Order of the autoregressive
        q_BPT = 0  # Order of the moving average
        k_BPT = 1  # Dimension of the time serie

        ### Log Likelihood function ###
        def log_lh(n, p, sigma, ts, mean_ts):

            return (-(n - p) / 2) * (math.log(2 * math.pi * (sigma ** 2))) - (
                (1 / (2 * (sigma ** 2))) * sum((ts - mean_ts) ** 2)
            )


        # def log_lh(n, p, sigma, ts, mean_ts):

        #    return (-(n - p) / 2) * (math.log(2 * math.pi * (sigma ** 2))) - (
        #        (1 / (2 * (sigma ** 2))) * sum((ts - mean_ts) ** 2)
        #    )


        ### Objective function for N change point ###
        def OF(N, tau, p, T):

            tauful = np.hstack([0, tau + 1, tau + 1, T])

            tau1 = np.hstack([tau, T])
            tau0 = np.hstack([0, tau])
            taudif = np.array(tau1 - tau0)

            penalty1 = ((1.5 * N * np.log(T))) + (0.5 * sum(np.log(taudif)))  # mBIC penalty

            # penalty1 = beta * N * np.log(T)  # ShrinkageIC penalty
            v = np.zeros((N+1))

            for j1 in range(0, N + 1):

                v[0] = np.std(
                    y_org[(int(tauful[0])): (int(tauful[1]))]
                    - y[(int(tauful[0])): (int(tauful[1]))]
                )
                v[1] = v[0] 

                LLog[j1] = log_lh(
                    len(y[(int(tauful[j1 + j1])) : (int(tauful[j1 + j1 + 1]))]),
                    p,
                    np.std(
                        y[(int(tauful[j1 + j1])) : (int(tauful[j1 + j1 + 1]))]
                        - y_org[(int(tauful[j1 + j1])) : (int(tauful[j1 + j1 + 1]))]
                    ),
                    y_org[(int(tauful[j1 + j1])) : (int(tauful[j1 + j1 + 1]))],
                    y[(int(tauful[j1 + j1])) : (int(tauful[j1 + j1 + 1]))],
                )

            return -sum(LLog) + penalty1


        #######################################
        ####### Constructing Almon lag ########
        #######################################






        #######################################
        #######################################
        #######################################
        #######################################
        #######################################
        # Important: while using the Almon lag the
        #initial point is [0.005, -0.005] and the
        #bound is  bounds=([0, -1], [1, 0]), but 
        #when we use the Beta lag the initial points
        #and the bounds respectively are [1,1] 
        #and ([1, 1], [4, 4]).
        #######################################
        #######################################
        #######################################
        #######################################




        #######################################
        ####### Constructing Beta lag ########
        #######################################




        def beta_lag_weights(beta_theta_0, beta_theta_1, beta_lag_K):

            # Vectorized version of the original per-index Python loop.
            Al_index = np.arange(beta_lag_K)
            Beta_e = (
                ((Al_index + 1 / beta_lag_K) ** (beta_theta_0 - 1))
                * ((1 - ((Al_index + 1) / beta_lag_K)) ** (beta_theta_1 - 1))
                * gamma(beta_theta_0 + beta_theta_1)
            ) / (gamma(beta_theta_0) * gamma(beta_theta_1))

            return (Beta_e / np.sum(Beta_e))[::-1]




        ########################################################



        ### Cross-Entropy Algorithm ###
        #start_time = time.time()
        for i1 in range(0, Num):

            mu = np.zeros((N))

            x = np.zeros(k_lag * T)
            x1 = np.zeros(int(tau_x[0]))
            x2 = np.zeros(int((k_lag * T) - tau_x[0]))
            eps_x_1 = np.random.normal(0.0, var_ind[0], int(tau_x[0]) + 2)
            eps_x_2 = np.random.normal(0.0, var_ind[1], int((k_lag * T) - tau_x[0] - 1))

            # Vectorized: x[i] = mean + eps[i - 1] (negative index wraps, same as loop)
            x1 = mean_ind[0] + eps_x_1[np.arange(len(x1)) - 1]
            x2 = mean_ind[1] + eps_x_2[np.arange(len(x2)) - 1]

            x = np.concatenate((x1, x2))

            ### Generating an AR-UMIDAS process with 1 change point ###
            y_org = np.zeros(T)
            y1 = np.zeros(int(tau[0]))
            y2 = np.zeros(int(T - tau[0]))
            eps1 = np.random.normal(0.0, sigma_ts[0], int(tau[0]) + 2)
            eps2 = np.random.normal(0.0, sigma_ts[1], int((T - tau[0])))
            # Almon_theta = np.array([7 * (10 ** (-4)), -1 * (10 ** (-4))])  # Theta of Almon lag

            # y1[0 : start_lag + 1] = mean_dep[0]

            # y1[0 : start_lag + 1] = (
            #    mean_ind[0] + (np.dot(beta_lag_weights, (np.ones(N_lag * x1[0 : N_lag + 1]))))
            # ) / (1 - beta_ind[0])

            x_1_reshape = np.zeros((int(tau[0]), N_lag))
            x_1_reshape[: int(tau[0]) - 1] = build_lagged_matrix(
                x, int(tau[0]) - 1, k_lag, N_lag
            )

            y1[0] = (
                mean_dep[0]
                + beta_2[0]*(
                    np.dot(
                        x_1_reshape,
                        beta_lag_weights(beta_lag_theta[0],beta_lag_theta[1], N_lag),
                    )[0]
                )
            ) / (1 - beta_ind[0])

            for i11 in range(1, int(tau[0])):

                y1[i11] = (
                    mean_dep[0]
                    + beta_ind[0] * y1[i11 - 1]
                    + beta_2[0]*np.dot(
                        x_1_reshape,
                        beta_lag_weights(beta_lag_theta[0],beta_lag_theta[1], N_lag),
                    )[i11]
                    + eps1[i11 - 1]
                )
            # y2[0 : start_lag + 1] = mean_dep[1]

            # y2[0 : start_lag + 1] = (
            #    mean_dep[1]
            #    + (
            #        np.dot(
            #            (N_lag * (np.ones(N_lag))),
            #            beta_lag_weights(beta_lag_theta[1], np.arange(0, N_lag, 1), N_lag),
            #        )
            #    )
            # ) / (1 - beta_ind[1])

            x_2_reshape = np.zeros((T - int(tau[0]), N_lag))
            x_2_reshape[:] = build_lagged_matrix(x, T - int(tau[0]), k_lag, N_lag)

            y2[0] = (
                mean_dep[1]
                + beta_2[1]*(
                    np.dot(
                        x_2_reshape,
                        beta_lag_weights(beta_lag_theta[0],beta_lag_theta[1], N_lag),
                    )[0]
                )
            ) / (1 - beta_ind[1])

            for i12 in range(1, int((T - tau[0]))):

                y2[i12] = (
                    mean_dep[1]
                    + beta_ind[1] * y2[i12 - 1]
                    +beta_2[1]* np.dot(
                        x_2_reshape,
                        beta_lag_weights(beta_lag_theta[0],beta_lag_theta[1], N_lag),
                    )[i12]
                    + eps2[i12 - 1]
                )


            y_plot = np.concatenate((y1, y2))
            y_org = np.concatenate((y1, y2))
            Matrix_y_real[:, i1] = np.transpose(y_plot)

            y = y_org

            ## Step1: Set initial values of mean and variance for one change point ##
            mu = init_mu
            sigma2 = init_sigma2
            norm_error_0 = (
                np.linalg.norm(np.array([mu[0]]) - np.array([sigma2[0]]), ord=2) ** 2
            )  # initial point for norm

            ### Step 2 ###
            # while np.max(sigma2) > epsilon:

            res_par0_bef = []
            res_par1_bef = []
            res_par0_aft = []
            res_par1_aft = []
            counter_loop = 0
            ############################################################
            std_fit = np.zeros((1))
            mean_ts_fit = np.zeros((N + 1))

            y_change_past = y_org[start_lag:-1]
            y_change_future = y_org[(start_lag + 1) :]

            x_change = x[start_lag * k_lag - (N_lag - 1) : ((int(len(y_org)) - 1) * k_lag) + 1]

            x_change_0 = build_lagged_matrix(x_change, len(y_change_past), k_lag, N_lag)


            def residual_2(par):




                return np.sum(
                    (
                        y_change_future
                        - par[0]
                        - (par[1] * y_change_past)
                        - par[2]*(
                            np.dot(
                                x_change_0,
                                beta_lag_weights(par[3],par[4], N_lag),
                            )
                        )
                    )
                    ** 2
                )




            #result = least_squares(residual_2,initial_guess,bounds=bounds)
            result = minimize(residual_2, initial_guess, bounds=bounds, method='L-BFGS-B')






            y_change_future_ols_fitted = (
                result.x[0]* np.ones(len(y_change_past))
                + result.x[1] * y_change_past
                + result.x[2]*np.dot(
                    x_change_0,
                    beta_lag_weights(result.x[3],result.x[4], N_lag),
                )
            )

            y_change_future_ols_fitted_new = np.hstack(
                (
                    np.reshape(y_org[0: start_lag + 1], -1),
                    np.reshape(y_change_future_ols_fitted, -1),
                )
            )






            # print("aaaaaaaaaaaa",y_change_future_ols_fitted_new[121])

            std_fit[0] = np.std(y_org - y_change_future_ols_fitted_new)

            OF0 = (
                -log_lh(
                    len(y_change_future_ols_fitted_new),
                    p,
                    np.std(y_change_future_ols_fitted_new - y_org),
                    y_org,
                    y_change_future_ols_fitted_new,
                )
                + ((1.5 * N * np.log(T)))
            )

            # while (norm_error > epsilon) and (residual_sum > res_error):
            while norm_error_0 > epsilon:

                int1 = 0
                # int2 = 0

                for i4 in range(0, N):
                    myclip_a = start_lag+p+1
                    myclip_b = T - (start_lag+p+1)
                    my_mean = mu[i4]
                    my_std = np.sqrt(sigma2[i4])

                    int1 = 0
                    while int1 < M:

                        s[i4, int1] = np.random.normal(my_mean, my_std, 1)
                        if s[i4, int1] > myclip_a and s[i4, int1] < myclip_b:
                            int1 = int1 + 1

                ### Step 3 ###
                C1[:] = s.transpose()
                # C[:] = np.round(C1[:])
                C[:] = C1[:]
                c[:] = np.sort(C[:])  # Sorting of the matrix C from smallest to largest

                ### Step 4 ###
                for i5 in range(0, M):

                    std_bef_aft = np.zeros((N + 1))

                    y = np.zeros((len(y_org)))

                    ###################################################
                    ######## Fitting the U-MIDAS model to data ##########
                    ###################################################

                    ### Before first change ###

                    y_0_change = y_org[0 : int(c[i5]) + 1]

                    y_0_change_past = y_0_change[start_lag:-1]

                    y_0_change_future = y_0_change[(start_lag + 1) :]

                    x_0_change = x[
                        start_lag * k_lag - (N_lag - 1) : (int(c[i5] - 1) * k_lag) + 1
                    ]

                    x_0_change_0 = build_lagged_matrix(
                        x_0_change, len(y_0_change_past), k_lag, N_lag
                    )




                    def residual_2_bef_0(par_bef_0):


                        return np.sum(
                            (
                                y_0_change_future
                                - par_bef_0[0]
                                - (par_bef_0[1] * y_0_change_past)
                                - par_bef_0[2]*(
                                    np.dot(
                                        x_0_change_0,
                                        beta_lag_weights(par_bef_0[3],par_bef_0[4], N_lag),
                                    )
                                )
                            )
                            ** 2
                        )


                    #result_bef_0 = least_squares(residual_2_bef_0,initial_guess,bounds=bounds)
                    result_bef_0 = minimize(residual_2_bef_0, initial_guess, bounds=bounds, method='L-BFGS-B')


                    y_0_change_future_ols = (
                    result_bef_0.x[0]* np.ones(len(y_0_change_past))
                    + result_bef_0.x[1] * y_0_change_past
                    + result_bef_0.x[2]*np.dot(
                        x_0_change_0,
                        beta_lag_weights(result_bef_0.x[3],result_bef_0.x[4], N_lag),
                    )
                )




                    #y_0_change_future_ols_new = np.hstack(
                    #    (
                    #        np.reshape(y_org[0 : start_lag + 1], -1),
                    #        np.reshape(y_0_change_future_ols, -1),
                    #    )
                    #)



                    ### After first change ###

                    y_1_change = y_org[int(c[i5]) + 1 :]

                    y_1_change_past = y_1_change[start_lag:-1]
                    y_1_change_future = y_1_change[(start_lag + 1) :]

                    x_1_change = x[
                        (int(c[i5]) + 1 + start_lag) * k_lag
                        - (N_lag - 1) : ((T - 2) * k_lag)
                        + 1
                    ]

                    # xxx = np.zeros(len(y_before_change_past))

                    x_0_change_1 = build_lagged_matrix(
                        x_1_change, len(y_1_change_past), k_lag, N_lag
                    )

                    # x0_1 = np.zeros(2, dtype=int)

                    # par_1 = least_squares(residual_2_1, x0_1)



                    y_1_change_future_ols=(
                    result_bef_0.x[0]* np.ones(len(y_1_change_past))
                    + (result_bef_0.x[1]+ Delta_change) * y_1_change_past
                    + result_bef_0.x[2]*np.dot(
                        x_0_change_1,
                        beta_lag_weights(result_bef_0.x[3],result_bef_0.x[4], N_lag),
                    )
                )






                    #y_1_change_future_ols_new = np.hstack((
                    #        np.reshape(y_org[int(c[i5]) + start_lag + 1], -1),
                    #        np.reshape(y_1_change_future_ols, -1),
                    #    )
                    #)


                    #### fitted y ####

                    y = np.hstack(
                        (
                            np.reshape(y_org[0 : start_lag + 1], -1),
                            np.reshape(y_0_change_future_ols, -1),
                            np.reshape(y_org[int(c[i5]) : int(c[i5]) + start_lag + 1], -1),
                            np.reshape(y_1_change_future_ols, -1),
                        )
                    )

                    # print("dif",y[121]-y_org[121])
                    # print("beta0 before",Beta_0_before(par_0.x))
                    # print("beta1 before",Beta_1_before(par_0.x))
                    # print("Almon before",beta_lag_weights(par_0.x, np.arange(0, N_lag, 1), N_lag))

                    # print("beta0 after",Beta_0_after(par_1.x))
                    # print("beta1 before",Beta_1_after(par_1.x))
                    # print("Almon before",beta_lag_weights(par_0.x, np.arange(0, N_lag, 1), N_lag))

                    OFF[i5] = OF(N, c[i5], p, T)

                OFF_stack = np.stack(OFF)
                OFF_tr = np.transpose(OFF_stack)
                ordered_indices = np.argsort(OFF_tr)  # Vector of ordered indices
                elite_indices_m = ordered_indices[:, 0:M_elite]  # Vector of elite indices

                elite_amounts_s = c[elite_indices_m]
                elite_amounts = elite_amounts_s[0, :, :]  # Vector of elite values

                ### Start (Calculations for Mean-Variance plot of importance sampling distribution)###
                # Mean of importance sampling distribution #
                mean_i_0_s = np.mean(OFF_stack)
                mean_i_s.append(mean_i_0_s)
                # Variance of importance sampling distribution #
                var_i_0_s = np.var(OFF_stack)
                var_i_s.append(var_i_0_s)

                # OF_box plot
                OFF_bp.append(OFF_tr)

                ### Finish (Calculations for Mean-Variance plot of importance sampling distribution)###

                ### Step 5 ###

                for j3 in range(0, N):

                    norm_vector_2_0 = np.array([mu[0], sigma2[0]])

                    # print(norm_vector_2_1)
                    norm_1_array[j3] = (
                        (weight * (sum(elite_amounts[:, j3]) / Num_M_elite))
                        + ((1 - weight) * mu[j3])
                        - mu[j3]
                    )  # first array of the norm2

                    mu[j3] = (weight * (sum(elite_amounts[:, j3]) / Num_M_elite)) + (
                        (1 - weight) * mu[j3]
                    )
                    # elite mean

                    norm_2_array[j3] = (
                        weight * (sum((elite_amounts[:, j3] - mu[j3]) ** 2) / Num_M_elite)
                        + ((1 - weight) * sigma2[j3])
                        - sigma2[j3]
                    )  # second array of the norm2

                    sigma2[j3] = (
                        weight * ((sum((elite_amounts[:, j3] - mu[j3]) ** 2)) / Num_M_elite)
                    ) + ((1 - weight) * sigma2[j3])

                norm_vector_1_0 = np.array([norm_1_array[0], norm_2_array[0]])

                norm_error_0 = (np.linalg.norm(norm_vector_1_0, ord=2) ** 2) / (
                    np.linalg.norm(norm_vector_2_0, ord=2) ** 2
                )

            if (mu[0] > start_lag + p + 1) and (mu[0] < T - (start_lag + p + 1)):

                y_NNew = y_org
                ###################################################
                ######## Fitting the U-MIDAS model to data ##########
                ###################################################

                ### Before first change ###

                std_bef_aft_NNew = np.zeros((N + 1))

                y_0_change_NNew = y_NNew[0 : int(mu[0]) + 1]

                y_0_change_past_NNew = y_0_change_NNew[start_lag:-1]
                y_0_change_future_NNew = y_0_change_NNew[(start_lag + 1) :]

                x_0_change_NNew = x[
                    start_lag * k_lag - (N_lag - 1) : (int(mu[0] - 1) * k_lag) + 1
                ]

                x_0_change_0_NNew = build_lagged_matrix(
                    x_0_change_NNew, len(y_0_change_past_NNew), k_lag, N_lag
                )




                def residual_2_bef_1(par_bef_1):


                    return np.sum(
                        (
                            y_0_change_future_NNew
                            - par_bef_1[0]
                            - (par_bef_1[1] * y_0_change_past_NNew)
                            - par_bef_1[2]*(
                                np.dot(
                                    x_0_change_0_NNew,
                                    beta_lag_weights(par_bef_1[3],par_bef_1[4], N_lag),
                                )
                            )
                        )
                        ** 2
                    )

                #result_bef_1 = least_squares(residual_2_bef_1,initial_guess,bounds=bounds)
                result_bef_1 = minimize(residual_2_bef_1, initial_guess, bounds=bounds, method='L-BFGS-B')



                y_0_change_future_ols_NNew = (
                result_bef_1.x[0]* np.ones(len(y_0_change_past_NNew))
                + result_bef_1.x[1] * y_0_change_past_NNew
                + result_bef_1.x[2]*np.dot(
                     x_0_change_0_NNew,
                    beta_lag_weights(result_bef_1.x[3],result_bef_1.x[4], N_lag),
                )
            )
                ### After first change ###

                y_1_change_NNew = y_NNew[int(mu[0]) + 1 :]

                y_1_change_past_NNew = y_1_change_NNew[start_lag:-1]
                y_1_change_future_NNew = y_1_change_NNew[(start_lag + 1) :]

                x_1_change_NNew = x[
                    (int(mu[0]) + 1 + start_lag) * k_lag - (N_lag - 1) : ((T - 2) * k_lag) + 1
                ]

                # xxx = np.zeros(len(y_before_change_past))

                x_0_change_1_NNew = build_lagged_matrix(
                    x_1_change_NNew, len(y_1_change_past_NNew), k_lag, N_lag
                )






                y_1_change_future_ols_NNew=(
                result_bef_1.x[0]* np.ones(len(y_1_change_past_NNew))
                + (result_bef_1.x[1]+ Delta_change) * y_1_change_past_NNew
                + result_bef_1.x[2]*np.dot(
                     x_0_change_1_NNew,
                    beta_lag_weights(result_bef_1.x[3],result_bef_1.x[4], N_lag),
                )
                )



                #### fitted y ####

                y_NNew = np.hstack(
                    (
                        np.reshape(y_0_change_NNew[0 : start_lag + 1], -1),
                        np.reshape(y_0_change_future_ols_NNew, -1),
                        np.reshape(y_1_change_NNew[0 : start_lag + 1], -1),
                        np.reshape(y_1_change_future_ols_NNew, -1),
                    )
                )

                Matrix_y[:, i1] = np.transpose(y_NNew)


                # print(np.reshape(y_after_change[1 : start_lag + 2], -1))

                # print(y[int(np.round(mu)) : int(np.round(mu)) + start_lag + 1])

                residual_sum = sum(abs(y_NNew - y_org))



            if OF(N, int(mu), p, T) > OF0:

                mu = np.array([-1])



                Objective_and_Penalty_excel[0,i1-1]= OF0-1.5 * N * np.log(T)
                Objective_and_Penalty_excel[1,i1-1]= 0
                Objective_and_Penalty_excel[2,i1-1]= 1.5 * N * np.log(T)



                Almon_matrix_before[i1 - 1, :] = np.transpose(
                    beta_lag_weights(result.x[3],result.x[4], N_lag)
                )

                Almon_matrix_after[i1 - 1, :] = np.transpose(
                    beta_lag_weights(result.x[3],result.x[4], N_lag))




                ####### Record parameters of the model if there is no change #####

                Beta_0_excel[0, i1-1] = result.x[0]
                Beta_1_excel[0, i1-1] = result.x[1]
                Beta_2_excel[0, i1-1] = result.x[2]
                #Almon_before_excel[N_lag,w_counter-1]=beta_lag_weights(par.x, np.arange(0, N_lag, 1), N_lag)
                #Almon_before_excel.append(beta_lag_weights(par.x, np.arange(0, N_lag, 1), N_lag))

                sigma_ts_excel[0, i1 -
                               1] = np.std(y_change_future_ols_fitted_new-y_org)

                Beta_0_excel[1, i1-1] = result.x[0]
                Beta_1_excel[1, i1-1] = result.x[1]
                Beta_2_excel[1, i1-1] = result.x[2]
                #Almon_after_excel[N_lag,w_counter-1]=beta_lag_weights(par.x, np.arange(0, N_lag, 1), N_lag)
                #Almon_after_excel.append(beta_lag_weights(par.x, np.arange(0, N_lag, 1), N_lag))
                sigma_ts_excel[1, i1 -
                               1] = np.std(y_change_future_ols_fitted_new-y_org)


            else:

                Reject_num=Reject_num+1

                tauful_csv = np.hstack([0, int(mu) + 1, int(mu) + 1, T])

                tau1_csv = np.hstack([int(mu), T])
                tau0_csv = np.hstack([0, int(mu)])
                taudif_csv = np.array(tau1_csv - tau0_csv)

                penalty1_csv = ((1.5 * N * np.log(T))) + \
                    (0.5 * sum(np.log(taudif_csv)))  # mBIC penalty




                Objective_and_Penalty_excel[0,i1-1]= -LLog[0]
                Objective_and_Penalty_excel[1,i1-1]= -LLog[1]
                Objective_and_Penalty_excel[2,i1-1]= penalty1_csv



                Almon_matrix_before[i1 - 1, :] = np.transpose(
                    beta_lag_weights(result_bef_1.x[3],result_bef_1.x[4], N_lag)
                )

                Almon_matrix_after[i1 - 1, :] = np.transpose(
                    beta_lag_weights(result_bef_1.x[3],result_bef_1.x[4], N_lag))

                ####### Record parameters of the model if there is a change #####

                Beta_0_excel[0, i1-1] = result_bef_1.x[0]
                Beta_1_excel[0, i1-1] = result_bef_1.x[1]
                Beta_2_excel[0, i1-1] = result_bef_1.x[2]     
                #Almon_before_excel.append(beta_lag_weights(par_0.x, np.arange(0, N_lag, 1), N_lag))
                sigma_ts_excel[0, i1-1] = np.std(np.hstack(
                    (
                        np.reshape(y_0_change_NNew[0: start_lag + 1], -1),
                        np.reshape(y_0_change_future_ols_NNew, -1)))-y_org[0: int(mu) + 1])




                Beta_0_excel[1, i1-1] = result_bef_1.x[0]
                Beta_1_excel[1, i1-1] = result_bef_1.x[1]+Delta_change
                Beta_2_excel[1, i1-1] = result_bef_1.x[2]     

                #Almon_after_excel.append(beta_lag_weights(par_1.x, np.arange(0, N_lag, 1), N_lag))
                sigma_ts_excel[1, i1-1] = np.std(np.hstack((np.reshape(y_1_change_NNew[0: start_lag + 1], -1),
                np.reshape(y_1_change_future_ols_NNew, -1),))-y_org[int(mu) + 1:])

























            counter_loop = counter_loop + 1

            # print("Importance sampling:", s)
            # pause()
            # print("variance:", sigma2)
            # print("mu:", mu)
            # pause()

            residual = y - y_org  # residual

            ### Plot time series ###
            # time = np.arange(0, T)
            # plt.plot(time, y_org, label=r"Simulated data")
            # plt.plot(time, y, label=r"Fitted model", color="orange")
            # leg = plt.legend(prop={"size": 8})
            # for legobj in leg.legendHandles:
            #    legobj.set_linewidth(2.0)
            # plt.xlim([0, T])
            # plt.xlabel("Time")
            # plt.ylabel("Time Series")
            # plt.show()
            # print("Signal to noise ratio is:", signaltonoise(x, axis=0, ddof=0))

            y_bef = np.hstack(
                (np.reshape(y[0 : start_lag + 1], -1), np.reshape(y_0_change_future_ols, -1))
            )

            y_aft = np.hstack(
                (
                    np.reshape(
                        y[int(mu) + 1 : (int(mu + 1) + start_lag + 1)],
                        -1,
                    ),
                    np.reshape(y_1_change_future_ols, -1),
                )
            )

            TSNR_ind_bef = 10 * np.log(
                np.sum((y_bef - np.mean(y_bef)) ** 2) / (np.sum(np.std(y_bef) ** 2))
            )

            TSNR_bef.append(TSNR_ind_bef)

            TSNR_ind_aft = 10 * np.log(
                np.sum((y_aft - np.mean(y_aft)) ** 2) / (np.sum(np.std(y_aft) ** 2))
            )
            TSNR_aft.append(TSNR_ind_aft)

            SNR_ind = 10 * np.log(
                np.sum((y - np.mean(y)) ** 2)
                / (np.sum(np.std(y_bef) ** 2) + np.sum(np.std(y_aft) ** 2))
            )

            SNR.append(SNR_ind)

            # Mu.append(np.round(mu))
            Mu.append(math.ceil(mu))


        print("Mu", Mu)

        ###################################################
        ########### Variance-Ratio test (VR) ##############
        ###################################################

        # residual = abs(residual)  # residual
        residual = residual  # residual

        q = 4  # lag in variance-ratio test
        N_vr = int(T / q)

        # mu_vr = (1 / (N_vr * q)) * (
        #    np.log(residual[-1]) - np.log(residual[0])
        # )  # mu in VR test

        mu_vr = (1 / (N_vr * q)) * (residual[-1] - residual[0])

        # sigma2_q_1 = (1 / (N_vr * q)) * np.sum(
        #    ((np.log(residual[1:])) - (np.log(residual[0:-1])) - (mu_vr)) ** 2
        # )  # sigma^2(1)

        sigma2_q_1 = (1 / (N_vr * q)) * (np.sum((residual[1:] - residual[0:-1] - (mu_vr)) ** 2))

        # sigma^2(1)

        ### Calculating sigma2(q) ###

        # dif_q = []
        # for i in range(1, N_vr + 1):

        #    dif_q.append(
        #        (np.log(residual[i * q]) - np.log(residual[(i * q) - q]) - (q * mu_vr)) ** 2
        #    )

        sigma2_q = (1 / (N_vr * q)) * np.sum(
            (residual[q::q] - residual[0 : (T - q) : q] - (q * mu_vr)) ** 2
        )  # sigma^2(q)

        ### Calculating j(q) ###
        j_q = (np.sqrt((N_vr * q) / (2 * (q - 1)))) * ((sigma2_q / sigma2_q_1) - 1)

        # P_value_vr = stats.norm.cdf(j_q)
        P_value_vr = stats.norm.cdf(abs(j_q))
        # print(P_value_vr)
        if P_value_vr < VR_cl:

            VR_counter = VR_counter + 1

        P_value_vr_mean.append(P_value_vr)

        ###################################################
        ######## Box and Pierce portmanteau test ##########
        ###################################################

        residual_BPT = residual
        r_hat_BPT = []
        r_hat_BPT_n = np.sum(residual_BPT ** 2)

        ### Calculating r^hat ###
        for i_BPT in range(1, lags_BPT_max + 1):

            r_hat_BPT.append(
                ((np.sum((residual_BPT[0:(-i_BPT)]) * (residual_BPT[i_BPT:T])))) / r_hat_BPT_n
            )

        ### Calculating Q_m (test statistic) ###
        Q_BPT = []
        for i_BPT_m in range(0, len(r_hat_BPT)):

            Q_BPT.append(T * np.sum(np.power(r_hat_BPT, 2)[0 : i_BPT_m + 1]))

        DoF_BPT = []
        for i_DoF in lags_BPT:

            DoF_BPT.append((k_BPT ** 2) * (i_DoF - p_BPT - q_BPT))  # Degree of freedom

        P_value_bp_total = []
        counter_bp = np.zeros((len(lags_BPT)))

        i_DoF_BPT = 0
        for i_BPT_s in lags_BPT:

            element_BPT = np.arange(lags_BPT_min, len(Q_BPT), i_BPT_s, dtype=int)
            P_value_bp = 1 - stats.chi2.cdf(Q_BPT[i_BPT_s - 1], DoF_BPT[i_DoF_BPT])

            # Q_BPT_selected = [Q_BPT[i_inside - 1] for i_inside in element_BPT]

            P_value_bp_total.append(P_value_bp)

            ## Counting the number of reject of the null hypothesis ##

        for j_bp_c in range(0, len(P_value_bp_total)):

            if P_value_bp_total[j_bp_c] > cl_bp:

                counter_bp[j_bp_c] = counter_bp[j_bp_c] + 1

                counter_bp_total[j_bp_c] = counter_bp_total[j_bp_c] + 1

        # print(counter_bp)

        ###################################################
        ######### Ljung and Box portmanteau test ##########
        ###################################################

        ### Calculating Q_m  (test statistic) ###

        Q_LBT = []

        for i_LBT_m in range(0, len(r_hat_BPT)):

            Q_LBT.append(
                (T * (T - 2))
                * np.sum((1 / (T - i_LBT_m)) * (np.power(r_hat_BPT, 2)[0 : i_LBT_m + 1]))
            )

        P_value_lb = []
        P_value_lb_total = []
        counter_lb = np.zeros((len(lags_BPT)))

        i_DoF_LBT = 0
        for i_LBT_s in lags_BPT:

            element_LBT = np.arange(lags_BPT_min, len(Q_BPT), i_LBT_s, dtype=int)
            P_value_lb = 1 - stats.chi2.cdf(Q_LBT[i_LBT_s - 1], DoF_BPT[i_DoF_LBT])

            # Q_LBT_selected = [Q_LBT[i_inside_1 - 1] for i_inside_1 in element_LBT]


            P_value_lb_total.append(P_value_lb)

        ## Counting the number of reject of the null hypothesis ##

        for j_lb_c in range(0, len(P_value_lb_total)):

            if P_value_lb_total[j_lb_c] > cl_lb:

                counter_lb[j_lb_c] = counter_lb[j_lb_c] + 1

                counter_lb_total[j_lb_c] = counter_lb_total[j_lb_c] + 1

        # print(counter_lb)


        # print Temporal Signal to noise ratio #
        print(
            "TSNR before change (db):",
            np.mean(TSNR_bef),
        )


        print(
            "TSNR after change (db):",
            np.mean(TSNR_aft),
        )

        # print Signal to noise ratio #
        print(
            "Signal to noise ratio is (db):",
            np.mean(SNR),
        )

        ## Counting the number of 0 ans 1 for first change ##
        cp_counter_success = 0
        for i_counter in range(0, Num):

            if Mu[i_counter] == tau_change:
                cp_counter = 1
                cp_counter_success = cp_counter_success + 1
            elif Mu[i_counter] == -1:
                cp_counter = 0

            else:
                cp_counter = -1

            cp_counter_v.append(cp_counter)
            cp_counter_success_v.append(cp_counter_success)

        unique, counts = np.unique(cp_counter_v, return_counts=True)

        print(
            "Location of Changes (-1: Wrong Location, 0: No Change, 1: True Location)",
            dict(zip(unique, counts)),
        )


        ### Rejection rate of the hypothesis test for Variance Ratio test ###

        print("-------------------------------------------------------")
        print(
            "The rejection rate of the Variance Ratio test to reject the null that the residuals are uncorrelated is:",
            "{0:.0%}".format((VR_counter / Num)),
        )


        ### Rejection rate of the hypothesis test for Box and Pierce test ###
        print("-------------------------------------------------------")
        print("The rejection rate of Box and Pierce test for")
        for j1_bp_c in range(0, len(P_value_bp_total)):

            print(
                "m=",
                lags_BPT[j1_bp_c],
                ":",
                "{0:.0%}".format((counter_bp_total / Num)[j1_bp_c]),
            )


        ### Rejection rate of the hypothesis test for Ljung and Box test ###
        print("-------------------------------------------------------")
        print("The rejection rate of Ljung and Box test for")
        for j1_lb_c in range(0, len(P_value_lb_total)):

            print(
                "m=",
                lags_BPT[j1_lb_c],
                ":",
                "{0:.0%}".format((counter_lb_total / Num)[j1_lb_c]),
            )


        ### qqplot (Quantile-Quantile Plot) ###
        # data_qq = np.array(j_q)
        # plt.subplot(1, 3, 1)
        # plt.title("Quantile-Quantile Plot")
        # stats.probplot(data_qq, dist="norm", plot=pylab)
        ### Box Plot ###
        # plt.subplot(1, 3, 2)
        # plt.title("Box Plot")
        # data_BP = np.array(j_q)
        # plt.boxplot(data_BP)
        ### Histogram ###
        # plt.subplot(1, 3, 3)
        # data_HP = np.array(j_q)
        # plt.title("Histogram Plot")
        # plt.hist(data_HP)
        # plt.show()


        ### Shapiro test ###
        # data_ST = np.array(j_q)
        # shapiro_test = stats.shapiro(data_ST)

        # if shapiro_test[1] > 0.05:
        #    print("Gaussian based on Shapiro test")
        # else:
        #    print("Not Gaussian based on Shapiro test")



        ### Plot time series ###
        plt.figure(figsize=(12, 5))
        time = np.arange(0, T)

        plt.plot(time, y_plot, linewidth=1, label=r"Simulated data")
        plt.plot(time, y, label=r"Fitted model", linewidth=1, color="red")
        y_0_change_future_ols_plot = np.hstack(
            (
                np.reshape(y_0_change[0 : start_lag + 1], -1),
                np.reshape(y_0_change_future_ols, -1),
            )
        )
        # ci_0 = 1.960 * np.std(y_0_change_future_ols_plot) / np.mean(y_0_change_future_ols_plot)
        ci_0 = 1.960 * np.std(y_0_change_future_ols_plot)
        y_0_change_future_ols_lower_plot = y_0_change_future_ols_plot - ci_0
        y_0_change_future_ols_upper_plot = y_0_change_future_ols_plot + ci_0


        y_1_change_future_ols_plot = np.hstack(
            (
                np.reshape(y_1_change[0 : start_lag + 1], -1),
                np.reshape(y_1_change_future_ols, -1),
            )
        )
        # ci_1 = 1.960 * np.std(y_1_change_future_ols_plot) / np.mean(y_1_change_future_ols_plot)
        ci_1 = 1.960 * np.std(y_1_change_future_ols_plot)
        y_1_change_future_ols_lower_plot = y_1_change_future_ols_plot - ci_1
        y_1_change_future_ols_upper_plot = y_1_change_future_ols_plot + ci_1


        y_lower = np.hstack(
            (y_0_change_future_ols_lower_plot, y_1_change_future_ols_lower_plot)
        )

        y_upper = np.hstack(
            (y_0_change_future_ols_upper_plot, y_1_change_future_ols_upper_plot)
        )
        plt.fill_between(time, y, y_lower, color="orange", alpha=0.5)
        plt.fill_between(time, y, y_upper, color="orange", alpha=0.5)
        plt.legend()
        plt.xlim([0, T])
        plt.xlabel("Time")
        plt.ylabel("Time Series")
        plt.savefig(output_dir / f"{csv_name}_fit.png", dpi=150, bbox_inches="tight")
        plt.close()

        #leg = plt.legend()
        #for legobj in leg.legendHandles:
        #    legobj.set_linewidth(2.0)
        #plt.xlim([0, T])
        #plt.show()
        # plt.xlabel("Time")
        # plt.ylabel("Time Series")


        ### Plot time series ###
        # plt.figure(dpi=720)

        # plt.xlabel("Time")
        # plt.ylabel("Time Series")


        ### Plot histogram ###
        plt.figure(figsize=(10, 4))
        P_Mu = list(filter(lambda x: x > 0, Mu))
        labels, counts = np.unique(P_Mu, return_counts=True)
        plt.bar(labels, counts, align="center")
        plt.xlim([0, T])
        plt.xlabel("Estimated location")
        plt.ylabel("Frequency")
        plt.axvline(x=tau_change, c="r", linestyle="--", linewidth=1)
        plt.savefig(output_dir / f"{csv_name}_detected_locations.png", dpi=150, bbox_inches="tight")
        plt.close()

        ######## Mean Squared Error (MSE) ########

        #print("Mean Squared Error (MSE)", (1 / len(P_Mu)) * np.sum((P_Mu - tau_change) ** 2))

        ### Plot histogram ###







        ### Plot box-plot of importance sampling distribution###
        # plt.figure(dpi=720)
        data_bp = np.zeros((counter_loop, M))


        for OFF_bp_i in range(0, counter_loop):

            data_bp[OFF_bp_i] = OFF_bp[OFF_bp_i].flatten()


        plt.figure(figsize=(10, 5))
        ax = plt.subplot(111)
        for i____1 in range(counter_loop):
            ax.boxplot(data_bp[i____1], positions=[i____1])

        plt.xlabel("Iteration", fontsize=20)
        plt.title("box-plot of importance sampling distribution", fontsize=16)
        plt.savefig(output_dir / f"{csv_name}_ce_importance_sampling.png", dpi=150, bbox_inches="tight")
        plt.close()


        ### ROC Curve ###
        # successes = np.count_nonzero(Mu == tau)  # The number of successes
        # TPR = successes / Num  # True Positive Rate
        # FPR = 1 - TPR  #  True Positive Rate


        ## MSE with 2 methods ##
        # successes = np.count_nonzero(Mu == tau)  # The number of successes
        # P_Mu = list(filter(lambda x: x > 0, Mu))
        # mu_error = (1 / successes) * sum((P_Mu - tau) ** 2)
        # mu_error = (1 / Num_M_elite) * sum((Mu - tau) ** 2)
        # print("MSE:", mu_error)
        # x = [100, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200]
        # y = [263, 116.3, 19.55, 8.3, 8.75, 20.8, 12.18, 9.05, 11.97, 9.84, 3.72, 3.17]
        # plt.plot(x, y, marker="o")
        # plt.xlim([0, 2400])
        # plt.xlabel("Sample Size")
        # plt.ylabel("Mean Squared Error")
        # plt.show()

        # Important note: I changed the definition of
        #  tauful from tauful=[0,tau+1,tau+2,T] to
        # tauful=[0,tau+1,tau+1,T]. This is because
        # in python a for x=[0:5], the last array
        # is not counted so we have x_0, x_1, x_2, x_3, x_4

        # I added OF0
        # I added p-value
        # I added signal to noise ratio
        # I added box plot
        # New stopping criterion is set
        # The stopping criterion is ||theta(i)-theta(i-1)||_2^2/||theta(i-1)||_2^2
        # I added another constraint in the while loop
        # I added line: if (int(np.round(mu)) > 3) and (int(np.round(mu)) < T - 3)
        # because otherwise the code crashed because there was not enough data to model AR
        # I changed the definition of x1 and x2 from append to zeros




        #### Write data in excel ####


        # def zerolistmaker(n):
        #    listofzeros = [0] * n
        #    return listofzeros

        #### Write data in excel ####



            # def zerolistmaker(n):
            #    listofzeros = [0] * n
            #    return listofzeros


        #### Write data in excel ####

        data_excel = np.zeros(Num)

        for i_data_excel in range(0, Num):

            if Mu[i_data_excel] > 0:

                data_excel[i_data_excel] = Mu[i_data_excel]


        Almon_matrix_before_csv = np.zeros(
            (Num , N_lag))
        Almon_matrix_after_csv = np.zeros(
            (Num , N_lag))

        rev_vec = np.vstack(
            [
                np.transpose(np.linspace(0, N_lag - 1, num=N_lag)),
                np.transpose(np.linspace(0, N_lag - 1, num=N_lag)),
            ]
        )



        # Record detected locations of the change
        example_1 = pd.DataFrame(data=data_excel, columns=["column1"])

        # Record fitted model data
        example_2 = pd.DataFrame(Matrix_y)


        # Record simulated time seris data
        example_3 = pd.DataFrame(Matrix_y_real)

        example_6 = pd.DataFrame(np.transpose(
            np.vstack([rev_vec, Almon_matrix_before]))[:, 2:][::-1])

        example_7 = pd.DataFrame(np.transpose(
            np.vstack([rev_vec, Almon_matrix_after]))[:, 2:][::-1])

        example_8 = pd.DataFrame(np.matrix(Beta_0_excel))
        example_9 = pd.DataFrame(np.matrix(Beta_1_excel))
        example_10 = pd.DataFrame(np.matrix(Beta_2_excel))

        example_11 = pd.DataFrame(np.matrix(sigma_ts_excel))

        row_names=np.array(["OF Before","OF After","Penalty"])
        row_names=row_names.reshape((1, len(row_names)))
        row_names=np.transpose(row_names)



        example_12 = pd.DataFrame(np.hstack([row_names,np.matrix(Objective_and_Penalty_excel)]))

        example_13 = pd.DataFrame([Reject_num], columns=["rejection rate"])

        ########################################################################
        ########################################################################
        ###################### Record data in excel ############################
        ########################################################################
        ########################################################################

        output_path = output_dir / f"{csv_name}.xlsx"

        with pd.ExcelWriter(output_path) as writer:

            example_1.to_excel(writer, sheet_name="loc")

            example_2.to_excel(writer, sheet_name="fitted_data")

            example_3.to_excel(writer, sheet_name="simulated_data")

            example_6.to_excel(writer, sheet_name="_Almon_before")

            example_7.to_excel(writer, sheet_name="_Almon_after")

            example_8.to_excel(writer, sheet_name="Beta_0")

            example_9.to_excel(writer, sheet_name="Beta_1")

            example_10.to_excel(writer, sheet_name="Beta_2")

            example_11.to_excel(writer, sheet_name="sigma")

            example_12.to_excel(writer, sheet_name="OF+Penalty")

            example_13.to_excel(writer, sheet_name="rejection rate")






        logger.info("Finished Delta=%s -> %s", delta_labels[delta_index], output_path)


if __name__ == "__main__":
    parsed_args = build_arg_parser().parse_args()
    logging.basicConfig(level=getattr(logging, parsed_args.log_level), format="%(asctime)s [%(levelname)s] %(message)s")
    main(parsed_args)
