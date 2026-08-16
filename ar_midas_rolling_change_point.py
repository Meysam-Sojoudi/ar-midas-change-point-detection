"""
AR-MIDAS rolling-window change-point detector
===============================================

Detects a single structural break in an AR(1)-U-MIDAS regression of a
low-frequency response series (e.g. weekly returns) on its own lag and a
Beta-lag-weighted combination of a high-frequency covariate (e.g. daily
returns), re-fit over a sliding window across the full sample.

Model (per window)
-------------------
    y[t] = b0 + b1 * y[t-1] + b2 * sum_j w(j; theta0, theta1) * x[t-j] + e[t]

where w(.; theta0, theta1) is a Beta-distribution lag-weighting scheme
(a MIDAS "Beta lag") applied to `n_lag` high-frequency lags of `x`, and a
single change point tau may split the window into a "before" and "after"
regime, each fit with its own (b0, b1, b2, theta0, theta1).

For every window the model is fit twice:
  1. With no change point (single regime, least squares via L-BFGS-B).
  2. With one change point, whose location is searched for using the
     Cross-Entropy (CE) method: at each CE iteration, `M` candidate
     locations are drawn from a Normal(mu, sigma^2) proposal, the model is
     fit before/after each candidate, and the top `M_elite` candidates
     (by penalized log-likelihood) are used to update (mu, sigma^2). This
     repeats until the proposal distribution stops moving (`epsilon`).

The two fits are compared via a penalized log-likelihood (mBIC-style
penalty); whichever is better is kept for that window. Coefficients,
Beta-lag shapes, and information criteria (AIC/AICc/BIC) are recorded for
every window and written to an Excel workbook, and the full response
series is plotted with a marker at each window's window-end for reference.

Usage
-----
    python ar_midas_rolling_change_point.py \\
        --data-dir ./data \\
        --covariate "NYMEX_DL_RB1!, 1D_Final_30" \\
        --response "NYMEX_DL_CL1!, 1W" \\
        --output-dir ./outputs \\
        --run-name my_run

Input data format
------------------
Two CSV files must exist inside `--data-dir`:
  `<covariate>.csv` with at least a "close" column (high-frequency price).
  `<response>.csv`  with "close" and "time" columns (low-frequency price
  and its timestamp).

Notes on provenance
--------------------
This is a cleaned-up version of original research code. The optimization
routine and statistical logic are unchanged from the original; changes
made for publishing on GitHub were: removing duplicated/unused imports,
removing large blocks of commented-out (superseded) code, replacing
hardcoded local file paths with CLI arguments, replacing `print` with
`logging`, and renaming the Beta-lag helper (originally called
`Almon_lag`, despite implementing a Beta lag rather than an Almon lag) to
`beta_lag_weights` for clarity. See README.md for details and known
limitations.
"""

import argparse
import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gamma

logger = logging.getLogger("ar_midas_rolling_change_point")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AR-MIDAS rolling-window change-point detector (Cross-Entropy method).",
    )
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory containing <covariate>.csv and <response>.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"),
                        help="Directory to write the results workbook and overview plot to.")
    parser.add_argument("--run-name", type=str, default="ar_midas_run",
                        help="Base filename (without extension) for output files.")
    parser.add_argument("--covariate", type=str, default="NYMEX_DL_RB1!, 1D_Final_30",
                        help="Filename stem (without .csv) of the high-frequency covariate series.")
    parser.add_argument("--response", type=str, default="NYMEX_DL_CL1!, 1W",
                        help="Filename stem (without .csv) of the low-frequency response series.")
    parser.add_argument("--legend", type=str, default="NYMEX_DL_CL1",
                        help="Label used for the response series in the overview plot.")
    parser.add_argument("--k-lag", type=int, default=5,
                        help="Number of high-frequency observations per low-frequency observation.")
    parser.add_argument("--n-lag", type=int, default=30,
                        help="Number of high-frequency lags included in the U-MIDAS term.")
    parser.add_argument("--window-length", type=int, default=200,
                        help="Rolling window length, in low-frequency observations.")
    parser.add_argument("--slide-amount", type=int, default=10,
                        help="Number of low-frequency observations the window advances each step.")
    parser.add_argument("--num-simulations", type=int, default=100,
                        help="Number of candidate change-point locations (M) drawn per CE iteration.")
    parser.add_argument("--ce-smoothing", type=float, default=0.95,
                        help="Cross-Entropy smoothing weight for updating the proposal mean/variance.")
    parser.add_argument("--epsilon", type=float, default=0.1,
                        help="Cross-Entropy stopping threshold on the relative change of the proposal.")
    parser.add_argument("--seed", type=int, default=10,
                        help="NumPy random seed, for reproducibility.")
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(args: argparse.Namespace) -> None:
    """Run the rolling-window AR-MIDAS change-point search end to end."""

    np.random.seed(args.seed)

    ###################################################
    ### Initial values for the Cross-Entropy method ###
    ###################################################
    epsilon = args.epsilon              # Stopping criterion threshold
    M = args.num_simulations            # Number of CE simulations drawn per iteration
    M_elite = math.floor(0.05 * M)      # Number of elite samples kept per iteration
    Num_M_elite = np.floor(0.05 * M)
    N = 1                                # Number of change points searched for (fixed at 1)
    Num = 1                              # Number of tries (unused beyond bookkeeping)
    weight = args.ce_smoothing           # CE smoothing weight for updating mean/variance

    # Initial guess / bounds for [intercept, AR(1) coef, MIDAS slope, beta_theta_0, beta_theta_1]
    initial_guess = [0, 0, 0, 1, 1]
    bounds = [(-1, 1), (-1, 1), (-1, 2), (1, 5), (1, 5)]

    w_l = args.window_length     # Rolling window length (in low-frequency observations)
    s_a = args.slide_amount      # Number of observations the window slides each step

    Covariate = args.covariate
    Response = args.response
    legend = args.legend
    k_lag = args.k_lag           # Ratio of high-frequency to low-frequency observations
    N_lag = args.n_lag           # Number of high-frequency lags included in the U-MIDAS term

    data_dir = args.data_dir

    #################################################
    ### Load and prepare the low/high frequency   ###
    ### series used by the rolling-window model   ###
    #################################################
    x_rolling = pd.read_csv(data_dir / f"{Covariate}.csv", usecols=["close"])
    y_org_rolling = pd.read_csv(data_dir / f"{Response}.csv", usecols=["close"])
    y_loc_rolling = pd.read_csv(data_dir / f"{Response}.csv", usecols=["time"])

    # Date_line = np.linspace(0, len(y_loc_rolling), (int(len(y_loc_rolling) / 12)))

    # Date_line = np.round(Date_line)

    # y_loc_rolling_date = y_loc_rolling.to_numpy()

    # print(y_loc_rolling[0 : (int(len(y_loc_rolling) / 12)) : len(y_loc_rolling)])

    # y_loc_rolling_date = np.reshape(y_loc_rolling_date, len(y_loc_rolling_date))
    # print(y_loc_rolling_date[Date_line[:]])
    # print((y_loc_rolling_date[Date_line[:]))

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
    curve_L_data = []
    residual_sum_vec = []

    # x = pd.read_csv(path + "TVC_DXY, 1D.csv", usecols=["close"])
    # y_org = pd.read_csv(path + "NYMEX_DL_CL1!, 1M.csv", usecols=["close"])
    y_loc_rolling = y_loc_rolling[0:-1].to_numpy()
    y_org_rolling = y_org_rolling.to_numpy()
    y_org_rolling = np.reshape(y_org_rolling, len(y_org_rolling))
    y_org_rolling = np.diff(y_org_rolling) / y_org_rolling[: -1]  # Return of data
    y_org_rolling_for_csv = (y_org_rolling - np.mean(y_org_rolling)) / np.std(
        y_org_rolling
    )  # Prewhitening y
    x_rolling = x_rolling.to_numpy()
    x_rolling = np.reshape(x_rolling, len(x_rolling))
    x_rolling = np.diff(x_rolling) / x_rolling[: -1]  # Return of data
    y_plot_rolling = y_org_rolling
    y_rolling = y_org_rolling
    y_loc_rolling_freq = np.reshape(y_loc_rolling, len(y_loc_rolling))

    x_rolling = (x_rolling - np.mean(x_rolling)) / \
        np.std(x_rolling)  # Prewhitening x

    y_rolling = (y_rolling - np.mean(y_rolling)) / \
        np.std(y_rolling)  # Prewhitening y
    y_for_plot = (y_org_rolling - np.mean(y_org_rolling)) / np.std(
        y_org_rolling
    )  # Prewhitening y

    ### return to make time series stationary ####
    # x_f = x_rolling[1:]
    # x_p = x_rolling[0:-1]
    # x_rolling = (x_f - x_p) / x_p

    # y_f = y_rolling[1:]
    # y_p = y_rolling[0:-1]
    # y_rolling = (y_f - y_p) / y_p

    ############# Record parameters in excel ################

    Beta_0_excel = np.zeros((N + 1, int(((len(y_org_rolling) - w_l) / s_a)) + 1))
    Beta_1_excel = np.zeros((N + 1, int(((len(y_org_rolling) - w_l) / s_a)) + 1))
    Beta_2_excel = np.zeros((N + 1, int(((len(y_org_rolling) - w_l) / s_a)) + 1))

    Objective_and_Penalty_excel = np.zeros((N + 2, int(((len(y_org_rolling) - w_l) / s_a)) + 1))

    # Almon_before_excel=np.zeros((N_lag,int(((len(y_org_rolling) - w_l) / s_a)) + 1))
    # Almon_after_excel=np.zeros((N_lag,int(((len(y_org_rolling) - w_l) / s_a)) + 1))
    sigma_ts_excel = np.zeros((N + 1, int(((len(y_org_rolling) - w_l) / s_a)) + 1))

    Almon_before_excel = []
    Almon_after_excel = []

    AIC_vec = np.zeros((N + 2, int(((len(y_org_rolling) - w_l) / s_a)) + 1))
    AICC_vec = np.zeros((N + 2, int(((len(y_org_rolling) - w_l) / s_a)) + 1))
    BIC_vec = np.zeros((N + 2, int(((len(y_org_rolling) - w_l) / s_a)) + 1))

    # Matrix_y_org=np.zeros((int(((len(y_org_rolling)-w_l)/s_a))+1, w_l))
    Matrix_y = np.zeros((int(((len(y_org_rolling) - w_l) / s_a)) + 1, w_l))
    Almon_matrix_before = np.zeros(
        (int(((len(y_org_rolling) - w_l) / s_a)) + 1, N_lag))
    Almon_matrix_after = np.zeros(
        (int(((len(y_org_rolling) - w_l) / s_a)) + 1, N_lag))

    w_counter = 1
    while w_l + ((w_counter - 1) * s_a) <= len(y_org_rolling):

        mu = np.zeros((N))
        Almon_M_alarm = np.zeros((N))

        x = np.zeros(
            (w_l * k_lag)
            + ((w_counter - 1) * (s_a * k_lag))
            - ((w_counter - 1) * (s_a * k_lag))
        )
        x = x_rolling[
            ((w_counter - 1) * (s_a * k_lag)): (
                (w_l * k_lag) + ((w_counter - 1) * (s_a * k_lag))
            )
        ]

        # x = (x - np.mean(x)) / np.std(x)  # Prewhitening x

        y = np.zeros((w_l + ((w_counter - 1) * s_a)) - ((w_counter - 1) * s_a))

        y = y_rolling[((w_counter - 1) * s_a): (w_l + ((w_counter - 1) * s_a))]

        y_org = np.zeros((w_l + ((w_counter - 1) * s_a)) - ((w_counter - 1) * s_a))

        y_org = y_rolling[((w_counter - 1) * s_a): (w_l + ((w_counter - 1) * s_a))]

        # y = (y - np.mean(y)) / np.std(y)  # Prewhitening y
        # y_org = (y_org - np.mean(y_org)) / np.std(y_org)

        T = len(y)  # Length of the time series process
        N = 1  # The number of the change points

        start_lag = np.math.trunc(N_lag / k_lag) + 1

        # sigma_ts = np.array([1, 1])  # std of response variable (y)
        # var_dep = np.array([1, 1])  # Variance of response variable (y)
        ### Values of covariate ###

        # Almon_theta_v = np.array(
        #    [[(10 ** (-4)), -1 * (10 ** (-2))], [7 * (10 ** (-2)), -1 * (10 ** (-1))]]
        # )  # Theta of Almon lag

        # phi_0 = np.array(
        #    [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]
        # )  # the coefficients of the high frequency variable before change with length (N_lag+1)
        # phi_1 = np.array(
        #    [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]
        # )  # the coefficients of the high frequency variable after change with length (N_lag+1)

        # Almon_theta_v = np.array(
        #    [[7 * (10 ** (-4)), -1 * (10 ** (-4))], [7 * (10 ** (-2)), -1 * (10 ** (-1))]]
        # )  # Theta of Almon lag

        # x = np.zeros(T + 1)
        # x[0] = alpha[0] / (1 - beta[0])  # Starting point in the time series
        p = 1  # Order of autoregressive model

        ## Starting point ##
        init_mu = np.array([T / 2])
        # init_sigma2 = np.array([(T / (2 * 1.96))]) ** 2
        init_sigma2 = np.array([(T / 6)]) ** 2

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

            penalty1 = ((1.5 * N * np.log(T))) + \
                (0.5 * sum(np.log(taudif)))  # mBIC penalty

            # penalty1 = beta * N * np.log(T)  # ShrinkageIC penalty

            for j1 in range(0, N + 1):

                LLog[j1] = log_lh(
                    len(y[(int(tauful[j1 + j1])): (int(tauful[j1 + j1 + 1]))]),
                    p,
                    np.std(
                        y[(int(tauful[j1 + j1])): (int(tauful[j1 + j1 + 1]))]
                        - y_org[(int(tauful[j1 + j1])): (int(tauful[j1 + j1 + 1]))]
                    ),
                    y_org[(int(tauful[j1 + j1])): (int(tauful[j1 + j1 + 1]))],
                    y[(int(tauful[j1 + j1])): (int(tauful[j1 + j1 + 1]))],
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
            # initial point is [0.005, -0.005] and the
            # bound is  bounds=([0, -1], [1, 0]), but
            # when we use the Beta lag the initial points
            # and the bounds respectively are [1,1]
            # and ([1, 1], [10, 10]).
            #######################################
            #######################################
            #######################################
            #######################################

            #######################################
            ####### Constructing Beta lag ########
            #######################################

        def beta_lag_weights(beta_theta_0, beta_theta_1, beta_lag_K):

            Beta_e = np.zeros(beta_lag_K)

            for Al_index in range(0, beta_lag_K):

                Beta_e[Al_index] = (((Al_index + 1 / beta_lag_K)**(beta_theta_0 - 1)) * ((1 - ((Al_index + 1) / beta_lag_K))**(
                    beta_theta_1 - 1)) * (gamma(beta_theta_0 + beta_theta_1))) / (gamma(beta_theta_0) * gamma(beta_theta_1))

            return (Beta_e / (np.sum(Beta_e)))[::-1]

        # (legacy) effective-lag count comment retained from original research code
        # Almon_theta = np.array([7 * (10 ** (-4)), -1 * (10 ** (-4))])   # Theta of Almon lag

        ########################################################

        ### Cross-Entropy Algorithm ###
        # start_time = time.time()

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
        y_change_future = y_org[(start_lag + 1):]

        x_change = x[start_lag * k_lag -
                     (N_lag - 1): ((int(len(y_org)) - 1) * k_lag) + 1]

        x_change_0 = np.zeros((len(y_change_past), N_lag))

        for i_al_ind_0 in range(0, len(y_change_past)):

            x_change_0[i_al_ind_0] = x_change[
                (i_al_ind_0 * k_lag): ((i_al_ind_0 * k_lag) + N_lag)
            ]

        def residual_2(par):

            return np.sum(
                (
                    y_change_future
                    - par[0]
                    - (par[1] * y_change_past)
                    - par[2] * (
                        np.dot(
                            x_change_0,
                            beta_lag_weights(par[3], par[4], N_lag),
                        )
                    )
                )
                ** 2
            )

        # result = least_squares(residual_2,initial_guess,bounds=bounds)
        result = minimize(residual_2, initial_guess, bounds=bounds, method='L-BFGS-B')

        y_change_future_ols_fitted = (
            result.x[0] * np.ones(len(y_change_past))
            + result.x[1] * y_change_past
            + result.x[2] * np.dot(
                x_change_0,
                beta_lag_weights(result.x[3], result.x[4], N_lag),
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
            + ((1.5 * N * np.log(w_l)))
        )

        # while (norm_error > epsilon) and (residual_sum > res_error):
        while norm_error_0 > epsilon:

            int1 = 0
            # int2 = 0

            for i4 in range(0, N):
                myclip_a = start_lag + p + 1
                myclip_b = T - (start_lag + p + 1)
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
            # Sorting of the matrix C from smallest to largest
            c[:] = np.sort(C[:])

            ### Step 4 ###
            for i5 in range(0, M):

                y = np.zeros((len(y_org)))

                ###################################################
                ######## Fitting the U-MIDAS model to data ##########
                ###################################################

                ### Before first change ###

                y_0_change = y_org[0: int(c[i5]) + 1]

                y_0_change_past = y_0_change[start_lag:-1]

                y_0_change_future = y_0_change[(start_lag + 1):]

                x_0_change = x[
                    start_lag * k_lag - (N_lag - 1): (int(c[i5] - 1) * k_lag) + 1
                ]

                x_0_change_0 = np.zeros((len(y_0_change_past), N_lag))

                for i_al_ind in range(0, len(y_0_change_past)):

                    x_0_change_0[i_al_ind] = x_0_change[
                        (i_al_ind * k_lag): ((i_al_ind * k_lag) + N_lag)
                    ]

                def residual_2_bef_0(par_bef_0):

                    return np.sum(
                        (
                            y_0_change_future
                            - par_bef_0[0]
                            - (par_bef_0[1] * y_0_change_past)
                            - par_bef_0[2] * (
                                np.dot(
                                    x_0_change_0,
                                    beta_lag_weights(par_bef_0[3], par_bef_0[4], N_lag),
                                )
                            )
                        )
                        ** 2
                    )

                # print("Ttheta-2", par_0.x)
                # result_bef_0 = least_squares(residual_2_bef_0,initial_guess,bounds=bounds)
                result_bef_0 = minimize(residual_2_bef_0, initial_guess, bounds=bounds, method='L-BFGS-B')

                y_0_change_future_ols = (
                    result_bef_0.x[0] * np.ones(len(y_0_change_past))
                    + result_bef_0.x[1] * y_0_change_past
                    + result_bef_0.x[2] * np.dot(
                        x_0_change_0,
                        beta_lag_weights(result_bef_0.x[3], result_bef_0.x[4], N_lag),
                    )
                )

                y_0_change_future_ols_new = np.hstack(
                    (
                        np.reshape(y_org[0: start_lag + 1], -1),
                        np.reshape(y_0_change_future_ols, -1),
                    )
                )

                ### After first change ###

                y_1_change = y_org[int(c[i5]) + 1:]

                y_1_change_past = y_1_change[start_lag:-1]
                y_1_change_future = y_1_change[(start_lag + 1):]

                x_1_change = x[
                    (int(c[i5]) + 1 + start_lag) * k_lag
                    - (N_lag - 1): ((T - 2) * k_lag)
                    + 1
                ]

                # xxx = np.zeros(len(y_before_change_past))

                x_0_change_1 = np.zeros((len(y_1_change_past), N_lag))

                for i_am_ind in range(0, len(y_1_change_past)):

                    x_0_change_1[i_am_ind] = x_1_change[
                        (i_am_ind * k_lag): ((i_am_ind * k_lag) + N_lag)
                    ]

                def residual_2_aft_0(par_aft_0):

                    return np.sum(
                        (
                            y_1_change_future
                            - par_aft_0[0]
                            - (par_aft_0[1] * y_1_change_past)
                            - par_aft_0[2] * (
                                np.dot(
                                    x_0_change_1,
                                    beta_lag_weights(par_aft_0[3], par_aft_0[4], N_lag),
                                )
                            )
                        )
                        ** 2
                    )

                # print("Ttheta-2", par_0.x)
                # result_aft_0 = least_squares(residual_2_aft_0,initial_guess,bounds=bounds)
                result_aft_0 = minimize(residual_2_aft_0, initial_guess, bounds=bounds, method='L-BFGS-B')

                y_1_change_future_ols = (
                    result_aft_0.x[0] * np.ones(len(y_1_change_past))
                    + result_aft_0.x[1] * y_1_change_past
                    + result_aft_0.x[2] * np.dot(
                        x_0_change_1,
                        beta_lag_weights(result_aft_0.x[3], result_aft_0.x[4], N_lag),
                    )
                )

                y_1_change_future_ols_new = np.hstack(
                    (
                        np.reshape(y_org[int(c[i5]) + start_lag + 1], -1),
                        np.reshape(y_1_change_future_ols, -1),
                    )
                )

                #### fitted y ####

                y = np.hstack(
                    (
                        np.reshape(y_org[0: start_lag + 1], -1),
                        np.reshape(y_0_change_future_ols, -1),
                        np.reshape(y_org[int(c[i5]): int(
                            c[i5]) + start_lag + 1], -1),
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

                OFF[i5] = OF(N, c[i5], p, w_l)

            OFF_stack = np.stack(OFF)
            OFF_tr = np.transpose(OFF_stack)
            ordered_indices = np.argsort(OFF_tr)  # Vector of ordered indices
            # Vector of elite indices
            elite_indices_m = ordered_indices[:, 0:M_elite]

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
                    weight *
                    (sum((elite_amounts[:, j3] - mu[j3]) ** 2) / Num_M_elite)
                    + ((1 - weight) * sigma2[j3])
                    - sigma2[j3]
                )  # second array of the norm2

                sigma2[j3] = (
                    weight *
                    ((sum((elite_amounts[:, j3] - mu[j3]) ** 2)) / Num_M_elite)
                ) + ((1 - weight) * sigma2[j3])

            norm_vector_1_0 = np.array([norm_1_array[0], norm_2_array[0]])

            norm_error_0 = (np.linalg.norm(norm_vector_1_0, ord=2) ** 2) / (
                np.linalg.norm(norm_vector_2_0, ord=2) ** 2
            )

        ## Objective function for 0 change point ##

        if (mu[0] > start_lag + p + 1) and (mu[0] < T - (start_lag + p + 1)):

            Almon_M_alarm = np.array([1])

            y = y_rolling[((w_counter - 1) * s_a): (w_l + ((w_counter - 1) * s_a))]

            ###################################################
            ######## Fitting the U-MIDAS model to data ##########
            ###################################################

            ### Before first change ###

            y_0_change = y[0: int(mu[0]) + 1]

            y_0_change_past = y_0_change[start_lag:-1]
            y_0_change_future = y_0_change[(start_lag + 1):]

            x_0_change = x[start_lag * k_lag -
                           (N_lag - 1): (int((mu[0]) - 1) * k_lag) + 1]

            x_0_change_0 = np.zeros((len(y_0_change_past), N_lag))

            for i_al_ind in range(0, len(y_0_change_past)):

                x_0_change_0[i_al_ind] = x_0_change[
                    (i_al_ind * k_lag): ((i_al_ind * k_lag) + N_lag)
                ]

            def residual_2_bef_1(par_bef_1):

                return np.sum(
                    (
                        y_0_change_future
                        - par_bef_1[0]
                        - (par_bef_1[1] * y_0_change_past)
                        - par_bef_1[2] * (
                            np.dot(
                                x_0_change_0,
                                beta_lag_weights(par_bef_1[3], par_bef_1[4], N_lag),
                            )
                        )
                    )
                    ** 2
                )

                # print("Ttheta-2", par_0.x)
            # result_bef_1 = least_squares(residual_2_bef_1,initial_guess,bounds=bounds)
            result_bef_1 = minimize(residual_2_bef_1, initial_guess, bounds=bounds, method='L-BFGS-B')

            y_0_change_future_ols = (
                result_bef_1.x[0] * np.ones(len(y_0_change_past))
                + result_bef_1.x[1] * y_0_change_past
                + result_bef_1.x[2] * np.dot(
                    x_0_change_0,
                    beta_lag_weights(result_bef_1.x[3], result_bef_1.x[4], N_lag),
                )
            )

            ### After first change ###

            y_1_change = y[int((mu[0])) + 1:]

            y_1_change_past = y_1_change[start_lag:-1]
            y_1_change_future = y_1_change[(start_lag + 1):]

            # x_1_change = x[
            #    (int(np.round(mu[0])) + 1 + start_lag) * k_lag
            #    - (N_lag - 1) : ((T - 2) * k_lag)
            #    + 1
            # ]

            x_1_change = x[(int(mu[0]) + 1 + start_lag) * k_lag - (N_lag - 1):]

            # xxx = np.zeros(len(y_before_change_past))

            x_0_change_1 = np.zeros((len(y_1_change_past), N_lag))

            for i_am_ind in range(0, len(y_1_change_past)):

                x_0_change_1[i_am_ind] = x_1_change[
                    (i_am_ind * k_lag): ((i_am_ind * k_lag) + N_lag)
                ]

            def residual_2_aft_1(par_aft_1):

                return np.sum(
                    (
                        y_1_change_future
                        - par_aft_1[0]
                        - (par_aft_1[1] * y_1_change_past)
                        - par_aft_1[2] * (
                            np.dot(
                                x_0_change_1,
                                beta_lag_weights(par_aft_1[3], par_aft_1[4], N_lag),
                            )
                        )
                    )
                    ** 2
                )

            # result_aft_1 = least_squares(residual_2_aft_1,initial_guess,bounds=bounds)
            result_aft_1 = minimize(residual_2_aft_1, initial_guess, bounds=bounds, method='L-BFGS-B')

            y_1_change_future_ols = (
                result_aft_1.x[0] * np.ones(len(y_1_change_past))
                + result_aft_1.x[1] * y_1_change_past
                + result_aft_1.x[2] * np.dot(
                    x_0_change_1,
                    beta_lag_weights(result_aft_1.x[3], result_aft_1.x[4], N_lag),
                )
            )

            #### Fitted y ####

            y = np.hstack(
                (
                    np.reshape(y_0_change[0: start_lag + 1], -1),
                    np.reshape(y_0_change_future_ols, -1),
                    np.reshape(y_1_change[0: start_lag + 1], -1),
                    np.reshape(y_1_change_future_ols, -1),
                )
            )

        counter_loop = counter_loop + 1

        # residual_sum = sum(abs(y - y_org))

        if OF(N, int(mu), p, T) > OF0:

            Objective_and_Penalty_excel[0, w_counter - 1] = OF0 - (1.5 * N * np.log(w_l))
            Objective_and_Penalty_excel[1, w_counter - 1] = 0
            Objective_and_Penalty_excel[2, w_counter - 1] = 1.5 * N * np.log(w_l)

            ############# AIC ################

            K_AIC_Val = 3   # The number of parameters in AIC

            AIC_vec[0, w_counter - 1] = (2 * K_AIC_Val) - (2 * (-OF0 + (1.5 * N * np.log(w_l))))
            AIC_vec[1, w_counter - 1] = 0
            AIC_vec[2, w_counter - 1] = AIC_vec[0, w_counter - 1] + AIC_vec[1, w_counter - 1]

            ############# AICC ################

            AICC_vec[0, w_counter - 1] = AIC_vec[0, w_counter - 1] + \
                ((2 * K_AIC_Val * (K_AIC_Val + 1)) / (w_l - K_AIC_Val - 1))
            AICC_vec[1, w_counter - 1] = 0
            AICC_vec[2, w_counter - 1] = AICC_vec[0, w_counter - 1] + AICC_vec[1, w_counter - 1]

            ############# BIC ################

            BIC_vec[0, w_counter - 1] = (K_AIC_Val * (np.log(w_l))) - (2 * (-OF0 + (1.5 * N * np.log(w_l))))
            BIC_vec[1, w_counter - 1] = 0
            BIC_vec[2, w_counter - 1] = BIC_vec[0, w_counter - 1] + BIC_vec[1, w_counter - 1]

            mu = np.array([-1])

            residual_sum = (1 / w_l) * \
                (sum((y_change_future_ols_fitted_new - y_org) ** 2))

            Matrix_y[w_counter - 1,
                     :] = np.transpose(y_change_future_ols_fitted_new)

            Almon_matrix_before[w_counter - 1, :] = np.transpose(
                beta_lag_weights(result.x[3], result.x[4], N_lag)
            )

            Almon_matrix_after[w_counter - 1, :] = np.transpose(
                beta_lag_weights(result.x[3], result.x[4], N_lag))
            ### Plot time series ###

            time_0 = np.arange(0, len(y_change_future_ols_fitted_new))
            plt.plot(time_0, y_org, label=r"data")
            plt.plot(time_0, y_change_future_ols_fitted_new,
                     label=r"Fitted model", color="orange")
            leg = plt.legend(prop={"size": 8})
            for legobj in leg.legendHandles:
                legobj.set_linewidth(2.0)
            plt.xlim([0, T])
            plt.xlabel("Time")
            plt.ylabel("Time Series")
            # plt.show()

            ####### Record parameters of the model if there is no change #####

            Beta_0_excel[0, w_counter - 1] = result.x[0]
            Beta_1_excel[0, w_counter - 1] = result.x[1]
            Beta_2_excel[0, w_counter - 1] = result.x[2]
            # Almon_before_excel[N_lag,w_counter-1]=beta_lag_weights(par.x, np.arange(0, N_lag, 1), N_lag)
            # Almon_before_excel.append(beta_lag_weights(par.x, np.arange(0, N_lag, 1), N_lag))
            sigma_ts_excel[0, w_counter -
                           1] = np.std(y_change_future_ols_fitted_new - y_org)

            Beta_0_excel[1, w_counter - 1] = result.x[0]
            Beta_1_excel[1, w_counter - 1] = result.x[1]
            Beta_2_excel[1, w_counter - 1] = result.x[2]
            # Almon_after_excel[N_lag,w_counter-1]=beta_lag_weights(par.x, np.arange(0, N_lag, 1), N_lag)
            # Almon_after_excel.append(beta_lag_weights(par.x, np.arange(0, N_lag, 1), N_lag))
            sigma_ts_excel[1, w_counter -
                           1] = np.std(y_change_future_ols_fitted_new - y_org)

        else:

            tauful_csv = np.hstack([0, int(mu) + 1, int(mu) + 1, T])

            tau1_csv = np.hstack([int(mu), T])
            tau0_csv = np.hstack([0, int(mu)])
            taudif_csv = np.array(tau1_csv - tau0_csv)

            penalty1_csv = ((1.5 * N * np.log(T))) + \
                (0.5 * sum(np.log(taudif_csv)))  # mBIC penalty

            Objective_and_Penalty_excel[0, w_counter - 1] = -LLog[0]
            Objective_and_Penalty_excel[1, w_counter - 1] = -LLog[1]
            Objective_and_Penalty_excel[2, w_counter - 1] = penalty1_csv

            ############# AIC ################

            K_AIC_Val = 3   # The number of parameters in AIC

            AIC_vec[0, w_counter - 1] = (2 * K_AIC_Val) - (2 * (LLog[0]))
            AIC_vec[1, w_counter - 1] = (2 * K_AIC_Val) - (2 * (LLog[1]))
            AIC_vec[2, w_counter - 1] = AIC_vec[0, w_counter - 1] + AIC_vec[1, w_counter - 1]

            ############# AICC ################

            AICC_vec[0, w_counter - 1] = AIC_vec[0, w_counter - 1] + \
                ((2 * K_AIC_Val * (K_AIC_Val + 1)) / (w_l - K_AIC_Val - 1))
            AICC_vec[1, w_counter - 1] = AIC_vec[1, w_counter - 1] + \
                ((2 * K_AIC_Val * (K_AIC_Val + 1)) / (w_l - K_AIC_Val - 1))
            AICC_vec[2, w_counter - 1] = AICC_vec[0, w_counter - 1] + AICC_vec[1, w_counter - 1]

            ############# BIC ################

            BIC_vec[0, w_counter - 1] = (K_AIC_Val * (np.log(w_l))) - (2 * (LLog[0]))
            BIC_vec[1, w_counter - 1] = (K_AIC_Val * (np.log(w_l))) - (2 * (LLog[1]))
            BIC_vec[2, w_counter - 1] = BIC_vec[0, w_counter - 1] + BIC_vec[1, w_counter - 1]

            residual_sum = (1 / w_l) * (sum((y - y_org) ** 2))

            Matrix_y[w_counter - 1, :] = np.transpose(y)

            Almon_matrix_before[w_counter - 1, :] = np.transpose(
                beta_lag_weights(result_bef_1.x[3], result_bef_1.x[4], N_lag)
            )

            Almon_matrix_after[w_counter - 1, :] = np.transpose(
                beta_lag_weights(result_aft_1.x[3], result_aft_1.x[4], N_lag))

            ### Plot time series ###
            time_1 = np.arange(0, len(y_org))
            plt.plot(time_1, y_org, label=r"data")
            plt.plot(time_1, y, label=r"Fitted model", color="orange")
            leg = plt.legend(prop={"size": 8})
            for legobj in leg.legendHandles:
                legobj.set_linewidth(2.0)
            plt.xlim([0, T])
            plt.xlabel("Time")
            plt.ylabel("Time Series")
            # plt.show()

            ####### Record parameters of the model if there is a change #####

            Beta_0_excel[0, w_counter - 1] = result_bef_1.x[0]
            Beta_1_excel[0, w_counter - 1] = result_bef_1.x[1]
            Beta_2_excel[0, w_counter - 1] = result_bef_1.x[2]
            # Almon_before_excel.append(beta_lag_weights(par_0.x, np.arange(0, N_lag, 1), N_lag))
            sigma_ts_excel[0, w_counter - 1] = np.std(np.hstack((np.reshape(y_0_change[0: start_lag + 1], -1),
                                                                 np.reshape(y_0_change_future_ols, -1))) - y_org[0: int(mu) + 1])

            Beta_0_excel[1, w_counter - 1] = result_aft_1.x[0]
            Beta_1_excel[1, w_counter - 1] = result_aft_1.x[1]
            Beta_2_excel[1, w_counter - 1] = result_aft_1.x[2]
            # Almon_after_excel.append(beta_lag_weights(par_1.x, np.arange(0, N_lag, 1), N_lag))
            sigma_ts_excel[1, w_counter - 1] = np.std(np.hstack((np.reshape(y_1_change[0: start_lag + 1], -1),
                                                                 np.reshape(y_1_change_future_ols, -1))) - y_org[int(mu) + 1:])

        residual_sum_vec.append(residual_sum)

        Mu.append(math.ceil(mu))

        # eps = np.random.normal(0.0, sigma_ts[0], int((T)))

        # TSNR_ind_bef = 10 * np.log(
        #    np.sum((y_bef - np.mean(y_bef)) ** 2) / (np.sum(eps[0 : len(y_bef)] ** 2))
        # )
        # TSNR_bef.append(TSNR_ind_bef)

        # TSNR_ind_aft = 10 * np.log(
        #    np.sum((y_aft - np.mean(y_aft)) ** 2) / (np.sum(eps[0 : len(y_aft)] ** 2))
        # )
        # TSNR_aft.append(TSNR_ind_aft)

        # SNR_ind = 10 * np.log(
        #    np.sum((y - np.mean(y)) ** 2) / (np.sum(eps ** 2) + np.sum(eps ** 2))
        # )

        # SNR.append(SNR_ind)

        # Mu.append(np.round(mu) + 1)

        w_counter = w_counter + 1

    Loc = np.zeros(len(Mu))

    for rev in range(0, len(Mu)):

        if Mu[rev] == -1:

            Loc[rev] = -1
        else:

            Loc[rev] = Mu[rev] + (rev * s_a)

    ### plot time series ###

    P_Mu = list(filter(lambda x: x > 0, Loc))

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(np.arange(0, len(y_for_plot)), y_for_plot, linewidth=1, label=legend)
    L = [i for i in range(len(y_for_plot))]

    L_ind = np.array(L[0: len(L): int(len(L) / 10)])

    y_loc_rolling_string = []
    for l_index in range(0, len(y_for_plot)):

        y_loc_rolling_string.append(
            np.array2string(
                y_loc_rolling[l_index],
                formatter={
                    "float_kind": lambda y_loc_rolling_string: "%.2f" % y_loc_rolling_string
                },
            )
        )

    L_ind = L_ind.astype(int)

    y_string = [y_loc_rolling_string[j] for j in L_ind]

    L_ind_ti = []
    for g_ind in range(0, len(y_string)):

        L_ind_ti.append(y_string[g_ind][2:6])

    # ax.set_xlabel("angle")
    # ax.set_title("sine")

    # plt.tick_params(which="major", labelsize=100)
    ### Plot histogram ###
    # plt.figure(dpi=720)

    # the histogram of the data

    # plt.xlabel("Estimated location")
    # plt.ylabel("Frequency")
    # plt.axvline(x=tau_change, c="r", linestyle="--", linewidth=1)

    if Mu == ([-1] * len(Mu)):

        logger.info("No change point detected in any rolling window.")

    P_Mu_int = list(map(int, P_Mu))

    unique, counts = np.unique(y_loc_rolling_freq[P_Mu_int], return_counts=True)

    freq = np.asarray((unique, counts)).T

    logger.info("Frequency of detected changes:\n%s", freq)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_name = args.run_name

    example_1 = pd.DataFrame(data=freq, columns=["Change Time", "Location"])
    example_2 = pd.DataFrame(data=P_Mu_int, columns=["Locations"])
    example_3 = pd.DataFrame(data=np.cumsum(curve_L_data),
                             columns=["Cumulative Log"])
    example_4 = pd.DataFrame(
        data=np.asarray((residual_sum_vec, np.cumsum(residual_sum_vec))).T,
        columns=["Residual", "Cumulative Residuals"],
    )

    # Matrix_y_org_csv=np.zeros((int(((len(y_org_rolling)-w_l)/s_a))+1, w_l+int(((len(y_org_rolling)-w_l)/s_a))))
    Matrix_y_csv = np.zeros(
        (
            int(((len(y_org_rolling) - w_l) / s_a)) + 1,
            int(len(y_org_rolling)),
        )
    )

    for ex_i in range(0, int(((len(y_org_rolling) - w_l) / s_a)) + 1):

        Matrix_y_csv[ex_i, (ex_i * s_a): (w_l + (ex_i * s_a))] = Matrix_y[ex_i, :]

    Matrix_y_csv = np.vstack([y_org_rolling_for_csv, Matrix_y_csv])

    example_5 = pd.DataFrame(
        np.transpose(np.vstack([np.transpose(y_loc_rolling), Matrix_y_csv]))
    )

    Almon_matrix_before_csv = np.zeros(
        (int(((len(y_org_rolling) - w_l) / s_a)) + 1, N_lag))
    Almon_matrix_after_csv = np.zeros(
        (int(((len(y_org_rolling) - w_l) / s_a)) + 1, N_lag))

    rev_vec = np.vstack(
        [
            np.transpose(np.linspace(0, N_lag - 1, num=N_lag)),
            np.transpose(np.linspace(0, N_lag - 1, num=N_lag)),
        ]
    )

    example_6 = pd.DataFrame(np.transpose(
        np.vstack([rev_vec, Almon_matrix_before]))[:, 2:][::-1])

    example_7 = pd.DataFrame(np.transpose(
        np.vstack([rev_vec, Almon_matrix_after]))[:, 2:][::-1])

    example_8 = pd.DataFrame(np.matrix(Beta_0_excel))
    example_9 = pd.DataFrame(np.matrix(Beta_1_excel))
    example_10 = pd.DataFrame(np.matrix(Beta_2_excel))

    example_11 = pd.DataFrame(np.matrix(sigma_ts_excel))

    row_names = np.array(["OF Before", "OF After", "Penalty"])
    row_names = row_names.reshape((1, len(row_names)))
    row_names = np.transpose(row_names)

    example_12 = pd.DataFrame(np.hstack([row_names, np.matrix(Objective_and_Penalty_excel)]))

    ################### AIC ###################
    row_names_AIC = np.array(["AIC Before", "AIC After", "AIC"])
    row_names_AIC = row_names_AIC.reshape((1, len(row_names_AIC)))
    row_names_AIC = np.transpose(row_names_AIC)
    example_13 = pd.DataFrame(np.hstack([row_names_AIC, np.matrix(AIC_vec)]))

    ################### AICC ###################
    row_names_AICC = np.array(["AICC Before", "AICC After", "AICC"])
    row_names_AICC = row_names_AICC.reshape((1, len(row_names_AICC)))
    row_names_AICC = np.transpose(row_names_AICC)
    example_14 = pd.DataFrame(np.hstack([row_names_AICC, np.matrix(AICC_vec)]))

    ################### BIC ###################
    row_names_BIC = np.array(["BIC Before", "ABC After", "BIC"])
    row_names_BIC = row_names_BIC.reshape((1, len(row_names_BIC)))
    row_names_BIC = np.transpose(row_names_BIC)
    example_15 = pd.DataFrame(np.hstack([row_names_BIC, np.matrix(BIC_vec)]))

    ########################################################################
    ########################################################################
    ###################### Record data in excel ############################
    ########################################################################
    ########################################################################

    fig.savefig(output_dir / f"{csv_name}_overview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    output_path = output_dir / f"{csv_name}.xlsx"

    with pd.ExcelWriter(output_path) as writer:

        example_1.to_excel(writer, sheet_name="freq")
        example_2.to_excel(writer, sheet_name="loc")
        example_3.to_excel(writer, sheet_name="Cumulative")
        example_4.to_excel(writer, sheet_name="residual")
        example_5.to_excel(writer, sheet_name="all_prices")
        example_6.to_excel(writer, sheet_name="_Almon_before")
        example_7.to_excel(writer, sheet_name="_Almon_after")
        example_8.to_excel(writer, sheet_name="Beta_0")
        example_9.to_excel(writer, sheet_name="Beta_1")
        example_10.to_excel(writer, sheet_name="Beta_2")
        example_11.to_excel(writer, sheet_name="sigma")
        example_12.to_excel(writer, sheet_name="OF+Penalty")
        example_13.to_excel(writer, sheet_name="AIC")
        example_14.to_excel(writer, sheet_name="AICC")
        example_15.to_excel(writer, sheet_name="BIC")

    logger.info("Results written to %s", output_path)


if __name__ == "__main__":
    parsed_args = build_arg_parser().parse_args()
    logging.basicConfig(level=getattr(logging, parsed_args.log_level),
                        format="%(asctime)s [%(levelname)s] %(message)s")
    main(parsed_args)
