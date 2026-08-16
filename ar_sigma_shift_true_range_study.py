"""
AR(1) rolling-window change-in-sigma sensitivity study (real data, True Range quantiles)
============================================================================================

A sibling of `ar_alpha_shift_quantile_study.py` ("Test 6") and
`ar_beta_shift_study.py` ("Test 7"), applying the same overall design to
**sigma** (the innovation standard deviation) instead of alpha or beta --
combining Test 6's "derive the Delta grid from the data itself" approach
with Test 4's sigma-shift scoring mechanism.

Model (per window)
-------------------
    y[t] = alpha + beta * y[t-1] + e[t]

fit via OLS, exactly as in Tests 5-7. When scoring a candidate change
point, the after-regime's fitted **mean function is left untouched** --
`alpha` and `beta` both stay at the before-regime's OLS-fitted values.
Only the **assumed after-regime standard deviation** used by the
objective function's log-likelihood scoring differs, by a fixed Delta:

    after-regime alpha = before-regime alpha (OLS-fitted), unchanged
    after-regime beta  = before-regime beta  (OLS-fitted), unchanged
    v[1] (assumed after-regime std, used only in OF() scoring) = v[0] + Delta

This mirrors Test 4's sigma-shift mechanism exactly (see its docstring
for why sigma is handled this way, rather than folded into the fitted
mean function like Tests 6/7's alpha/beta shifts).

**The swept `Delta` values are derived from the data's own realized
volatility**: a **True Range (TR)** indicator -- the largest of
(high-low), |high-previous_close|, and |low-previous_close| -- is
computed from the response series' high/low/close returns, averaged over
a rolling 4-observation window, and specific percentiles of that
TR-based volatility estimate (default: Q5, Q10, ..., Q95) become the
swept Delta grid. This grounds the assumed volatility shift in the
data's own historical range-based volatility, rather than an arbitrary
grid (contrast with Test 7's fixed-offset beta grid) or a synthetic
simulation (contrast with Test 4).

For each Delta value, the **full rolling-window scan of the real data**
is re-run (same real data every time -- only the assumed after-regime
sigma used in scoring differs), and results go to a separate workbook per
quantile. As with Tests 6 and 7, this is a sensitivity/robustness check
on real data, not a detection-power study on synthetic data with a known
injected break.

Usage
-----
    python ar_sigma_shift_true_range_study.py \\
        --data-dir ./data \\
        --response-file "NYMEX_DL_CL1!, 1W.csv" \\
        --output-dir ./outputs

Run with `--help` to see all tunable parameters, including `--quantiles`
to change the swept percentile grid and `--tr-window` for the True Range
averaging window.

Input data format
------------------
A single CSV file inside `--data-dir`, given by `--response-file`, with
`close`, `high`, `low`, and `time` columns. The script computes simple
returns from `close`/`high`/`low` internally, so raw price/level data
should be supplied, not pre-computed returns. Note this script needs
`high` and `low` columns in addition to what Tests 5-7 require (`close`
and `time` only) -- make sure your response CSV includes them.

Notes on provenance
--------------------
This is a cleaned-up version of original research code ("Test 8" in this
repository, referred to in the source as "change_sigma"). The
optimization routine and statistical logic are unchanged. One
simplification was made: the original script wrote an intermediate
high/low/close table to a CSV file next to your input data and
immediately read it back in with pandas to compute the True Range
indicator. That write-then-read round trip has been replaced with an
equivalent in-memory computation -- the resulting numbers are identical;
only the unnecessary disk I/O (and the stray `*_range_vol.csv` file it
left behind) has been removed. Other changes made for publishing on
GitHub match Tests 6 and 7: removing duplicated imports, replacing
hardcoded local file paths and the hardcoded percentile list with CLI
arguments, replacing `print()` with `logging`, and saving the per-Delta
overview plot to disk (previously built but never shown or saved). See
README.md for further detail and the same category of known limitations
documented for the other rolling-window scripts.
"""

import argparse
import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

logger = logging.getLogger("ar_sigma_shift_true_range_study")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Real-data sensitivity study: how does the Cross-Entropy AR(1) "
            "rolling-window change-point search's scoring behave when the "
            "after-regime innovation standard deviation ('sigma') is assumed "
            "to shift, sized to percentiles of a True-Range-based realized "
            "volatility estimate of the data itself?"
        ),
    )
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory containing the response CSV file.")
    parser.add_argument("--response-file", type=str, default="NYMEX_DL_CL1!, 1W.csv",
                        help="Filename (including extension) of the response series CSV, with "
                        "'close', 'high', 'low', and 'time' columns.")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"),
                        help="Directory to write one results workbook per quantile to.")
    parser.add_argument("--run-prefix", type=str, default="AR_sigma_shift_",
                        help="Prefix for output filenames; the quantile label (e.g. 'Q5') is appended.")
    parser.add_argument("--legend", type=str, default="NYMEX_DL_CL1",
                        help="Label used for the response series in the overview plot.")

    # The swept parameter
    parser.add_argument("--quantiles", type=float, nargs="+",
                        default=[5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95],
                        help="Percentiles of the True-Range-based realized-volatility estimate to use "
                        "as the assumed after-regime sigma shift (Delta).")
    parser.add_argument("--tr-window", type=int, default=4,
                        help="Rolling window length (in observations) used to average the True Range "
                        "indicator into a realized-volatility estimate.")

    parser.add_argument("--window-length", type=int, default=200,
                        help="Rolling window length, in observations.")
    parser.add_argument("--slide-amount", type=int, default=10,
                        help="Number of observations the window advances each step.")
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
    """Run the quantile sweep: re-scan the real data once per assumed sigma Delta."""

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
    w_l = args.window_length     # Rolling window length (in observations)
    s_a = args.slide_amount      # Number of observations the window slides each step

    legend = args.legend

    data_dir = args.data_dir
    response_file = args.response_file

    # Date_line = np.linspace(0, len(y_loc_rolling), (int(len(y_loc_rolling) / 12)))

    # Date_line = np.round(Date_line)

    # y_loc_rolling_date = y_loc_rolling.to_numpy()

    # print(y_loc_rolling[0 : (int(len(y_loc_rolling) / 12)) : len(y_loc_rolling)])

    # y_loc_rolling_date = np.reshape(y_loc_rolling_date, len(y_loc_rolling_date))
    # print(y_loc_rolling_date[Date_line[:]])
    # print((y_loc_rolling_date[Date_line[:]))

    #################################################################
    ### Derive the swept Delta grid from a True Range (TR) based  ###
    ### realized-volatility estimate of the response series       ###
    #################################################################
    y_org_rolling_high = pd.read_csv(data_dir / response_file, usecols=["high"])
    y_org_rolling_high = y_org_rolling_high.to_numpy()
    y_org_rolling_high = np.reshape(y_org_rolling_high, len(y_org_rolling_high))
    y_org_rolling_high = np.diff(y_org_rolling_high) / y_org_rolling_high[:-1]  # Return of data
    y_rolling_high = y_org_rolling_high
    y_rolling_high = (y_rolling_high - np.mean(y_rolling_high)) / np.std(y_rolling_high)  # Prewhitening y

    y_org_rolling_low = pd.read_csv(data_dir / response_file, usecols=["low"])
    y_org_rolling_low = y_org_rolling_low.to_numpy()
    y_org_rolling_low = np.reshape(y_org_rolling_low, len(y_org_rolling_low))
    y_org_rolling_low = np.diff(y_org_rolling_low) / y_org_rolling_low[:-1]  # Return of data
    y_rolling_low = y_org_rolling_low
    y_rolling_low = (y_rolling_low - np.mean(y_rolling_low)) / np.std(y_rolling_low)  # Prewhitening y

    y_org_rolling_close = pd.read_csv(data_dir / response_file, usecols=["close"])
    y_org_rolling_close = y_org_rolling_close.to_numpy()
    y_org_rolling_close = np.reshape(y_org_rolling_close, len(y_org_rolling_close))
    y_org_rolling_close = np.diff(y_org_rolling_close) / y_org_rolling_close[:-1]  # Return of data
    y_rolling_close = y_org_rolling_close
    y_rolling_close = (y_rolling_close - np.mean(y_rolling_close)) / np.std(y_rolling_close)  # Prewhitening y

    # True Range (TR): the largest of (high-low), |high-prev_close|, |low-prev_close|,
    # computed here on the standardized returns rather than raw prices. The original
    # script wrote this intermediate high/low/close table to a CSV and immediately
    # read it back in to compute TR with pandas; that round-trip has been replaced
    # with an equivalent in-memory computation -- the resulting numbers are identical,
    # only the unnecessary disk I/O (writing a "*_range_vol.csv" file next to your
    # input data) has been removed.
    high_low_close = pd.DataFrame(
        np.transpose(np.stack((y_rolling_high, y_rolling_low, y_rolling_close), axis=0)),
        columns=["high", "low", "close"],
    )

    df = high_low_close
    df["TR"] = df[["high", "low", "close"]].apply(lambda x: max(x) - min(x), axis=1)
    df["TR"] = df[["high", "close"]].apply(lambda x: abs(x[0] - x[1]), axis=1).combine(df["TR"], max)
    df["TR"] = df[["low", "close"]].apply(lambda x: abs(x[0] - x[1]), axis=1).combine(df["TR"], max)

    # Calculate the range-based volatility estimator over a rolling 4-observation window
    rolling_tr = df["TR"].rolling(window=args.tr_window).mean()
    rolling_tr = rolling_tr.dropna()  # Remove NaN values

    # The parameter being swept in this experiment: an assumed shift in the
    # innovation standard deviation ("sigma") used by the objective function's
    # scoring (see OF(), below) -- sized to specific percentiles of a True-Range-
    # based realized-volatility estimate of the response series itself, rather
    # than an arbitrary grid. This mirrors Test 4's sigma-shift design (the fitted
    # mean function is untouched by Delta; only the assumed after-regime std used
    # for scoring differs) but anchors the Delta grid in the data's own realized
    # volatility instead of a synthetic simulation.
    quantiles = args.quantiles
    Delta_change_vec = [np.percentile(rolling_tr, q) for q in quantiles]
    Delta_change_vec_excel = [f"Q{q:g}" for q in quantiles]

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    run_prefix = args.run_prefix

    for delta_index_excel, delta_index in enumerate(Delta_change_vec):

        w_counter = 1

        #################################################
        ### Initial values for generating time series ###
        #################################################

        # x_rolling = pd.read_csv(path_1 + "EWMA.csv", usecols=["column1"])
        # x_rolling = pd.read_csv(path_1 + "Garman-Klass.csv", usecols=["column1"])
        # x_rolling = pd.read_csv(path + Covariate, usecols=["close"])
        y_org_rolling = pd.read_csv(data_dir / response_file, usecols=["close"])
        y_loc_rolling = pd.read_csv(data_dir / response_file, usecols=["time"])

        p = 1  # Order of autoregressive model
        start_lag = p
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

        AIC_vec = np.zeros((N+2, int(((len(y_org_rolling) - w_l) / s_a)) + 1))
        AICC_vec = np.zeros((N+2, int(((len(y_org_rolling) - w_l) / s_a)) + 1))
        BIC_vec = np.zeros((N+2, int(((len(y_org_rolling) - w_l) / s_a)) + 1))

        ############# Record parameters in excel ################

        Objective_and_Penalty_excel = np.zeros((N+2, int(((len(y_org_rolling) - w_l) / s_a)) + 1))

        alpha_excel = np.zeros((N+1, int(((len(y_org_rolling) - w_l) / s_a)) + 1))
        beta_excel = np.zeros((N+1, int(((len(y_org_rolling) - w_l) / s_a)) + 1))
        sigma_ts_excel = np.zeros(
            (N+1, int(((len(y_org_rolling) - w_l) / s_a)) + 1))

        # x = pd.read_csv(path + "TVC_DXY, 1D.csv", usecols=["close"])
        # y_org = pd.read_csv(path + "NYMEX_DL_CL1!, 1M.csv", usecols=["close"])
        y_loc_rolling = y_loc_rolling[0:-1].to_numpy()
        y_org_rolling = y_org_rolling.to_numpy()
        y_org_rolling = np.reshape(y_org_rolling, len(y_org_rolling))

        y_org_rolling = np.diff(y_org_rolling) / \
            y_org_rolling[: -1]  # Return of data

        y_org_rolling_for_csv = (y_org_rolling - np.mean(y_org_rolling)) / np.std(
            y_org_rolling
        )  # Prewhitening y

        # x_rolling = x_rolling.to_numpy()
        # x_rolling = np.reshape(x_rolling, len(x_rolling))
        y_plot_rolling = y_org_rolling
        y_rolling = y_org_rolling

        y_loc_rolling_freq = np.reshape(y_loc_rolling, len(y_loc_rolling))

        y_rolling = (y_rolling - np.mean(y_rolling)) / \
            np.std(y_rolling)  # Prewhitening y

        y_for_plot = (y_org_rolling - np.mean(y_org_rolling)) / np.std(
            y_org_rolling
        )  # Prewhitening y

        Matrix_y = np.zeros((int(((len(y_org_rolling) - w_l) / s_a)) + 1, w_l))

        while w_l + ((w_counter - 1) * s_a) <= len(y_org_rolling):

            M_alarm = np.zeros((N))
            # x = (x - np.mean(x)) / np.std(x)  # Prewhitening x
            mu = np.zeros((N))
            y = np.zeros((w_l + ((w_counter - 1) * s_a)) - ((w_counter - 1) * s_a))

            y = y_rolling[((w_counter - 1) * s_a): (w_l + ((w_counter - 1) * s_a))]

            y_org = np.zeros((w_l + ((w_counter - 1) * s_a)) -
                             ((w_counter - 1) * s_a))

            y_org = y_rolling[((w_counter - 1) * s_a): (w_l + ((w_counter - 1) * s_a))]

            # y = (y - np.mean(y)) / np.std(y)  # Prewhitening y
            # y_org = (y_org - np.mean(y_org)) / np.std(y_org)

            T = len(y)  # Length of the time series process
            N = 1  # The number of the change points

            # start_lag = np.math.trunc(N_lag / k_lag) + 1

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
            # p = 1  # Order of autoregressive model

            ## Starting point ##
            init_mu = np.array([T / 2])
            # init_sigma2 = np.array([(T / (2 * 1.96))]) ** 2
            init_sigma2 = np.array([(T / 6)]) ** 2

            ##########################################
            ###### VR, Box-Pierce and Ljung-Box ######
            ##########################################

            VR_cl = 0.05  # Variance ratio test confidence level
            VR_counter = 0  # Variance ratio test counter

            lags_BPT_step = 5  # Steps between lags
            lags_BPT_min = 5  # Min number of lags
            lags_BPT_max = 30  # Max number of lags
            lags_BPT = np.arange(lags_BPT_min, lags_BPT_max,
                                 lags_BPT_step, dtype=int)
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

                penalty1 = ((1.5 * N * np.log(T))) + \
                    (0.5 * sum(np.log(taudif)))  # mBIC penalty

                # penalty1 = beta * N * np.log(T)  # ShrinkageIC penalty

                v = np.zeros((N+1))

                for j1 in range(0, N + 1):

                    v[0] = np.std(
                        y_org[(int(tauful[0])): (int(tauful[1]))]
                        - y[(int(tauful[0])): (int(tauful[1]))]
                    )
                    v[1] = v[0] + delta_index

                    LLog[j1] = log_lh(
                        len(y[(int(tauful[j1 + j1])): (int(tauful[j1 + j1 + 1]))]),
                        p,
                        v[j1],
                        y_org[(int(tauful[j1 + j1])): (int(tauful[j1 + j1 + 1]))],
                        y[(int(tauful[j1 + j1])): (int(tauful[j1 + j1 + 1]))],
                    )

                return -sum(LLog)+penalty1

            ### Cross-Entropy Algorithm ###
            # start_time = time.time()

            ## Step1: Set initial values of mean and variance for one change point ##
            mu = init_mu
            sigma2 = init_sigma2
            norm_error_0 = (
                np.linalg.norm(np.array([mu[0]]) -
                               np.array([sigma2[0]]), ord=2) ** 2
            )  # initial point for norm

            ### Step 2 ###
            # while np.max(sigma2) > epsilon:
            res_par0_bef = []
            res_par1_bef = []
            res_par0_aft = []
            res_par1_aft = []
            counter_loop = 0

            y__change = y[0: T + 1]
            y__after = [0]

            y__change_past = y__change[start_lag:-1]
            y__change_future = y__change[(start_lag + 1):]

            y__change_future = np.reshape(
                y__change_future, (len(y__change_future), 1))
            y__change_past_reshape = np.hstack(
                (np.reshape(y__change_past, (len(y__change_past), 1)))
            )
            y__change_past_reshape = sm.add_constant(y__change_past_reshape)

            ### Fit and summary ###
            model_ = sm.OLS(y__change_future, y__change_past_reshape)
            results_ = model_.fit()

            y_fitted_ = np.dot(
                y__change_past_reshape,
                (np.reshape(results_.params, (len(results_.params), 1))),
            )

            y_fitted_new = np.hstack(
                (
                    np.reshape(y[0: start_lag + 1], -1),
                    np.reshape(y_fitted_, -1),
                )
            )

            OF0 = -log_lh(
                len(y_fitted_new),
                p,
                np.std(y_org - y_fitted_new),
                y_org,
                y_fitted_new,
            ) + ((1.5 * N * np.log(w_l)))

            # while (norm_error > epsilon) and (residual_sum > res_error):
            while norm_error_0 > epsilon:

                int1 = 0
                # int2 = 0

                for i4 in range(0, N):
                    myclip_a = 5
                    myclip_b = T - 5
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

                    std_bef_aft = np.zeros((N + 1))
                    mean_ts = np.zeros((N + 1))

                    y = np.zeros((len(y_org)))
                    y = y_org

                    y_before_change = y[0: int(c[i5]) + 1]

                    y_before_change_past = y_before_change[start_lag:-1]
                    y_before_change_future = y_before_change[(start_lag + 1):]

                    y_before_change_future = np.reshape(
                        y_before_change_future, (len(y_before_change_future), 1)
                    )
                    y_before_change_past_reshape = np.hstack(
                        (np.reshape(y_before_change_past, (len(y_before_change_past), 1)))
                    )
                    y_before_change_past_reshape = sm.add_constant(
                        y_before_change_past_reshape)

                    ### Fit and summary ###
                    model_before = sm.OLS(
                        y_before_change_future, y_before_change_past_reshape)
                    results_before = model_before.fit()

                    y_fitted_before = np.dot(
                        y_before_change_past_reshape,
                        (np.reshape(results_before.params,
                         (len(results_before.params), 1))),
                    )

                    y_fitted_before_new = np.hstack(
                        (
                            np.reshape(y_org[0: start_lag + 1], -1),
                            np.reshape(y_fitted_before, -1),
                        )
                    )

                    std_bef_aft[0] = np.std(
                        y_org[0: int(c[i5]) + 1] - y_fitted_before_new)

                    mean_ts[0] = results_before.params[0]

                    ### After ###

                    y_after_change = y[int(c[i5]) + 1:]

                    y_after_change_past = y_after_change[start_lag:-1]
                    y_after_change_future = y_after_change[(start_lag + 1):]

                    y_after_change_future = np.reshape(
                        y_after_change_future, (len(y_after_change_future), 1)
                    )
                    y_after_change_past_reshape = np.hstack(
                        (np.reshape(y_after_change_past, (len(y_after_change_past), 1)))
                    )
                    y_after_change_past_reshape = sm.add_constant(
                        y_after_change_past_reshape)
                    ### Fit and summary ###
                    # model_after = sm.OLS(y_after_change_future, y_after_change_past_reshape)
                    # results_after = model_after.fit()
                    results_after = np.array(
                        [results_before.params[0], results_before.params[1]]
                    )

                    # eps_after = np.random.normal(0.0, sigma_ts[1], len(x_after_change_past))
                    # eps_after = np.reshape(eps_after, (len(x_after_change_past), 1))
                    # x_fitted_after = np.zeros(T - int(np.round(mu)))

                    # x_fitted_after[0] = results_after.params[0] / (1 - results_after.params[1])

                    y_fitted_after = np.dot(
                        y_after_change_past_reshape,
                        (np.reshape(results_after, (len(results_after), 1))),
                    )

                    y_fitted_after_new = np.hstack(
                        (
                            np.reshape(y_org[int(c[i5]) + start_lag + 1], -1),
                            np.reshape(y_fitted_after, -1),
                        )
                    )

                    # std_bef_aft[1] = np.std(y_org[int(c[i5] + 1) : -1] - y_fitted_after_new)

                    # mean_ts[1] = results_after.params[0]

                    y = np.hstack(
                        (
                            np.reshape(y[0: start_lag + 1], -1),
                            np.reshape(y_fitted_before, -1),
                            np.reshape(
                                y[int(c[i5]) + 1: (int(c[i5] + 1) + start_lag + 1)],
                                -1,
                            ),
                            np.reshape(y_fitted_after, -1),
                        )
                    )

                    OFF[i5] = OF(N, c[i5], p, T)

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
            # mean_ts0 = sum(y) / len(y)
            # LLog0 = log_lh(
            #    len(y),
            #    p,
            #    np.std(y - mean_ts0),
            #    y,
            #    mean_ts0,
            # )
            # OF0 = -(LLog0) + (0.5 * np.log(T))
            # OF0 = -(LLog0)

            CLD_date = 0

            #    CLD_date = OF0
            # else:
            #    CLD_date = OF(N, mu, p, T)

            # curve_L_data.append(CLD_date)

            if (mu[0] > start_lag + p + 1) and (
                mu[0] < T - (start_lag + p + 1)
            ):
                M_alarm = np.array([1])
                ###################################################
                ######## Fitting the AR(1) model to data ##########
                ###################################################
                y = y_rolling[((w_counter - 1) * s_a): (w_l + ((w_counter - 1) * s_a))]
                ### Before ###
                y_before_change = y[0: int(mu) + 1]

                y_before_change_past = y_before_change[start_lag:-1]
                y_before_change_future = y_before_change[(start_lag + 1):]

                y_before_change_future = np.reshape(
                    y_before_change_future, (len(y_before_change_future), 1)
                )
                y_before_change_past_reshape = np.hstack(
                    (np.reshape(y_before_change_past, (len(y_before_change_past), 1)))
                )
                y_before_change_past_reshape = sm.add_constant(
                    y_before_change_past_reshape)

                ### Fit and summary ###
                model_before = sm.OLS(y_before_change_future,
                                      y_before_change_past_reshape)
                results_before = model_before.fit()

                # eps_before = np.random.normal(0.0, sigma_ts[0], len(y_before_change_past))
                # eps_before = np.reshape(eps_before, (len(y_before_change_past), 1))
                # x_fitted_before = np.zeros(int(np.round(mu)) + 1)
                # x_fitted_before = np.zeros(int(np.round(mu)))

                # x_fitted_before[0] = results_before.params[0] / (
                #    1 - results_before.params[1]
                # )

                # print(results_before.params[0]*np.ones(len(y_before_change_past)))
                # print(results_before.params[1]*y_before_change_past)

                y_fitted_before = (
                    results_before.params[0] * np.ones(len(y_before_change_past))
                    + results_before.params[1] * y_before_change_past
                )

                ### After ###

                y_after_change = y[int(mu) + 1:]

                y_after_change_past = y_after_change[start_lag:-1]
                y_after_change_future = y_after_change[(start_lag + 1):]

                y_after_change_future = np.reshape(
                    y_after_change_future, (len(y_after_change_future), 1)
                )
                y_after_change_past_reshape = np.hstack(
                    (np.reshape(y_after_change_past, (len(y_after_change_past), 1)))
                )
                y_after_change_past_reshape = sm.add_constant(
                    y_after_change_past_reshape)
                ### Fit and summary ###
                # model_after = sm.OLS(y_after_change_future, y_after_change_past_reshape)
                # results_after = model_after.fit()
                results_after = np.array(
                    [results_before.params[0],
                        results_before.params[1]]
                )
                # eps_after = np.random.normal(0.0, sigma_ts[1], len(y_after_change_past))
                # eps_after = np.reshape(eps_after, (len(y_after_change_past), 1))
                # x_fitted_after = np.zeros(T - int(np.round(mu)))

                # x_fitted_after[0] = results_after.params[0] / (1 - results_after.params[1])

                y_fitted_after = (
                    results_after[0] * np.ones(len(y_after_change_past))
                    + results_after[1] * y_after_change_past
                )

                y = np.hstack(
                    (
                        np.reshape(y[0: start_lag + 1], -1),
                        np.reshape(y_fitted_before, -1),
                        np.reshape(
                            y[int(mu) + 1: (int(mu + 1) + start_lag + 1)],
                            -1,
                        ),
                        np.reshape(y_fitted_after, -1),
                    )
                )

                ###################################################
                ######## Fitting the AR(1) model to data ##########
                ###################################################

            counter_loop = counter_loop + 1

            # print("Importance sampling:", s)
            # pause()
            # print("variance:", sigma2)
            # print("mu:", mu)
            # pause()

            # residual = y - y_org  # residual

            if OF(N, int(mu), p, T) > OF0:

                Objective_and_Penalty_excel[0, w_counter-1] = OF0-(1.5 * N * np.log(w_l))
                Objective_and_Penalty_excel[1, w_counter-1] = 0
                Objective_and_Penalty_excel[2, w_counter-1] = 1.5 * N * np.log(w_l)

                ############# AIC ################

                K_AIC_Val = 2   # The number of parameters in AIC

                AIC_vec[0, w_counter-1] = (2*K_AIC_Val)-(2*(-OF0+(1.5 * N * np.log(w_l))))
                AIC_vec[1, w_counter-1] = 0
                AIC_vec[2, w_counter-1] = AIC_vec[0, w_counter-1]+AIC_vec[1, w_counter-1]

                ############# AICC ################

                AICC_vec[0, w_counter-1] = AIC_vec[0, w_counter-1] + \
                    ((2*K_AIC_Val*(K_AIC_Val+1))/(w_l-K_AIC_Val-1))
                AICC_vec[1, w_counter-1] = 0
                AICC_vec[2, w_counter-1] = AICC_vec[0, w_counter-1]+AICC_vec[1, w_counter-1]

                ############# BIC ################

                BIC_vec[0, w_counter-1] = (K_AIC_Val*(np.log(w_l)))-(2*(-OF0+(1.5 * N * np.log(w_l))))
                BIC_vec[1, w_counter-1] = 0
                BIC_vec[2, w_counter-1] = BIC_vec[0, w_counter-1]+BIC_vec[1, w_counter-1]

                mu = np.array([-1])
                residual_sum = (1 / w_l) * (sum((y_fitted_new - y_org) ** 2))
                Matrix_y[w_counter - 1, :] = np.transpose(y_fitted_new)

                ### Plot time series ###
                time = np.arange(0, T)
                plt.plot(time, y_org, label=r"data")
                plt.plot(time, y_fitted_new, label=r"Fitted model", color="orange")
                leg = plt.legend(prop={"size": 8})
                for legobj in leg.legendHandles:
                    legobj.set_linewidth(2.0)
                plt.xlim([0, T])
                plt.xlabel("Time")
                plt.ylabel("Time Series")
                # plt.show()
                plt.close()  # figure is not saved per-window; free memory before next iteration

                ####### Record parameters of the model if there is no change #####

                alpha_excel[0, w_counter-1] = results_.params[0]
                beta_excel[0, w_counter-1] = results_.params[1]
                sigma_ts_excel[0, w_counter-1] = np.std(y_fitted_new-y_org)

                alpha_excel[1, w_counter-1] = results_.params[0]
                beta_excel[1, w_counter-1] = results_.params[1]
                sigma_ts_excel[1, w_counter-1] = np.std(y_fitted_new-y_org)

            else:

                tauful_csv = np.hstack([0, int(mu) + 1, int(mu) + 1, T])

                tau1_csv = np.hstack([int(mu), T])
                tau0_csv = np.hstack([0, int(mu)])
                taudif_csv = np.array(tau1_csv - tau0_csv)

                penalty1_csv = ((1.5 * N * np.log(T))) + \
                    (0.5 * sum(np.log(taudif_csv)))  # mBIC penalty

                Objective_and_Penalty_excel[0, w_counter-1] = -LLog[0]
                Objective_and_Penalty_excel[1, w_counter-1] = -LLog[1]
                Objective_and_Penalty_excel[2, w_counter-1] = penalty1_csv

                ############# AIC ################

                K_AIC_Val = 2   # The number of parameters in AIC

                AIC_vec[0, w_counter-1] = (2*K_AIC_Val)-(2*(LLog[0]))
                AIC_vec[1, w_counter-1] = (2*K_AIC_Val)-(2*(LLog[1]))
                AIC_vec[2, w_counter-1] = AIC_vec[0, w_counter-1]+AIC_vec[1, w_counter-1]

                ############# AICC ################

                AICC_vec[0, w_counter-1] = AIC_vec[0, w_counter-1] + \
                    ((2*K_AIC_Val*(K_AIC_Val+1))/(w_l-K_AIC_Val-1))
                AICC_vec[1, w_counter-1] = AIC_vec[1, w_counter-1] + \
                    ((2*K_AIC_Val*(K_AIC_Val+1))/(w_l-K_AIC_Val-1))
                AICC_vec[2, w_counter-1] = AICC_vec[0, w_counter-1]+AICC_vec[1, w_counter-1]

                ############# BIC ################

                BIC_vec[0, w_counter-1] = (K_AIC_Val*(np.log(w_l)))-(2*(LLog[0]))
                BIC_vec[1, w_counter-1] = (K_AIC_Val*(np.log(w_l)))-(2*(LLog[1]))
                BIC_vec[2, w_counter-1] = BIC_vec[0, w_counter-1]+BIC_vec[1, w_counter-1]

                residual_sum = (1 / w_l) * (sum((y - y_org) ** 2))
                Matrix_y[w_counter - 1, :] = np.transpose(y)

                ### Plot time series ###
                time = np.arange(0, T)
                plt.plot(time, y_org, label=r"data")
                plt.plot(time, y, label=r"Fitted model", color="orange")
                leg = plt.legend(prop={"size": 8})
                for legobj in leg.legendHandles:
                    legobj.set_linewidth(2.0)
                plt.xlim([0, T])
                plt.xlabel("Time")
                plt.ylabel("Time Series")
                # plt.show()
                plt.close()  # figure is not saved per-window; free memory before next iteration

                ####### Record parameters of the model if there is a change #####

                alpha_excel[0, w_counter-1] = results_before.params[0]
                beta_excel[0, w_counter-1] = results_before.params[1]
                sigma_ts_excel[0, w_counter-1] = np.std(np.hstack(
                    (
                        np.reshape(y[0: start_lag + 1], -1),
                        np.reshape(y_fitted_before, -1)))-y_org[0: int(mu) + 1])

                alpha_excel[1, w_counter-1] = results_after[0]
                beta_excel[1, w_counter-1] = results_after[1]
                sigma_ts_excel[1, w_counter-1] = sigma_ts_excel[0, w_counter-1]+delta_index

            residual_sum_vec.append(residual_sum)

            Mu.append(math.ceil(mu))

            # print("Signal to noise ratio is:", signaltonoise(x, axis=0, ddof=0))

            # residual_sum = sum(abs(y - y_org))

            # eps = np.random.normal(0.0, sigma_ts[0], int((T)))

            # TSNR_ind_bef = 10 * np.log(
            #   np.sum((y_bef - np.mean(y_bef)) ** 2) / (np.sum(eps[0 : len(y_bef)] ** 2))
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

        ax.plot(np.arange(0, len(y_for_plot)),
                y_for_plot, linewidth=1, label=legend)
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

        unique, counts = np.unique(
            y_loc_rolling_freq[P_Mu_int], return_counts=True)

        freq = np.asarray((unique, counts)).T

        logger.info("Frequency of detected changes:\n%s", freq)

        csv_name = f"{run_prefix}{Delta_change_vec_excel[delta_index_excel]}"

        example_1 = pd.DataFrame(data=freq, columns=["Change Time", "Location"])
        example_2 = pd.DataFrame(data=P_Mu_int, columns=["Locations"])
        example_3 = pd.DataFrame(data=np.cumsum(
            curve_L_data), columns=["Cumulative Log"])
        example_4 = pd.DataFrame(
            data=np.asarray((residual_sum_vec, np.cumsum(residual_sum_vec))).T,
            columns=["Residual", "Cumulative Residuals"],
        )

        Matrix_y_csv = np.zeros(
            (
                int(((len(y_org_rolling) - w_l) / s_a)) + 1,
                int(len(y_org_rolling)),
            )
        )

        for ex_i in range(0, int(((len(y_org_rolling) - w_l) / s_a)) + 1):

            Matrix_y_csv[ex_i, (ex_i * s_a): (w_l + (ex_i * s_a))
                         ] = Matrix_y[ex_i, :]

        Matrix_y_csv = np.vstack([y_org_rolling_for_csv, Matrix_y_csv])

        example_5 = pd.DataFrame(
            data=np.transpose(
                np.vstack([np.transpose(y_loc_rolling), Matrix_y_csv]))
        )

        # Record the parameters of the model
        # alpha_excel=np.transpose(np.matrix(alpha_excel))
        # beta_excel=np.transpose(np.matrix(beta_excel))
        # sigma_ts_excel=np.transpose(np.matrix(sigma_ts_excel))

        # Parameter_Matrix=np.hstack([alpha_excel, beta_excel,sigma_ts_excel])

        # pd.DataFrame(data=Parameter_Matrix, columns=["alpha","beta","sigma"]).to_csv(
        #    path + csv_name + "_params.csv", sep=",", encoding="utf-8"
        # )

        example_6 = pd.DataFrame(np.matrix(alpha_excel))
        example_7 = pd.DataFrame(np.matrix(beta_excel))
        example_8 = pd.DataFrame(np.matrix(sigma_ts_excel))

        row_names = np.array(["OF Before", "OF After", "Penalty"])
        row_names = row_names.reshape((1, len(row_names)))
        row_names = np.transpose(row_names)

        example_11 = pd.DataFrame(np.hstack([row_names, np.matrix(Objective_and_Penalty_excel)]))

        ################### AIC ###################
        row_names_AIC = np.array(["AIC Before", "AIC After", "AIC"])
        row_names_AIC = row_names_AIC.reshape((1, len(row_names_AIC)))
        row_names_AIC = np.transpose(row_names_AIC)
        example_12 = pd.DataFrame(np.hstack([row_names_AIC, np.matrix(AIC_vec)]))

        ################### AICC ###################
        row_names_AICC = np.array(["AICC Before", "AICC After", "AICC"])
        row_names_AICC = row_names_AICC.reshape((1, len(row_names_AICC)))
        row_names_AICC = np.transpose(row_names_AICC)
        example_13 = pd.DataFrame(np.hstack([row_names_AICC, np.matrix(AICC_vec)]))

        ################### BIC ###################
        row_names_BIC = np.array(["BIC Before", "ABC After", "BIC"])
        row_names_BIC = row_names_BIC.reshape((1, len(row_names_BIC)))
        row_names_BIC = np.transpose(row_names_BIC)
        example_14 = pd.DataFrame(np.hstack([row_names_BIC, np.matrix(BIC_vec)]))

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
            example_6.to_excel(writer, sheet_name="alpha")
            example_7.to_excel(writer, sheet_name="beta")
            example_8.to_excel(writer, sheet_name="sigma")
            example_11.to_excel(writer, sheet_name="OF+Penalty")
            example_12.to_excel(writer, sheet_name="AIC")
            example_13.to_excel(writer, sheet_name="AICC")
            example_14.to_excel(writer, sheet_name="BIC")

        logger.info("Finished Delta=%s -> %s", Delta_change_vec_excel[delta_index_excel], output_path)


if __name__ == "__main__":
    parsed_args = build_arg_parser().parse_args()
    logging.basicConfig(level=getattr(logging, parsed_args.log_level),
                        format="%(asctime)s [%(levelname)s] %(message)s")
    main(parsed_args)
