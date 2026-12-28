import numpy as np
import math
import statsmodels.api
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.datasets.sunspots import load
from statsmodels.tsa.arima_process import arma_generate_sample
from scipy.stats import truncnorm
from scipy import stats
import time
from time import perf_counter as _perf_counter  # FIX 9 (the name "time" is reused for a plot axis below)
import statsmodels.api as sm
import pylab
import scipy.stats as stats
from scipy.stats import chisquare
from scipy.stats import ttest_ind
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import gamma
from scipy.optimize import minimize
from numpy.lib.stride_tricks import sliding_window_view


def build_lagged_matrix(x_arr, n_rows, k_lag, N_lag):
    """
    Vectorized replacement for the common pattern:

        out = np.zeros((n_rows, N_lag))
        for i in range(n_rows):
            out[i] = x_arr[i * k_lag : i * k_lag + N_lag]

    Produces exactly the same matrix without a Python-level loop.
    """
    # every window of length N_lag, then keep every k_lag-th one
    windows = sliding_window_view(x_arr, N_lag)[::k_lag]
    return np.array(windows[:n_rows], dtype=float)


np.random.seed(10)
###################################################
### Initial values for the Cross-Entropy method ###
###################################################
epsilon = 0.1  # Stopping criterion threshold
M = 100  # The number of the simulations
M_elite = math.floor(0.05 * M)  # The number of the elite samples
Num_M_elite = np.floor(
    0.05 * M
)  # The number of the elite samples (required in calculating the mean)


weight = 0.95  # Weights required to calculate mean and variance of the change points

########################################################################################
########################################################################################
#
#   SETTINGS  -  everything you need to change is in this section
#
#   Part 1: number of replications, output folder, covariate.  Always active.
#   Part 2: one block for each case (sample size, change location, parameter values).
#           Exactly ONE block must be active. As delivered, BLOCK 1 is active.
#           A block between three quotation marks is switched OFF.
#           To switch a block ON,  delete the line of three quotation marks above it and the one below it.
#           To switch a block OFF, put a line of three quotation marks above it and one below it.
#           If two blocks are on, the LAST one is used.
#
#   The names of the Excel files are built from these values, so they always match the run.
#
########################################################################################
########################################################################################

# ===== Part 1: always active ==========================================================

Num = 100                               # number of replications
path_1 = "results/MIDAS/"
                                        # folder for the Excel files (it must exist; keep the / at the end)
mean_ind = np.array([0.1, 0.1])         # mean of the covariate: before, after
var_ind = np.array([0.1, 0.1])          # STANDARD DEVIATION of the covariate: before, after

# ----- lag polynomial of the MIDAS term -----------------------------------------------
lag_simulate = "almon"                  # weights used to SIMULATE the data:  "beta" or "almon"
lag_estimate = "almon"                  # weights used to ESTIMATE the model: "beta" or "almon"
                                        #   both "almon"            -> exponential Almon study
                                        #   "beta" and then "almon" -> misspecification: Beta data, Almon model
                                        #   both "beta"             -> the original Beta study
beta_theta_true = [1, 4]                # Beta lag: true (theta_1, theta_2) of the simulated data
almon_theta_true = [-0.2, -0.04]        # exponential Almon lag: true (theta_1, theta_2); gives weights within 0.01 of Beta(1, 4)
                                        # (with 0.1 the lag weights cannot be estimated; 1.0 is recommended)

# ===== Part 2: one block ON, the others OFF ===========================================
"""
# ============================== BLOCK 1 ==============================
# --------------------------------------------------------------------------------------
# T = 100, change at 60   |   change in the MEAN: 0 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 100                                 # length of the series
tau_change = np.array([60])             # location of the change
change_in = "mean"                      # the parameter that changes: "mean", "lambda" or "sigma"
mean_before = 0                         # MEAN (intercept beta_0) before the change
lambda_before = 0.3                     # LAMBDA (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
beta2_value = 1                         # BETA_2 (covariate coefficient), the same before and after
after_values = [-0.6, -0.3, 0, 0.3, 0.6]
                                        # values of the MEAN AFTER the change; one Excel file per value
"""
# ============================== BLOCK 2 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 200, change at 120   |   change in the MEAN: 0 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 200                                 # length of the series
tau_change = np.array([120])            # location of the change
change_in = "mean"                      # the parameter that changes: "mean", "lambda" or "sigma"
mean_before = 0                         # MEAN (intercept beta_0) before the change
lambda_before = 0.3                     # LAMBDA (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
beta2_value = 1                         # BETA_2 (covariate coefficient), the same before and after
after_values = [-0.6, -0.3, 0, 0.3, 0.6]
                                        # values of the MEAN AFTER the change; one Excel file per value
"""
"""
# ============================== BLOCK 3 ==============================

# --------------------------------------------------------------------------------------
# T = 300, change at 180   |   change in the MEAN: 0 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 300                                 # length of the series
tau_change = np.array([180])            # location of the change
change_in = "mean"                      # the parameter that changes: "mean", "lambda" or "sigma"
mean_before = 0                         # MEAN (intercept beta_0) before the change
lambda_before = 0.3                     # LAMBDA (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
beta2_value = 1                         # BETA_2 (covariate coefficient), the same before and after
after_values = [-0.6, -0.3, 0, 0.3, 0.6]
                                        # values of the MEAN AFTER the change; one Excel file per value
"""
"""
# ============================== BLOCK 4 ==============================

# --------------------------------------------------------------------------------------
# T = 100, change at 60   |   change in LAMBDA: 0.3 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 100                                 # length of the series
tau_change = np.array([60])             # location of the change
change_in = "lambda"                    # the parameter that changes: "mean", "lambda" or "sigma"
mean_before = 0                         # MEAN (intercept beta_0) before the change
lambda_before = 0.3                     # LAMBDA (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
beta2_value = 1                         # BETA_2 (covariate coefficient), the same before and after
after_values = [-0.3, 0, 0.6, 0.9]
                                        # values of LAMBDA AFTER the change; one Excel file per value
"""

# ============================== BLOCK 5 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 200, change at 120   |   change in LAMBDA: 0.3 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 200                                 # length of the series
tau_change = np.array([120])            # location of the change
change_in = "lambda"                    # the parameter that changes: "mean", "lambda" or "sigma"
mean_before = 0                         # MEAN (intercept beta_0) before the change
lambda_before = 0.3                     # LAMBDA (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
beta2_value = 1                         # BETA_2 (covariate coefficient), the same before and after
after_values = [-0.3, 0, 0.6, 0.9]
                                        # values of LAMBDA AFTER the change; one Excel file per value

"""
# ============================== BLOCK 6 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 300, change at 180   |   change in LAMBDA: 0.3 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 300                                 # length of the series
tau_change = np.array([180])            # location of the change
change_in = "lambda"                    # the parameter that changes: "mean", "lambda" or "sigma"
mean_before = 0                         # MEAN (intercept beta_0) before the change
lambda_before = 0.3                     # LAMBDA (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
beta2_value = 1                         # BETA_2 (covariate coefficient), the same before and after
after_values = [-0.3, 0, 0.6, 0.9]
                                        # values of LAMBDA AFTER the change; one Excel file per value
"""
"""
# ============================== BLOCK 7 ==============================

# --------------------------------------------------------------------------------------
# T = 100, change at 60   |   change in SIGMA: 0.5 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 100                                 # length of the series
tau_change = np.array([60])             # location of the change
change_in = "sigma"                     # the parameter that changes: "mean", "lambda" or "sigma"
mean_before = 0                         # MEAN (intercept beta_0) before the change
lambda_before = 0.3                     # LAMBDA (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
beta2_value = 1                         # BETA_2 (covariate coefficient), the same before and after
after_values = [0.1, 0.3, 0.7, 0.9]
                                        # values of SIGMA AFTER the change; one Excel file per value
"""

# ============================== BLOCK 8 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 200, change at 120   |   change in SIGMA: 0.5 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 200                                 # length of the series
tau_change = np.array([120])            # location of the change
change_in = "sigma"                     # the parameter that changes: "mean", "lambda" or "sigma"
mean_before = 0                         # MEAN (intercept beta_0) before the change
lambda_before = 0.3                     # LAMBDA (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
beta2_value = 1                         # BETA_2 (covariate coefficient), the same before and after
after_values = [0.1, 0.3, 0.7, 0.9]
                                        # values of SIGMA AFTER the change; one Excel file per value
"""
"""
# ============================== BLOCK 9 ==============================

# --------------------------------------------------------------------------------------
# T = 300, change at 180   |   change in SIGMA: 0.5 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 300                                 # length of the series
tau_change = np.array([180])            # location of the change
change_in = "sigma"                     # the parameter that changes: "mean", "lambda" or "sigma"
mean_before = 0                         # MEAN (intercept beta_0) before the change
lambda_before = 0.3                     # LAMBDA (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
beta2_value = 1                         # BETA_2 (covariate coefficient), the same before and after
after_values = [0.1, 0.3, 0.7, 0.9]
                                        # values of SIGMA AFTER the change; one Excel file per value
"""
"""
# ============================== BLOCK 10 ==============================

# --------------------------------------------------------------------------------------
# T = 100, change at 60   |   change in LAMBDA: 0.5 -> each value in after_values (1.1 is explosive)
# --------------------------------------------------------------------------------------
T = 100                                 # length of the series
tau_change = np.array([60])             # location of the change
change_in = "lambda"                    # the parameter that changes: "mean", "lambda" or "sigma"
mean_before = 0                         # MEAN (intercept beta_0) before the change
lambda_before = 0.5                     # LAMBDA (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
beta2_value = 1                         # BETA_2 (covariate coefficient), the same before and after
after_values = [-0.1, 0.2, 0.5, 0.8, 1.1]
                                        # values of LAMBDA AFTER the change; one Excel file per value
"""
"""
# ============================== BLOCK 11 ==============================

# --------------------------------------------------------------------------------------
# T = 200, change at 120   |   change in LAMBDA: 0.5 -> each value in after_values (1.1 is explosive)
# --------------------------------------------------------------------------------------
T = 200                                 # length of the series
tau_change = np.array([120])            # location of the change
change_in = "lambda"                    # the parameter that changes: "mean", "lambda" or "sigma"
mean_before = 0                         # MEAN (intercept beta_0) before the change
lambda_before = 0.5                     # LAMBDA (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
beta2_value = 1                         # BETA_2 (covariate coefficient), the same before and after
after_values = [-0.1, 0.2, 0.5, 0.8, 1.1]
                                        # values of LAMBDA AFTER the change; one Excel file per value
"""

# ============================== BLOCK 12 ==============================

# --------------------------------------------------------------------------------------
# T = 300, change at 180   |   change in LAMBDA: 0.5 -> each value in after_values (1.1 is explosive)
# --------------------------------------------------------------------------------------
T = 300                                 # length of the series
tau_change = np.array([180])            # location of the change
change_in = "lambda"                    # the parameter that changes: "mean", "lambda" or "sigma"
mean_before = 0                         # MEAN (intercept beta_0) before the change
lambda_before = 0.5                     # LAMBDA (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
beta2_value = 1                         # BETA_2 (covariate coefficient), the same before and after
after_values = [-0.1, 0.2, 0.5, 0.8, 1.1]
                                        # values of LAMBDA AFTER the change; one Excel file per value


# ===== end of the SETTINGS section ====================================================

try:
    T, tau_change
except NameError:
    raise SystemExit("No settings block is ON. Switch one block on in Part 2 of the SETTINGS section.")

# file names: every file starts with T=..., e.g. T=100_MIDAS_mean_0_to_0.3
Deltas_range_mean_dep = list(after_values)
Deltas_range_mean_dep_ind = ["%g" % v for v in after_values]
_file_word = {"mean": "mean", "lambda": "beta", "sigma": "sigma"}[change_in]
_before_value = {"mean": mean_before, "lambda": lambda_before, "sigma": sigma_before}[change_in]
csv_name_file = "T=%d_MIDAS_%s_%g_to_" % (T, _file_word, _before_value)
output_names = [csv_name_file + _lab for _lab in Deltas_range_mean_dep_ind]
_lag_word = {"beta": "Beta", "almon": "Almon"}
if lag_simulate == lag_estimate:
    _lag_prefix = "" if lag_simulate == "beta" else "Almon_"
else:
    _lag_prefix = "Sim%s_Est%s_" % (_lag_word[lag_simulate], _lag_word[lag_estimate])
output_names = [_lag_prefix + _n for _n in output_names]
print("Settings: T =", T, "| change at", int(tau_change[0]), "| replications:", Num)
import os
os.makedirs(path_1, exist_ok=True)   # create the output folder now, so a missing folder cannot stop the run at the end
print("Lag weights: simulate with", lag_simulate, (beta_theta_true if lag_simulate == "beta" else almon_theta_true), "| estimate with", lag_estimate)
print("Excel files:", [_n + ".xlsx" for _n in output_names])
print("Folder:", path_1)



#################################################
### Initial values for generating time series ###
#################################################

N = 1  # The number of the change points

#start_lag = 1


### Values of response variable ###
# mean_dep = np.array([1, 10])  # Mean of response variable (y)
# sigma_ts = np.array([1, 1])  # std of response variable (y)
# beta_ind = np.array([0.1, 0.1])  # Coefficient of AR model





########################################################################################################
########################################################################################################
########################################################################################################
########################################################################################################
########################################################################################################


k_lag = 10  # The lag difference between low frequency and high frequency variables
N_lag = 10  # Number of lags of high-frequency variable in the U-MIDAS model 





# Almon_theta_v = np.array(
#    [[7 * (10 ** (-4)), -1 * (10 ** (-4))], [7 * (10 ** (-2)), -1 * (10 ** (-1))]]
# )  # Theta of Almon lag


tau = tau_change

start_lag = math.trunc(N_lag / k_lag) + 1


def lag_weights(kind, theta_1, theta_2, K):
    """Normalised MIDAS lag weights for lags 1..K, returned oldest lag first (as the lag matrix is ordered)."""
    k = np.arange(1, K + 1)
    if kind == "beta":
        w = (((k / K) ** (theta_1 - 1)) * ((1 - (k / K)) ** (theta_2 - 1)) * gamma(theta_1 + theta_2)) / (gamma(theta_1) * gamma(theta_2))
    elif kind == "almon":
        e = theta_1 * k + theta_2 * k ** 2          # exponential Almon: exp(theta_1*k + theta_2*k^2)
        w = np.exp(e - np.max(e))                   # subtracting the maximum avoids overflow; the weights are unchanged
    else:
        raise SystemExit('lag_simulate and lag_estimate must be "beta" or "almon"')
    return (w / np.sum(w))[::-1]


Almon_theta_v = np.array(beta_theta_true if lag_simulate == "beta" else almon_theta_true, dtype=float)  # true lag parameters of the simulated data
if lag_estimate == "beta":
    initial_guess = [0, 0, 0.5, 2, 2]
    bounds = [(-1, 1), (-1, 1), (-1, 2), (1, 5), (1, 5)]          # intercept, AR coefficient, covariate coefficient, theta_1, theta_2
else:
    initial_guess = [0, 0, 0.5, -0.1, -0.02]
    bounds = [(-1, 1), (-1, 1), (-1, 2), (-1, 1), (-0.5, 0)]      # theta_2 <= 0, so the weights die out at long lags

  


########################################################################################################
########################################################################################################
########################################################################################################
########################################################################################################
########################################################################################################
# var_dep = np.array([1, 1])  # Variance of response variable (y)
### Values of covariate ###
#tau_x = np.array([k_lag*tau_change])  # Location of change point in covariate
tau_x =k_lag*tau_change


# Almon_theta_v = np.array([[0.005, -0.005], [0.003, -0.008]])  # Theta of Almon lag


# phi_0 = np.array(
#    [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]
# )  # the coefficients of the high frequency variable before change with length (N_lag+1)
# phi_1 = np.array(
#    [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6]
# )  # the coefficients of the high frequency variable after change with length (N_lag+1)



########################################################










mean_dep_index_for_csv = 0

# beta_ind_index_for_csv=0

# sigma_ts_index_for_csv=0


for mean_dep_index in Deltas_range_mean_dep: 
#for beta_ind_index in Deltas_range_beta_ind: 
#for sigma_ts_index in Deltas_range_sigma_ts: 

    
    # values before and after the change, from the active SETTINGS block
    mean_dep = [mean_before, mean_before]
    beta_ind = [lambda_before, lambda_before]
    beta_2 = [beta2_value, beta2_value]
    sigma_ts = [sigma_before, sigma_before]
    if change_in == "mean":
        mean_dep[1] = mean_dep_index
    elif change_in == "lambda":
        beta_ind[1] = mean_dep_index
    elif change_in == "sigma":
        sigma_ts[1] = mean_dep_index
    else:
        raise SystemExit('change_in must be "mean", "lambda" or "sigma"')

    Reject_num=0
    run_time_excel = []  # FIX 9: seconds per replication
    ce_iter_excel = []   # FIX 9: cross-entropy iterations per replication
    #mean_dep_index_for_csv=0

    #beta_ind_index_for_csv=0

    #sigma_ts_index_for_csv=0
    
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

    
    
    
    #for beta_ind_index in Deltas_range_beta_ind: 
    #for sigma_ts_index in Deltas_range_sigma_ts: 
    
    #beta_ind=[0.1,beta_ind_index]

    #sigma_ts=[1,sigma_ts_index] 
    
    
    
    
    csv_name = output_names[mean_dep_index_for_csv]
    #csv_name =csv_name_file+ Deltas_range_mean_dep_ind[mean_dep_index_for_csv]
    #csv_name = "lambda_0.1_to_"+ Deltas_range_beta_ind_ind[beta_ind_index_for_csv]
    
    


    # x = np.zeros(T + 1)
    # x[0] = alpha[0] / (1 - beta[0])  # Starting point in the time series
    p = 1  # Order of autoregressive model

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
    Matrix_y_real = np.zeros((T, Num))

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

    """
    def Almon_lag(Almon_theta, Almon_index, Almon_lag_K):
    
        Almon_e = np.zeros(Almon_lag_K)
    
        for Al_index in range(0, Almon_lag_K):
            
            x_beta=Al_index+1
    
            Almon_e[Al_index] = math.exp(
                np.inner(
                    Almon_theta,
                    np.power(
                        x_beta * np.ones(len(Almon_theta)),
                        np.linspace(1, len(Almon_theta), len(Almon_theta)),
                    ),
                )
            )
            
            x_beta=0
    
        return Almon_e[Almon_index] / (np.sum(Almon_e))
    
    """ 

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
    # and ([1, 1], [4, 4]).
    #######################################
    #######################################
    #######################################
    #######################################

    #######################################
    ####### Constructing Beta lag ########
    #######################################
   

    def Almon_lag(beta_theta_0, beta_theta_1, beta_lag_K):
   

        # lag weights of the ESTIMATED model (Beta or exponential Almon, chosen in the SETTINGS section)
   

        return lag_weights(lag_estimate, beta_theta_0, beta_theta_1, beta_lag_K)
    
    

    ### Cross-Entropy Algorithm ###
    #start_time = time.time()
    for i1 in range(0, Num):
        
        
        
        

        mu = np.zeros((N))

        x = np.zeros(k_lag * T)
        x1 = np.zeros(int(tau_x[0]))
        x2 = np.zeros(int((k_lag * T) - tau_x[0]))
        eps_x_1 = np.random.normal(0.0, var_ind[0], int(tau_x[0]) + 2)
        eps_x_2 = np.random.normal(
            0.0, var_ind[1], int((k_lag * T) - tau_x[0] - 1))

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
        #    mean_ind[0] + (np.dot(Almon_lag, (np.ones(N_lag * x1[0 : N_lag + 1]))))
        # ) / (1 - beta_ind[0])

        # FIX 5: y[t] is generated from x[(t-1)*k_lag-(N_lag-1) : (t-1)*k_lag+1], the block the fit uses for y[t]
        x_gen_start = (start_lag - 1) * k_lag - (N_lag - 1)
        assert x_gen_start >= 0
        x_gen = np.zeros((T, N_lag))
        x_gen[start_lag:] = build_lagged_matrix(x[x_gen_start:], T - start_lag, k_lag, N_lag)
        x_1_reshape = x_gen[: int(tau[0])]

        y1[0] = (
            mean_dep[0]
            + beta_2[0]*(
                np.dot(
                    x_1_reshape,
                    lag_weights(lag_simulate, Almon_theta_v[0], Almon_theta_v[1], N_lag),
                )[0]
            )
        ) / (1 - beta_ind[0])

        for i11 in range(1, int(tau[0])):

            y1[i11] = (
                mean_dep[0]
                + beta_ind[0] * y1[i11 - 1]
                + beta_2[0]*np.dot(
                    x_1_reshape,
                    lag_weights(lag_simulate, Almon_theta_v[0], Almon_theta_v[1], N_lag),
                )[i11]
                + eps1[i11 - 1]
            )

        # y2[0 : start_lag + 1] = mean_dep[1]

        # y2[0 : start_lag + 1] = (
        #    mean_dep[1]
        #    + (
        #        np.dot(
        #            (N_lag * (np.ones(N_lag))),
        #            Almon_lag(Almon_theta_v[1], np.arange(0, N_lag, 1), N_lag),
        #        )
        #    )
        # ) / (1 - beta_ind[1])

        x_2_reshape = x_gen[int(tau[0]):]  # FIX 5: continues from tau; it used to restart at the beginning of x

        y2[0] = (
            mean_dep[1]
            + beta_2[1]*(
                np.dot(
                    x_2_reshape,
                    lag_weights(lag_simulate, Almon_theta_v[0], Almon_theta_v[1], N_lag),
                )[0]
            )
        ) / (1 - beta_ind[1])

        for i12 in range(1, int((T - tau[0]))):

            y2[i12] = (
                mean_dep[1]
                + beta_ind[1] * y2[i12 - 1]
                +beta_2[1]* np.dot(
                    x_2_reshape,
                    lag_weights(lag_simulate, Almon_theta_v[0], Almon_theta_v[1], N_lag),
                )[i12]
                + eps2[i12 - 1]
            )

        y_plot = np.concatenate((y1, y2))
        y_org = np.concatenate((y1, y2))
        Matrix_y_real[:, i1] = np.transpose(y_plot)

        y = y_org

       
       
        ## Step1: Set initial values of mean and variance for one change point ##
        _t0 = _perf_counter()  # FIX 9: timing starts once the series has been simulated
        _ce_iter = 0
        mu = init_mu.copy()  # FIX 1: fresh start for every replication
        sigma2 = init_sigma2.copy()  # FIX 1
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
        ############################################################
        std_fit = np.zeros((1))
        mean_ts_fit = np.zeros((N + 1))

        y_change_past = y_org[start_lag:-1]
        y_change_future = y_org[(start_lag + 1):]

        x_change = x[start_lag * k_lag -
                        (N_lag - 1): ((int(len(y_org)) - 1) * k_lag) + 1]

        x_change_0 = build_lagged_matrix(x_change, len(y_change_past), k_lag, N_lag)

        """

        def Beta_1(Almon_theta_v_b):

            y_p_f_times = np.sum(np.dot(y_change_past, y_change_future))
            y_p_p_times = np.sum(np.dot(y_change_past, y_change_past))
            x_past = np.dot(
                x_change_0,
                Almon_lag(Almon_theta_v_b, np.arange(0, N_lag, 1), N_lag),
            )
            y_p_x_p = np.sum(np.dot(y_change_past, x_past))

            return (y_p_f_times - y_p_x_p) / (y_p_p_times)

        def Beta_0(Almon_theta_v_b):

            y_f_sum = np.sum(y_change_future)
            beta_1_f_p = Beta_1(Almon_theta_v_b) * np.sum(y_change_past)
            x_p = np.sum(
                np.dot(
                    x_change_0,
                    Almon_lag(Almon_theta_v_b, np.arange(0, N_lag, 1), N_lag),
                )
            )

            return (y_f_sum - beta_1_f_p - x_p) / (len(y_change_past))

        def residual_2(Almon_lag_par):

            return np.sum(
                (
                    y_change_future
                    - Beta_0(Almon_lag_par)
                    - (Beta_1(Almon_lag_par) * y_change_past)
                    - (
                        np.dot(
                            x_change_0,
                            Almon_lag(Almon_lag_par, np.arange(
                                0, N_lag, 1), N_lag),
                        )
                    )
                )
                ** 2
            )
        """


        def residual_2(par):




            return np.sum(
                (
                    y_change_future
                    - par[0]
                    - (par[1] * y_change_past)
                    - par[2]*(
                        np.dot(
                            x_change_0,
                            Almon_lag(par[3],par[4], N_lag),
                        )
                    )
                )
                ** 2
            )

       
       

   

        #print(residual_2(initial_guess))

        # Minimize the objective function using nonlinear least squares




        

            # Minimize the objective function using nonlinear least squares
        #result = least_squares(residual_2,initial_guess,bounds=bounds)
        result = minimize(residual_2, initial_guess, bounds=bounds, method='L-BFGS-B')

        # Print the result

  


        y_change_future_ols_fitted = (
            result.x[0]* np.ones(len(y_change_past))
            + result.x[1] * y_change_past
            + result.x[2]*np.dot(
                x_change_0,
                Almon_lag(result.x[3],result.x[4], N_lag),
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
            # FIX 7: removed "+ 1.5*N*log(T)"; the no-change model has no change point
        )

        # while (norm_error > epsilon) and (residual_sum > res_error):
        while norm_error_0 > epsilon:
            _ce_iter += 1  # FIX 9
            int1 = 0
            # int2 = 0

            for i4 in range(0, N):
                myclip_a = start_lag+p+4
                myclip_b = T - (start_lag+p+4)
                my_mean = mu[i4]
                my_std = np.sqrt(sigma2[i4])

                int1 = 0
                while int1 < M:

                    s[i4, int1] = np.random.normal(my_mean, my_std)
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

                y = np.zeros((len(y_org)))

                ###################################################
                ######## Fitting the U-MIDAS model to data ##########
                ###################################################

                ### Before first change ###

                y_0_change = y_org[0: int(c[i5, 0]) + 1]

                y_0_change_past = y_0_change[start_lag:-1]

                y_0_change_future = y_0_change[(start_lag + 1):]

                x_0_change = x[
                    start_lag * k_lag - (N_lag - 1): (int(c[i5, 0] - 1) * k_lag) + 1
                ]

                x_0_change_0 = build_lagged_matrix(
                    x_0_change, len(y_0_change_past), k_lag, N_lag
                )

                """

                def Beta_1_before(Almon_theta_v_b_0):

                    y_0_p_f_times = np.sum(
                        np.dot(y_0_change_past, y_0_change_future))
                    y_0_p_p_times = np.sum(
                        np.dot(y_0_change_past, y_0_change_past))
                    x_0_past = np.dot(
                        x_0_change_0,
                        Almon_lag(Almon_theta_v_b_0,
                                    np.arange(0, N_lag, 1), N_lag),
                    )
                    y_0_p_x_p = np.sum(np.dot(y_0_change_past, x_0_past))

                    return (y_0_p_f_times - y_0_p_x_p) / (y_0_p_p_times)

                def Beta_0_before(Almon_theta_v_b_0):

                    y_0_f_sum = np.sum(y_0_change_future)
                    beta_1_0_f_p = Beta_1_before(Almon_theta_v_b_0) * np.sum(
                        y_0_change_past
                    )
                    x_0_p = np.sum(
                        np.dot(
                            x_0_change_0,
                            Almon_lag(Almon_theta_v_b_0,
                                        np.arange(0, N_lag, 1), N_lag),
                        )
                    )

                    return (y_0_f_sum - beta_1_0_f_p - x_0_p) / (len(y_0_change_past))

                def residual_2_0(Almon_lag_par_0):

                    return np.sum(
                        (
                            y_0_change_future
                            - Beta_0_before(Almon_lag_par_0)
                            - (Beta_1_before(Almon_lag_par_0) * y_0_change_past)
                            - (
                                np.dot(
                                    x_0_change_0,
                                    Almon_lag(
                                        Almon_lag_par_0, np.arange(
                                            0, N_lag, 1), N_lag
                                    ),
                                )
                            )
                        )
                        ** 2
                    )

                # x0_0 = np.zeros(2, dtype=int)

                # par_0 = least_squares(residual_2_0, x0_0)

                x0_0 = np.array([1, 1])

                par_0 = least_squares(residual_2_0, x0,bounds=Bound_1)

                """

                def residual_2_bef_0(par_bef_0):


                    return np.sum(
                        (
                            y_0_change_future
                            - par_bef_0[0]
                            - (par_bef_0[1] * y_0_change_past)
                            - par_bef_0[2]*(
                                np.dot(
                                    x_0_change_0,
                                    Almon_lag(par_bef_0[3],par_bef_0[4], N_lag),
                                )
                            )
                        )
                        ** 2
                    )


                #print("Ttheta-2", par_0.x)
                #result_bef_0 = least_squares(residual_2_bef_0,initial_guess,bounds=bounds)
                result_bef_0 = minimize(residual_2_bef_0, initial_guess, bounds=bounds, method='L-BFGS-B')

                # Print the result


                y_0_change_future_ols = (
                result_bef_0.x[0]* np.ones(len(y_0_change_past))
                + result_bef_0.x[1] * y_0_change_past
                + result_bef_0.x[2]*np.dot(
                    x_0_change_0,
                    Almon_lag(result_bef_0.x[3],result_bef_0.x[4], N_lag),
                )
            )

                #y_0_change_future_ols_new = np.hstack(
                #    (
                #        np.reshape(y_org[0: start_lag + 1], -1),
                #        np.reshape(y_0_change_future_ols, -1),
                #    )
                #)


                

                ### After first change ###

                y_1_change = y_org[int(c[i5, 0]) + 1:]

                y_1_change_past = y_1_change[start_lag:-1]
                y_1_change_future = y_1_change[(start_lag + 1):]

                x_1_change = x[
                    (int(c[i5, 0]) + 1 + start_lag) * k_lag
                    - (N_lag - 1): ((T - 2) * k_lag)
                    + 1
                ]

                # xxx = np.zeros(len(y_before_change_past))

                x_0_change_1 = build_lagged_matrix(
                    x_1_change, len(y_1_change_past), k_lag, N_lag
                )

                """

                def Beta_1_after(Almon_theta_v_b_1):

                    y_1_p_f_times = np.sum(
                        np.dot(y_1_change_past, y_1_change_future))
                    y_1_p_p_times = np.sum(
                        np.dot(y_1_change_past, y_1_change_past))
                    x_1_past = np.dot(
                        x_0_change_1,
                        Almon_lag(Almon_theta_v_b_1,
                                    np.arange(0, N_lag, 1), N_lag),
                    )
                    y_1_p_x_p = np.sum(np.dot(y_1_change_past, x_1_past))

                    return (y_1_p_f_times - y_1_p_x_p) / (y_1_p_p_times)

                def Beta_0_after(Almon_theta_v_b_1):

                    y_1_f_sum = np.sum(y_1_change_future)
                    beta_1_1_f_p = Beta_1_after(
                        Almon_theta_v_b_1) * np.sum(y_1_change_past)
                    x_1_p = np.sum(
                        np.dot(
                            x_0_change_1,
                            Almon_lag(Almon_theta_v_b_1,
                                        np.arange(0, N_lag, 1), N_lag),
                        )
                    )

                    return (y_1_f_sum - beta_1_1_f_p - x_1_p) / (len(y_1_change_past))

                def residual_2_1(Almon_lag_par_1):

                    return np.sum(
                        (
                            y_1_change_future
                            - Beta_0_after(Almon_lag_par_1)
                            - (Beta_1_after(Almon_lag_par_1) * y_1_change_past)
                            - (
                                np.dot(
                                    x_0_change_1,
                                    Almon_lag(
                                        Almon_lag_par_1, np.arange(
                                            0, N_lag, 1), N_lag
                                    ),
                                )
                            )
                        )
                        ** 2
                    )

                # x0_1 = np.zeros(2, dtype=int)

                # par_1 = least_squares(residual_2_1, x0_1)

                x0_1 = np.array([1, 1])

                par_1 = least_squares(residual_2_1, x0,bounds=Bound_1)

                """
                def residual_2_aft_0(par_aft_0):


                    return np.sum(
                        (
                            y_1_change_future
                            - par_aft_0[0]
                            - (par_aft_0[1] * y_1_change_past)
                            - par_aft_0[2]*(
                                np.dot(
                                    x_0_change_1,
                                    Almon_lag(par_aft_0[3],par_aft_0[4], N_lag),
                                )
                            )
                        )
                        ** 2
                    )


                #print("Ttheta-2", par_0.x)
                #result_aft_0 = least_squares(residual_2_aft_0,initial_guess,bounds=bounds)
                result_aft_0 = minimize(residual_2_aft_0, initial_guess, bounds=bounds, method='L-BFGS-B')



                #print("Ttheta-3", par_1.x)
                y_1_change_future_ols = (
                result_aft_0.x[0]* np.ones(len(y_1_change_past))
                + result_aft_0.x[1] * y_1_change_past
                + result_aft_0.x[2]*np.dot(
                    x_0_change_1,
                    Almon_lag(result_aft_0.x[3],result_aft_0.x[4], N_lag),
                )
            )

                #y_1_change_future_ols_new = np.hstack(
                #    (
                #        np.reshape(y_org[int(c[i5, 0]) + start_lag + 1], -1),
                #        np.reshape(y_1_change_future_ols, -1),
                #    )
                #)
                #### fitted y ####

                y = np.hstack(
                    (
                        np.reshape(y_org[0: start_lag + 1], -1),
                        np.reshape(y_0_change_future_ols, -1),
                        np.reshape(y_org[int(c[i5, 0]): int(c[i5, 0]) + start_lag + 1], -1),
                        np.reshape(y_1_change_future_ols, -1),
                    )
                )




                # print("dif",y[121]-y_org[121])
                # print("beta0 before",Beta_0_before(par_0.x))
                # print("beta1 before",Beta_1_before(par_0.x))
                # print("Almon before",Almon_lag(par_0.x, np.arange(0, N_lag, 1), N_lag))

                # print("beta0 after",Beta_0_after(par_1.x))
                # print("beta1 before",Beta_1_after(par_1.x))
                # print("Almon before",Almon_lag(par_0.x, np.arange(0, N_lag, 1), N_lag))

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

        change_valid = (mu[0] > start_lag + p + 1) and (mu[0] < T - (start_lag + p + 1))
        if change_valid:
            y_NNew = y_org
            ###################################################
            ######## Fitting the U-MIDAS model to data ##########
            ###################################################

            ### Before first change ###

            std_bef_aft_NNew = np.zeros((N + 1))

            y_0_change_NNew = y_NNew[0: int(mu[0]) + 1]

            y_0_change_past_NNew = y_0_change_NNew[start_lag:-1]
            y_0_change_future_NNew = y_0_change_NNew[(start_lag + 1):]

            x_0_change_NNew = x[
                start_lag * k_lag - (N_lag - 1): (int(mu[0] - 1) * k_lag) + 1
            ]

            x_0_change_0_NNew = build_lagged_matrix(
                x_0_change_NNew, len(y_0_change_past_NNew), k_lag, N_lag
            )

            """

            def Beta_1_before_NNew(Almon_theta_v_b_0_NNew):

                y_0_p_f_times_NNew = np.sum(
                    np.dot(y_0_change_past_NNew, y_0_change_future_NNew)
                )
                y_0_p_p_times_NNew = np.sum(
                    np.dot(y_0_change_past_NNew, y_0_change_past_NNew)
                )
                x_0_past_NNew = np.dot(
                    x_0_change_0_NNew,
                    Almon_lag(Almon_theta_v_b_0_NNew,
                                np.arange(0, N_lag, 1), N_lag),
                )
                y_0_p_x_p_NNew = np.sum(
                    np.dot(y_0_change_past_NNew, x_0_past_NNew))

                return (y_0_p_f_times_NNew - y_0_p_x_p_NNew) / (y_0_p_p_times_NNew)

            def Beta_0_before_NNew(Almon_theta_v_b_0_NNew):

                y_0_f_sum_NNew = np.sum(y_0_change_future_NNew)
                beta_1_0_f_p_NNew = Beta_1_before_NNew(Almon_theta_v_b_0_NNew) * np.sum(
                    y_0_change_past_NNew
                )
                x_0_p_NNew = np.sum(
                    np.dot(
                        x_0_change_0_NNew,
                        Almon_lag(Almon_theta_v_b_0_NNew,
                                    np.arange(0, N_lag, 1), N_lag),
                    )
                )

                return (y_0_f_sum_NNew - beta_1_0_f_p_NNew - x_0_p_NNew) / (
                    len(y_0_change_past_NNew)
                )

            def residual_2_0_NNew(Almon_lag_par_0_NNew):

                return np.sum(
                    (
                        y_0_change_future_NNew
                        - Beta_0_before_NNew(Almon_lag_par_0_NNew)
                        - (Beta_1_before_NNew(Almon_lag_par_0_NNew)
                            * y_0_change_past_NNew)
                        - (
                            np.dot(
                                x_0_change_0_NNew,
                                Almon_lag(
                                    Almon_lag_par_0_NNew, np.arange(
                                        0, N_lag, 1), N_lag
                                ),
                            )
                        )
                    )
                    ** 2
                )

            # x0_0 = np.zeros(2, dtype=int)

            # par_0 = least_squares(residual_2_0, x0_0)

            x0_0_NNew = np.array([1, 1])

            par_0_NNew = least_squares(
                residual_2_0_NNew, x0,bounds=Bound_1)
            """


            def residual_2_bef_1(par_bef_1):


                return np.sum(
                    (
                        y_0_change_future_NNew
                        - par_bef_1[0]
                        - (par_bef_1[1] * y_0_change_past_NNew)
                        - par_bef_1[2]*(
                            np.dot(
                                x_0_change_0_NNew,
                                Almon_lag(par_bef_1[3],par_bef_1[4], N_lag),
                            )
                        )
                    )
                    ** 2
                )
            

            #print("Ttheta-2", par_0.x)
            #result_bef_1 = least_squares(residual_2_bef_1,initial_guess,bounds=bounds)
            result_bef_1 = minimize(residual_2_bef_1, initial_guess, bounds=bounds, method='L-BFGS-B')


            # Print the result


            y_0_change_future_ols_NNew = (
            result_bef_1.x[0]* np.ones(len(y_0_change_past_NNew))
            + result_bef_1.x[1] * y_0_change_past_NNew
            + result_bef_1.x[2]*np.dot(
                 x_0_change_0_NNew,
                Almon_lag(result_bef_1.x[3],result_bef_1.x[4], N_lag),
            )
        )




            

            ### After first change ###

            y_1_change_NNew = y_NNew[int(mu[0]) + 1:]

            y_1_change_past_NNew = y_1_change_NNew[start_lag:-1]
            y_1_change_future_NNew = y_1_change_NNew[(start_lag + 1):]

            x_1_change_NNew = x[
                (int(mu[0]) + 1 + start_lag) * k_lag - (N_lag - 1): ((T - 2) * k_lag) + 1
            ]

            # xxx = np.zeros(len(y_before_change_past))

            x_0_change_1_NNew = build_lagged_matrix(
                x_1_change_NNew, len(y_1_change_past_NNew), k_lag, N_lag
            )
            """

            def Beta_1_after_NNew(Almon_theta_v_b_1_NNew):

                y_1_p_f_times_NNew = np.sum(
                    np.dot(y_1_change_past_NNew, y_1_change_future_NNew)
                )
                y_1_p_p_times_NNew = np.sum(
                    np.dot(y_1_change_past_NNew, y_1_change_past_NNew)
                )
                x_1_past_NNew = np.dot(
                    x_0_change_1_NNew,
                    Almon_lag(Almon_theta_v_b_1_NNew,
                                np.arange(0, N_lag, 1), N_lag),
                )
                y_1_p_x_p_NNew = np.sum(
                    np.dot(y_1_change_past_NNew, x_1_past_NNew))

                return (y_1_p_f_times_NNew - y_1_p_x_p_NNew) / (y_1_p_p_times_NNew)

            def Beta_0_after_NNew(Almon_theta_v_b_1_NNew):

                y_1_f_sum_NNew = np.sum(y_1_change_future_NNew)
                beta_1_1_f_p_NNew = Beta_1_after_NNew(Almon_theta_v_b_1_NNew) * np.sum(
                    y_1_change_past_NNew
                )
                x_1_p_NNew = np.sum(
                    np.dot(
                        x_0_change_1_NNew,
                        Almon_lag(Almon_theta_v_b_1_NNew,
                                    np.arange(0, N_lag, 1), N_lag),
                    )
                )

                return (y_1_f_sum_NNew - beta_1_1_f_p_NNew - x_1_p_NNew) / (
                    len(y_1_change_past_NNew)
                )

            def residual_2_1_NNew(Almon_lag_par_1_NNew):

                return np.sum(
                    (
                        y_1_change_future_NNew
                        - Beta_0_after_NNew(Almon_lag_par_1_NNew)
                        - (Beta_1_after_NNew(Almon_lag_par_1_NNew)
                            * y_1_change_past_NNew)
                        - (
                            np.dot(
                                x_0_change_1_NNew,
                                Almon_lag(
                                    Almon_lag_par_1_NNew, np.arange(
                                        0, N_lag, 1), N_lag
                                ),
                            )
                        )
                    )
                    ** 2
                )

            # x0_1 = np.zeros(2, dtype=int)

            # par_1 = least_squares(residual_2_1, x0_1)

            x0_1_NNew = np.array([1, 1])

            par_1_NNew = least_squares(
                residual_2_1_NNew, x0,bounds=Bound_1)
            #print("Ttheta-5", par_1_NNew.x)
            y_1_change_future_ols_NNew = (
                Beta_0_after_NNew(par_1_NNew.x) *
                np.ones(len(y_1_change_past_NNew))
                + Beta_1_after_NNew(par_1_NNew.x) * y_1_change_past_NNew
                + np.dot(
                    x_0_change_1_NNew,
                    Almon_lag(par_1_NNew.x, np.arange(0, N_lag, 1), N_lag),
                )
            )

            """

            def residual_2_aft_1(par_aft_1):


                return np.sum(
                    (
                        y_1_change_future_NNew
                        - par_aft_1[0]
                        - (par_aft_1[1] * y_1_change_past_NNew)
                        - par_aft_1[2]*(
                            np.dot(
                                x_0_change_1_NNew,
                                Almon_lag(par_aft_1[3],par_aft_1[4], N_lag),
                            )
                        )
                    )
                    ** 2
                )
            

            #result_aft_1 = least_squares(residual_2_aft_1,initial_guess,bounds=bounds)
            result_aft_1 = minimize(residual_2_aft_1, initial_guess, bounds=bounds, method='L-BFGS-B')


            # Print the result


            y_1_change_future_ols_NNew = (
            result_aft_1.x[0]* np.ones(len(y_1_change_past_NNew))
            + result_aft_1.x[1] * y_1_change_past_NNew
            + result_aft_1.x[2]*np.dot(
                 x_0_change_1_NNew,
                Almon_lag(result_aft_1.x[3],result_aft_1.x[4], N_lag),
            )
        )


            #### fitted y ####

            y_NNew = np.hstack(
                (
                    np.reshape(y_0_change_NNew[0: start_lag + 1], -1),
                    np.reshape(y_0_change_future_ols_NNew, -1),
                    np.reshape(y_1_change_NNew[0: start_lag + 1], -1),
                    np.reshape(y_1_change_future_ols_NNew, -1),
                )
            )

           

            Matrix_y[:, i1] = np.transpose(y_NNew)
            y = y_NNew  # FIX 3: the test below must use this refitted model
            # print(np.reshape(y_after_change[1 : start_lag + 2], -1))

            # print(y[int(np.round(mu)) : int(np.round(mu)) + start_lag + 1])

            residual_sum = sum(abs(y_NNew - y_org))

            """
            res_par0_bef.append(results_before.params[0])
            res_par1_bef.append(results_before.params[1])
            res_par0_aft.append(results_after.params[0])
            res_par1_aft.append(results_after.params[1])
            """


        if (not change_valid) or (OF(N, int(mu[0]), p, T) > OF0):
            mu = np.array([-1])
            
            
            Objective_and_Penalty_excel[0,i1]= OF0-1.5 * N * np.log(T)
            Objective_and_Penalty_excel[1,i1]= 0
            Objective_and_Penalty_excel[2,i1]= 1.5 * N * np.log(T)
            
            
            
            Almon_matrix_before[i1, :] = np.transpose(
                Almon_lag(result.x[3],result.x[4], N_lag)
            )

            Almon_matrix_after[i1, :] = np.transpose(
                Almon_lag(result.x[3],result.x[4], N_lag))
            
            ####### Record parameters of the model if there is no change #####

            Beta_0_excel[0, i1] = result.x[0]
            Beta_1_excel[0, i1] = result.x[1]
            Beta_2_excel[0, i1] = result.x[2]

            #Almon_before_excel[N_lag,w_counter-1]=Almon_lag(par.x, np.arange(0, N_lag, 1), N_lag)
            #Almon_before_excel.append(Almon_lag(par.x, np.arange(0, N_lag, 1), N_lag))
            
            sigma_ts_excel[0, i1] = np.std(y_change_future_ols_fitted_new-y_org)
            
            Beta_0_excel[1, i1] = result.x[0]
            Beta_1_excel[1, i1] = result.x[1]
            Beta_2_excel[1, i1] = result.x[2]

            #Almon_after_excel[N_lag,w_counter-1]=Almon_lag(par.x, np.arange(0, N_lag, 1), N_lag)
            #Almon_after_excel.append(Almon_lag(par.x, np.arange(0, N_lag, 1), N_lag))
            sigma_ts_excel[1, i1] = np.std(y_change_future_ols_fitted_new-y_org)
            
            
        else:

            Reject_num=Reject_num+1

            
            tauful_csv = np.hstack([0, int(mu[0]) + 1, int(mu[0]) + 1, T])

            tau1_csv = np.hstack([int(mu[0]), T])
            tau0_csv = np.hstack([0, int(mu[0])])
            taudif_csv = np.array(tau1_csv - tau0_csv)

            penalty1_csv = ((1.5 * N * np.log(T))) + \
                (0.5 * sum(np.log(taudif_csv)))  # mBIC penalty
                


        
            Objective_and_Penalty_excel[0,i1]= -LLog[0]
            Objective_and_Penalty_excel[1,i1]= -LLog[1]
            Objective_and_Penalty_excel[2,i1]= penalty1_csv
        
            

            Almon_matrix_before[i1, :] = np.transpose(
                Almon_lag(result_bef_1.x[3],result_bef_1.x[4], N_lag)
            )

            Almon_matrix_after[i1, :] = np.transpose(
                Almon_lag(result_aft_1.x[3],result_aft_1.x[4], N_lag))
            
            ####### Record parameters of the model if there is no change #####

            Beta_0_excel[0, i1] = result_bef_1.x[0]
            Beta_1_excel[0, i1] = result_bef_1.x[1]
            Beta_2_excel[0, i1] = result_bef_1.x[2]           




            sigma_ts_excel[0, i1] = np.std(np.hstack(
                (
                    np.reshape(y_0_change_NNew[0: start_lag + 1], -1),
                    np.reshape(y_0_change_future_ols_NNew, -1)))-y_org[0: int(mu[0]) + 1])


            Beta_0_excel[1, i1] = result_aft_1.x[0]
            Beta_1_excel[1, i1] = result_aft_1.x[1]
            Beta_2_excel[1, i1] = result_aft_1.x[2]   
            #Almon_after_excel.append(Almon_lag(par_1.x, np.arange(0, N_lag, 1), N_lag))
            sigma_ts_excel[1, i1] = np.std(np.hstack((np.reshape(y_1_change_NNew[0: start_lag + 1], -1),
            np.reshape(y_1_change_future_ols_NNew, -1),))-y_org[int(mu[0]) + 1:])


        run_time_excel.append(_perf_counter() - _t0)  # FIX 9: fit, search and test for this replication
        ce_iter_excel.append(_ce_iter)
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
            (np.reshape(y[0: start_lag + 1], -1),
                np.reshape(y_0_change_future_ols, -1))
        )

        y_aft = np.hstack(
            (
                np.reshape(
                    y[int(mu[0]) + 1: (int(mu[0] + 1) + start_lag + 1)],
                    -1,
                ),
                np.reshape(y_1_change_future_ols, -1),
            )
        )

        TSNR_ind_bef = 10 * np.log(
            np.sum((y_bef - np.mean(y_bef)) ** 2) /
            (np.sum(np.std(y_bef) ** 2))
        )

        TSNR_bef.append(TSNR_ind_bef)

        TSNR_ind_aft = 10 * np.log(
            np.sum((y_aft - np.mean(y_aft)) ** 2) /
            (np.sum(np.std(y_aft) ** 2))
        )
        TSNR_aft.append(TSNR_ind_aft)

        SNR_ind = 10 * np.log(
            np.sum((y - np.mean(y)) ** 2)
            / (np.sum(np.std(y_bef) ** 2) + np.sum(np.std(y_aft) ** 2))
        )

        SNR.append(SNR_ind)

        # Mu.append(np.round(mu))
        Mu.append(math.ceil(mu[0]) + start_lag + 1 if mu[0] > 0 else -1)  # FIX 8: was math.ceil(mu)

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

    sigma2_q_1 = (1 / (N_vr * q)) * \
        (np.sum((residual[1:] - residual[0:-1] - (mu_vr)) ** 2))

    # sigma^2(1)

    ### Calculating sigma2(q) ###

    # dif_q = []
    # for i in range(1, N_vr + 1):

    #    dif_q.append(
    #        (np.log(residual[i * q]) - np.log(residual[(i * q) - q]) - (q * mu_vr)) ** 2
    #    )

    sigma2_q = (1 / (N_vr * q)) * np.sum(
        (residual[q::q] - residual[0: (T - q): q] - (q * mu_vr)) ** 2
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
            ((np.sum((residual_BPT[0:(-i_BPT)]) *
                (residual_BPT[i_BPT:T])))) / r_hat_BPT_n
        )

    ### Calculating Q_m (test statistic) ###
    Q_BPT = []
    for i_BPT_m in range(0, len(r_hat_BPT)):

        Q_BPT.append(T * np.sum(np.power(r_hat_BPT, 2)[0: i_BPT_m + 1]))

    DoF_BPT = []
    for i_DoF in lags_BPT:

        # Degree of freedom
        DoF_BPT.append((k_BPT ** 2) * (i_DoF - p_BPT - q_BPT))

    P_value_bp_total = []
    counter_bp = np.zeros((len(lags_BPT)))

    i_DoF_BPT = 0
    for i_BPT_s in lags_BPT:

        element_BPT = np.arange(lags_BPT_min, len(Q_BPT), i_BPT_s, dtype=int)
        P_value_bp = 1 - stats.chi2.cdf(Q_BPT[i_BPT_s - 1], DoF_BPT[i_DoF_BPT])

        # Q_BPT_selected = [Q_BPT[i_inside - 1] for i_inside in element_BPT]
        """
        print(
            "P-Value of Box and Pierce test results for m=",
            i_BPT_s,
            ":",
            P_value_bp,
        )
        i_DoF_BPT = i_DoF_BPT + 1
        """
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
            * np.sum((1 / (T - i_LBT_m)) * (np.power(r_hat_BPT, 2)[0: i_LBT_m + 1]))
        )

    P_value_lb = []
    P_value_lb_total = []
    counter_lb = np.zeros((len(lags_BPT)))

    i_DoF_LBT = 0
    for i_LBT_s in lags_BPT:

        element_LBT = np.arange(lags_BPT_min, len(Q_BPT), i_LBT_s, dtype=int)
        P_value_lb = 1 - stats.chi2.cdf(Q_LBT[i_LBT_s - 1], DoF_BPT[i_DoF_LBT])

        # Q_LBT_selected = [Q_LBT[i_inside_1 - 1] for i_inside_1 in element_LBT]
        """
        print(
            "P-value of Ljung and Box test results for m=",
            i_LBT_s,
            ":",
            P_value_lb,
        )
        i_DoF_LBT = i_DoF_LBT + 1
        """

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

    """
    ### Plot parameters ###
    count_ = np.arange(0, counter_loop)
    # ------------------------------------------------------------
    # ------------------------------------------------------------
    position_1 = res_par0_bef
    plt.subplot(2, 2, 1)
    plt.plot(
        count_, position_1, "bo", label=r"Estimated $\alpha$ before change", markersize=3
    )
    plt.axhline(alpha[0], color="red", linestyle="-", label=r"True $\alpha$ before change")
    # plt.xlim([0, T])
    # plt.ylim([OF0 - 5, np.max(OF_plot) + 5])
    # plt.xlabel("Iteration")
    # plt.ylabel("Value")
    plt.legend()
    
    # ------------------------------------------------------------
    # ------------------------------------------------------------
    position_2 = res_par0_aft
    plt.subplot(2, 2, 2)
    plt.plot(
        count_, position_2, "bo", label=r"Estimated $\alpha$ after change", markersize=3
    )
    plt.axhline(alpha[1], color="red", linestyle="-", label=r"True $\alpha$ after change")
    # plt.xlim([0, T])
    # plt.ylim([OF0 - 5, np.max(OF_plot) + 5])
    # plt.xlabel("Iteration")
    # plt.ylabel("Value")
    plt.legend()
    # ------------------------------------------------------------
    # ------------------------------------------------------------
    
    position_3 = res_par1_bef
    plt.subplot(2, 2, 3)
    plt.plot(
        count_, position_3, "bo", label=r"Estimated $\beta$ before change", markersize=3
    )
    plt.axhline(beta[0], color="red", linestyle="-", label=r"True $\beta$ before change")
    # plt.xlim([0, T])
    # plt.ylim([OF0 - 5, np.max(OF_plot) + 5])
    # plt.xlabel("Iteration")
    # plt.ylabel("Value")
    plt.legend()
    # ------------------------------------------------------------
    # ------------------------------------------------------------
    
    position_4 = res_par1_aft
    plt.subplot(2, 2, 4)
    plt.plot(
        count_, position_4, "bo", label=r"Estimated $\beta$ after change", markersize=3
    )
    plt.axhline(beta[1], color="red", linestyle="-", label=r"True $\beta$ after change")
    # plt.xlim([0, T])
    # plt.ylim([OF0 - 5, np.max(OF_plot) + 5])
    # plt.xlabel("Iteration")
    # plt.ylabel("Value")
    plt.legend()
    # plt.show()
    # ------------------------------------------------------------
    # ------------------------------------------------------------
    """

    ### Plot time series ###
    # plt.figure(dpi=720)
    time = np.arange(0, T)

    plt.plot(time, y_plot, linewidth=1, label=r"Simulated data")
    plt.plot(time, y, label=r"Fitted model", linewidth=1, color="red")
    y_0_change_future_ols_plot = np.hstack(
        (
            np.reshape(y_0_change[0: start_lag + 1], -1),
            np.reshape(y_0_change_future_ols, -1),
        )
    )
    # ci_0 = 1.960 * np.std(y_0_change_future_ols_plot) / np.mean(y_0_change_future_ols_plot)
    ci_0 = 1.960 * np.std(y_0_change_future_ols_plot)
    y_0_change_future_ols_lower_plot = y_0_change_future_ols_plot - ci_0
    y_0_change_future_ols_upper_plot = y_0_change_future_ols_plot + ci_0

    y_1_change_future_ols_plot = np.hstack(
        (
            np.reshape(y_1_change[0: start_lag + 1], -1),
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

    #leg = plt.legend()
    #for legobj in leg.legendHandles:
    #    legobj.set_linewidth(2.0)
    #plt.xlim([0, T])
    # plt.show()
    # plt.xlabel("Time")
    # plt.ylabel("Time Series")

    ### Plot time series ###
    # plt.figure(dpi=720)

    # plt.xlabel("Time")
    # plt.ylabel("Time Series")

    ### Plot histogram ###
    # plt.figure(dpi=720)
    P_Mu = list(filter(lambda x: x > 0, Mu))
    labels, counts = np.unique(P_Mu, return_counts=True)
    plt.bar(labels, counts, align="center")
    plt.xlim([0, T])
    plt.xlabel("Estimated location")
    plt.ylabel("Frequency")
    plt.axvline(x=tau_change, c="r", linestyle="--", linewidth=1)
    # plt.show()

    ######## Mean Squared Error (MSE) ########

    #print("Mean Squared Error (MSE)", (1 / len(P_Mu)) * np.sum((P_Mu - tau_change) ** 2))

    ### Plot histogram ###

    """
    ### two-sample Kolmogorov-Smirnov test ###
    # Using this test, we can check two samples
    #  have the same distribution or not
    
    
    KS_var = 0
    KS_data = np.random.normal(tau_change, KS_var, Num)
    KS_data = np.rint(KS_data)
    Mu_numpy = np.array(Mu)
    Mu_numpy = np.reshape(Mu_numpy[0 : len(Mu)], -1)
    p_value_KS = stats.ks_2samp(KS_data, Mu_numpy).pvalue
    print("Kolmogorov-Smirnov p-value:", p_value_KS)
    
    if p_value_KS < 0.01:
        print("Kolmogorov-Smirnov: probably different distributions")
    else:
        print("Kolmogorov-Smirnov: probably the same distribution")
    
    
    ### t test for normality ###
    # In this test, we check that
    # the mean of the founded data
    # is the same as the true location or not
    
    
    t_test_var = 0
    t_test_data = np.random.normal(tau_change, t_test_var, Num)
    t_test_data = np.rint(t_test_data)
    
    
    stat, p_value_t_test = ttest_ind(t_test_data, Mu)
    print("t-test p-value:", p_value_t_test)
    
    if p_value_t_test < 0.05:
        print("t-test: probably different distributions")
    else:
        print("t-test: probably the same distribution")
    
    """
    """"
    ### Plot box-plot ###
    
    
    
    def get_box_plot_data(labels, bp):
        rows_list = []
    
        for i in range(len(labels)):
            dict1 = {}
            dict1["label"] = labels[i]
            dict1["lower_whisker"] = bp["whiskers"][i * 2].get_ydata()[1]
            dict1["lower_quartile"] = bp["boxes"][i].get_ydata()[1]
            dict1["median"] = bp["medians"][i].get_ydata()[1]
            dict1["upper_quartile"] = bp["boxes"][i].get_ydata()[2]
            dict1["upper_whisker"] = bp["whiskers"][(i * 2) + 1].get_ydata()[1]
            rows_list.append(dict1)
    
        return pd.DataFrame(rows_list)
    
    
    """
    """
    if not P_Mu:
        print("No change is detected.")
    else:
        data = np.array(P_Mu)[0:, 0]
    """
    """
        # labels = ["Algorithm 1"]
        # plt.xlabel("Algorithm No")
        # plt.ylabel("Estimated locations")
        plt.subplot(3, 1, 3)
        # bp = plt.boxplot([data], labels=labels, vert=False)
        bp = plt.boxplot([data], vert=False)
        plt.xlim([0, T])
        # print(get_box_plot_data(labels, bp))
        
    
    """

    ### Plot box-plot of importance sampling distribution###
    # plt.figure(dpi=720)
    data_bp = np.zeros((counter_loop, M))

    for OFF_bp_i in range(0, counter_loop):

        data_bp[OFF_bp_i] = OFF_bp[OFF_bp_i].flatten()

    ax = plt.subplot(111)
    for i____1 in range(counter_loop):
        ax.boxplot(data_bp[i____1], positions=[i____1])

    plt.xlabel("Iteration", fontsize=20)
    plt.title("box-plot of importance sampling distribution", fontsize=16)
    # plt.show()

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

    """
    ### Plot histogram ###
    
    plt.hist(residual, density=True, bins=30)  # density=False would make counts
    plt.ylabel("Probability")
    plt.xlabel("Data")
    q25, q75 = np.percentile(residual, [25, 75])
    bin_width = 2 * (q75 - q25) * len(residual) ** (-1 / 3)
    bins = round((residual.max() - residual.min()) / bin_width)
    print("Freedman Diaconis number of bins:", bins)
    plt.hist(residual, bins=bins)
    #plt.show()
    """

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
    
    with pd.ExcelWriter(path_1 + csv_name+".xlsx") as writer:  # doctest: +SKIP
    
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

        # FIX 9: run time
        pd.DataFrame({"seconds": run_time_excel, "CE iterations": ce_iter_excel}).to_excel(writer, sheet_name="run time")
        pd.DataFrame({"replications": [len(run_time_excel)], "total seconds": [float(np.sum(run_time_excel))], "mean seconds": [float(np.mean(run_time_excel))], "std seconds": [float(np.std(run_time_excel))], "mean CE iterations": [float(np.mean(ce_iter_excel))]}).to_excel(writer, sheet_name="run time summary")
    mean_dep_index_for_csv=mean_dep_index_for_csv+1   
    