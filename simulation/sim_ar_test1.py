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
import os
from time import perf_counter as _perf_counter  # FIX 5
import statsmodels.api as sm
import pylab
import scipy.stats as stats
from scipy.stats import chisquare
from scipy.stats import ttest_ind
import pandas as pd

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
#   Part 1: number of replications and output folder.  Always active.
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
path_1 = "results/AR/"
                                        # folder for the Excel files (created if it does not exist; keep the / at the end)

# ===== Part 2: one block ON, the others OFF ===========================================
"""
# ============================== BLOCK 1 ==============================
# --------------------------------------------------------------------------------------
# T = 100, change at 60   |   change in the MEAN: 0 -> each value in after_values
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
"""

# --------------------------------------------------------------------------------------
# T = 200, change at 120   |   change in the MEAN: 0 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 200                                 # length of the series
tau_change = np.array([120])            # location of the change
change_in = "mean"                      # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.3                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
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
after_values = [-0.3, 0, 0.3, 0.6, 0.9]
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
after_values = [-0.3, 0, 0.3, 0.6, 0.9]
"""                                        # values of PHI AFTER the change; one Excel file per value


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
after_values = [-0.3, 0, 0.3, 0.6, 0.9]
                                        # values of PHI AFTER the change; one Excel file per value
"""

# ============================== BLOCK 7 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 100, change at 60   |   change in SIGMA: 0.5 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 100                                 # length of the series
tau_change = np.array([60])             # location of the change
change_in = "sigma"                     # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.3                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [0.1, 0.3, 0.5, 0.7, 0.9]
                                        # values of SIGMA AFTER the change; one Excel file per value
"""

# ============================== BLOCK 8 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 200, change at 120   |   change in SIGMA: 0.5 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 200                                 # length of the series
tau_change = np.array([120])            # location of the change
change_in = "sigma"                     # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.3                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [0.1, 0.3, 0.5, 0.7, 0.9]
                                        # values of SIGMA AFTER the change; one Excel file per value
"""

# ============================== BLOCK 9 ==============================
"""
# --------------------------------------------------------------------------------------
# T = 300, change at 180   |   change in SIGMA: 0.5 -> each value in after_values
# --------------------------------------------------------------------------------------
T = 300                                 # length of the series
tau_change = np.array([180])            # location of the change
change_in = "sigma"                     # the parameter that changes: "mean", "phi" or "sigma"
mean_before = 0                         # MEAN (intercept) before the change
phi_before = 0.3                        # PHI (AR coefficient) before the change
sigma_before = 0.5                      # SIGMA (error std) before the change
after_values = [0.1, 0.3, 0.5, 0.7, 0.9]
                                        # values of SIGMA AFTER the change; one Excel file per value

"""
# ============================== BLOCK 10 ==============================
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

# ============================== BLOCK 11 ==============================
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

# ============================== BLOCK 12 ==============================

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


# ===== end of the SETTINGS section ====================================================

try:
    T, tau_change
except NameError:
    raise SystemExit("No settings block is ON. Switch one block on in Part 2 of the SETTINGS section.")
os.makedirs(path_1, exist_ok=True)

# file names: every file starts with T=..., e.g. T=100_AR_mean_0_to_0.3
Deltas_range_alpha = list(after_values)
Deltas_range_alpha_ind = ["%g" % v for v in after_values]
_file_word = {"mean": "mean", "phi": "beta", "sigma": "sigma"}[change_in]
_before_value = {"mean": mean_before, "phi": phi_before, "sigma": sigma_before}[change_in]
csv_name_file = "T=%d_AR_%s_%g_to_" % (T, _file_word, _before_value)
output_names = [csv_name_file + _lab for _lab in Deltas_range_alpha_ind]
print("Settings: T =", T, "| change at", int(tau_change[0]), "| replications:", Num)
print("Excel files:", [_n + ".xlsx" for _n in output_names])
print("Folder:", path_1)



### Initial values for 1 change point ###
N = 1  # The number of the change points





########################################################################################################
########################################################################################################
########################################################################################################
########################################################################################################
########################################################################################################















########################################################################################################
########################################################################################################
########################################################################################################
########################################################################################################
########################################################################################################


#################################################
### Initial values for generating time series ###
#################################################







alpha_index_for_csv=0

#beta_index_for_csv=0

#sigma_index_for_csv=0

for alpha_index in Deltas_range_alpha: 
    #for beta_index in Deltas_range_beta: 
    #for sigma_index in Deltas_range_sigma: 


        
        # values before and after the change, from the active SETTINGS block


        
        alpha = np.array([mean_before, mean_before], dtype=float)


        
        beta = np.array([phi_before, phi_before], dtype=float)


        
        sigma_ts = np.array([sigma_before, sigma_before], dtype=float)


        
        if change_in == "mean":


        
            alpha[1] = alpha_index


        
        elif change_in == "phi":


        
            beta[1] = alpha_index


        
        elif change_in == "sigma":


        
            sigma_ts[1] = alpha_index


        
        else:


        
            raise SystemExit('change_in must be "mean", "phi" or "sigma"')
        #alpha_index_for_csv=0
        #beta_index_for_csv=0
        #sigma_index_for_csv
        
        Reject_num=0
        
        run_time_excel = []  # FIX 5: seconds per replication
        
        ce_iter_excel = []   # FIX 5: cross-entropy iterations per replication
        #sigma_ts =np.array([1, sigma_index])
        
        
        #csv_name = "alpha_1_to_"+ Deltas_range_alpha_ind[alpha_index_for_csv]+"_beta_0.1_to_"+Deltas_range_beta_ind[beta_index_for_csv]
        csv_name = output_names[alpha_index_for_csv]
        #csv_name = "beta_0.1_to_"+ Deltas_range_beta_ind[beta_index_for_csv]
        
        
        ############# Record parameters in excel ################
        
        alpha_excel = np.zeros((Num))
        beta_excel = np.zeros((Num))
        sigma_ts_excel = np.zeros((Num))
        
        
        # x_org[0] = alpha[0] / (1 - beta[0])  # Starting point in the time series
        p = 1  # Order of autoregressive model
        tau = tau_change
        
        ## Starting point ##
        # init_mu = np.array([T / 2])
        init_mu = np.array([T / 2])
        init_sigma2 = np.array([(T / (2 * 1.96))]) ** 2
        
        ########################################################
        start_lag = p
        cp_counter = []
        cp_counter_v = []
        C1 = np.zeros((M, N))
        C = np.zeros((M, N))
        c = np.zeros((M, N))
        OFF = np.zeros((M, 1))
        s = np.zeros((N, M))
        elite_matrix = np.zeros((M_elite, N))
        elite_indexes = []
        OFF_s = []
        Mu = []
        LLog = np.zeros((N + 1))
        mean_ts1 = np.zeros((N + 1))
        mean_i_s = []
        var_i_s = []
        OFF_bp = []
        TSNR_bef = []
        TSNR_aft = []
        SNR = []
        P_value_vr_mean = []
        
        cp_counter_success_v = []
        
        Matrix_x = np.zeros((T, Num))
        Matrix_x_real = np.zeros((T, Num))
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
        k_BPT = 1  # Dimension of the time series
        
        
        ### Log Likelihood function ###
        def log_lh(n, p, sigma, ts, mean_ts):
        
            return (-(n - p) / 2) * (math.log(2 * math.pi * (sigma ** 2))) - (
                (1 / (2 * (sigma ** 2))) * np.sum((ts - mean_ts) ** 2)
            )
        
        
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
                    len(x[(int(tauful[j1 + j1])): (int(tauful[j1 + j1 + 1]))]),
                    p,
                    np.std(
                        x_org[(int(tauful[j1 + j1])): (int(tauful[j1 + j1 + 1]))]
                        - x[(int(tauful[j1 + j1])): (int(tauful[j1 + j1 + 1]))]
                    ),
                    x_org[(int(tauful[j1 + j1])): (int(tauful[j1 + j1 + 1]))],
                    x[(int(tauful[j1 + j1])): (int(tauful[j1 + j1 + 1]))],
                )
        
            return -sum(LLog) + penalty1
        
        
        ### Pause function ###
        """
        def pause(
            massage="press any key to continue",
        ):  # this function will pause the script with a default massage or a custome one.
            print(massage)
            os.system("pause >NULL")  # this will pause untill any key is pressed.
            return 0
        """
        
        ########################################################
        
        
        ### Cross-Entropy Algorithm ###
        #start_time = time.time()
        for i1 in range(0, Num):
        
            mu = np.zeros((N))
        
            ### Generating an AR process with 1 change point ###
            # np.broadcast(x_org)
            x = np.zeros(T)
            x_org = np.zeros(T)
            x1 = np.zeros(int(tau[0]))
            
            x1[0] = (alpha[0]) / (1 - beta[0])
            x2 = np.zeros(int(T - tau[0]))
            x2[0] = (alpha[1]) / (1 - beta[1])
            eps1 = np.random.normal(0.0, sigma_ts[0], int(tau[0]) + 2)
            eps2 = np.random.normal(0.0, sigma_ts[1], int((T - tau[0])))
        
            for i11 in range(1, int(tau[0])):
        
                x1[i11] = alpha[0] + beta[0] * x1[i11 - 1] + eps1[i11 - 1]
        
            for i12 in range(1, int((T - tau[0]))):
        
                x2[i12] = alpha[1] + beta[1] * x2[i12 - 1] + eps2[i12 - 1]
        
            x_plot = np.concatenate((x1, x2))
            x_org = np.concatenate((x1, x2))
        
            Matrix_x_real[:, i1] = np.transpose(x_plot)
        
            ## Objective function for 0 change point ##
            # mean_ts0 = sum(x_org) / len(x_org)
            # LLog0 = log_lh(
            #    len(x_org),
            #    p,
            #    sigma_ts[0],
            #    x_org,
            #    mean_ts0,
            # )
            # OF0 = -(LLog0)
        
            x = x_org
            ## Step1: Set initial values of mean and variance for one change point ##
            _t0 = _perf_counter()  # FIX 5: timing starts once the series has been simulated
            _ce_iter = 0
            mu = init_mu.copy()  # FIX 1: fresh start for every replication
            sigma2 = init_sigma2.copy()  # FIX 1
            norm_error = np.linalg.norm(
                mu - sigma2, ord=2) ** 2  # initial point for norm
            residual_sum = 1000  # initial point for residual error
        
            ### Step 2 ###
            # while np.max(sigma2) > epsilon:
            res_par0_bef = []
            res_par1_bef = []
            res_par0_aft = []
            res_par1_aft = []
            counter_loop = 0
        
            std_fit = np.zeros((1))
            mean_ts_fit = np.zeros((N + 1))
        
            x_change_past = x_org[start_lag:-1]
            x_change_future = x_org[(start_lag + 1):]
        
            x_change_future = np.reshape(x_change_future, (len(x_change_future), 1))
            x_change_past_reshape = np.hstack(
                (np.reshape(x_change_past, (len(x_change_past), 1)))
            )
            x_change_past_reshape = sm.add_constant(x_change_past_reshape)
        
            ### Fit and summary ###
            model = sm.OLS(x_change_future, x_change_past_reshape)
            results = model.fit()
        
            x_fitted = np.dot(
                x_change_past_reshape,
                (np.reshape(results.params, (len(results.params), 1))),
            )
        
            x_fitted_new = np.hstack(
                (np.reshape(x_org[0: start_lag + 1], -1), np.reshape(x_fitted, -1))
            )




            
            OF0 = (
                -log_lh(
                    len(x_fitted_new),
                    p,
                    np.std(x_org - x_fitted_new),
                    x_org,
                    x_fitted_new,
                )
                # FIX 2: removed "+ 1.5*N*log(T)"; the no-change model has no change point
            )
            
            # while (norm_error > epsilon) and (residual_sum > res_error):
            while norm_error > epsilon:
                _ce_iter += 1  # FIX 5
                for i4 in range(0, N):
                    myclip_a = 5
                    myclip_b = T - 5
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
        
                #########################################################
        
                # OF0 = -(LLog0) + (0.5 * np.log(T))
        
                ### Step 4 ###
                for i5 in range(0, M):
        
                    x = np.zeros((len(x_org)))
                    x = x_org
        
                    x_before_change = x[0: int(c[i5, 0]) + 1]
        
                    x_before_change_past = x_before_change[start_lag:-1]
                    x_before_change_future = x_before_change[(start_lag + 1):]
        
                    x_before_change_future = np.reshape(
                        x_before_change_future, (len(x_before_change_future), 1)
                    )
                    x_before_change_past_reshape = np.hstack(
                        (np.reshape(x_before_change_past, (len(x_before_change_past), 1)))
                    )
                    x_before_change_past_reshape = sm.add_constant(
                        x_before_change_past_reshape)
        
                    ### Fit and summary ###
                    model_before = sm.OLS(x_before_change_future,
                                        x_before_change_past_reshape)
                    results_before = model_before.fit()
        
                    x_fitted_before = np.dot(
                        x_before_change_past_reshape,
                        (np.reshape(results_before.params, (len(results_before.params), 1))),
                    )
        
                    x_fitted_before_new = np.hstack(
                        (
                            np.reshape(x_org[0: start_lag + 1], -1),
                            np.reshape(x_fitted_before, -1),
                        )
                    )

                    


        
                    ### After ###
        
                    x_after_change = x[int(c[i5, 0]) + 1:]
        
                    x_after_change_past = x_after_change[start_lag:-1]
                    x_after_change_future = x_after_change[(start_lag + 1):]
        
                    x_after_change_future = np.reshape(
                        x_after_change_future, (len(x_after_change_future), 1)
                    )
                    x_after_change_past_reshape = np.hstack(
                        (np.reshape(x_after_change_past, (len(x_after_change_past), 1)))
                    )
                    x_after_change_past_reshape = sm.add_constant(
                        x_after_change_past_reshape)
                    ### Fit and summary ###
                    model_after = sm.OLS(x_after_change_future,
                                        x_after_change_past_reshape)
                    results_after = model_after.fit()
        
                    # eps_after = np.random.normal(0.0, sigma_ts[1], len(x_after_change_past))
                    # eps_after = np.reshape(eps_after, (len(x_after_change_past), 1))
                    # x_fitted_after = np.zeros(T - int(np.round(mu)))
        
                    # x_fitted_after[0] = results_after.params[0] / (1 - results_after.params[1])
        
                    x_fitted_after = np.dot(
                        x_after_change_past_reshape,
                        (np.reshape(results_after.params, (len(results_after.params), 1))),
                    )
        
                    x_fitted_after_new = np.hstack(
                        (
                            np.reshape(x_org[int(c[i5, 0]) + start_lag + 1], -1),
                            np.reshape(x_fitted_after, -1),
                        )
                    )

                 
        
                    x = np.hstack(
                        (
                            np.reshape(x[0: start_lag + 1], -1),
                            np.reshape(x_fitted_before, -1),
                            np.reshape(
                                x[int(c[i5, 0]) + 1: (int(c[i5, 0] + 1) + start_lag + 1)],
                                -1,
                            ),
                            np.reshape(x_fitted_after, -1),
                        )
                    )
        
                    """
                    
                    print("1",len(x[0:(int(c[i5, 0]))]))
                    
                    print("2", np.std(
                            x_org[0:(int(c[i5, 0])) ]
                            - x[0:int(c[i5, 0]) ]
                        ))
                    
                    print("3", len(x_org[0:(int(c[i5, 0]))]))
                    
                    print("4",len(x[0:(int(c[i5, 0]))]))
                    
                    print("5",len(x[(int(c[i5, 0])) :T]))
                    
                    print("6", np.std(
                            x_org[(int(c[i5, 0])) : (int(T))]
                            - x[int(c[i5, 0]) : (int(T))]
                        ))
                    
                    print("7", len(x_org[(int(c[i5, 0])) : (int(T))]))
                    
                    print("8",len(x[(int(c[i5, 0])) : (int(T))]))
                    
                    
                    print()
                    
                    """
        
                    #OFF[i5] = OF(N, c[i5], p, T)

                    tau1 = np.hstack([int(c[i5, 0]), T])
                    tau0 = np.hstack([0, int(c[i5, 0])])
                    taudif = np.array(tau1 - tau0)

                    penalty1 = ((1.5 * N * np.log(T))) + \
                            (0.5 * sum(np.log(taudif)))

                    OFF[i5] = OF(N, c[i5], p, T)
        
                OFF_stack = np.stack(OFF)
        
                OFF_tr = np.transpose(OFF_stack)
        
                ordered_indices = np.argsort(OFF_tr)  # Vector of ordered indices
                # Vector of elite indices
                elite_indices_m = ordered_indices[0][0:M_elite]
                elite_amounts = np.take(c, elite_indices_m)  # Vector of elite values
        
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
        
                norm_vector_2 = np.array([mu, sigma2])
                norm_1_array = (
                    (weight * (sum(elite_amounts) / Num_M_elite)) + ((1 - weight) * mu) - mu
                )  # first array of the norm2
        
                mu = (weight * (sum(elite_amounts) / Num_M_elite)) + (
                    (1 - weight) * mu
                )  # elite mean
        
                norm_2_array = (
                    weight * (sum((elite_amounts - mu) ** 2) / Num_M_elite)
                    + ((1 - weight) * sigma2)
                    - sigma2
                )  # second array of the norm2
        
                sigma2 = weight * (sum((elite_amounts - mu) ** 2) / Num_M_elite) + (
                    (1 - weight) * sigma2
                )  # elite variance
        
                norm_vector_1 = np.array([norm_1_array, norm_2_array])
                norm_error = (np.linalg.norm(norm_vector_1, ord=2) ** 2) / (
                    np.linalg.norm(norm_vector_2, ord=2) ** 2
                )
        
            # if (int(np.round(mu)) > start_lag + p + 1) and (
            #    int(np.round(mu)) < T - (start_lag + p + 1)
            # ):
            change_valid = bool((mu[0] > start_lag + p + 1) and (mu[0] < T - (start_lag + p + 1)))
            if change_valid:
                ###################################################
                ######## Fitting the AR(1) model to data ##########
                ###################################################
        
                ### Before ###
                x_new = np.zeros(len(x_org))
                std_bef_aft_new = np.zeros((N + 1))
                mean_ts_new = np.zeros((N + 1))
                x_new = x_org
        
                x_before_change_new = x_new[0: int(mu[0]) + 1]
        
                x_before_change_past_new = x_before_change_new[start_lag:-1]
                x_before_change_future_new = x_before_change_new[(start_lag + 1):]
        
                x_before_change_future_new = np.reshape(
                    x_before_change_future_new, (len(x_before_change_future_new), 1)
                )
                x_before_change_past_reshape_new = np.hstack(
                    (np.reshape(x_before_change_past_new, (len(x_before_change_past_new), 1)))
                )
                x_before_change_past_reshape_new = sm.add_constant(
                    x_before_change_past_reshape_new
                )
        
                ### Fit and summary ###
                model_before_new = sm.OLS(
                    x_before_change_future_new, x_before_change_past_reshape_new
                )
                results_before_new = model_before_new.fit()

         
        
                # eps_before = np.random.normal(0.0, sigma_ts[0], len(x_before_change_past))
                # eps_before = np.reshape(eps_before, (len(x_before_change_past), 1))
                # x_fitted_before = np.zeros(int(np.round(mu)) + 1)
                # x_fitted_before = np.zeros(int(np.round(mu)))
        
                # x_fitted_before[0] = results_before.params[0] / (
                #    1 - results_before.params[1]
                # )
        
                x_fitted_before_new = np.dot(
                    x_before_change_past_reshape_new,
                    (
                        np.reshape(
                            results_before_new.params, (len(
                                results_before_new.params), 1)
                        )
                    ),
                )
        
                """
                for i11 in range(1, int(np.round(mu) + 1)):
        
                    x_fitted_before[i11] = (
                        results_before.params[0]
                        + (results_before.params[1] * x_fitted_before[i11 - 1])
                    )
                """
                ### After ###
        
                x_after_change_new = x_new[int(mu[0]) + 1:]
        
                x_after_change_past_new = x_after_change_new[start_lag:-1]
                x_after_change_future_new = x_after_change_new[(start_lag + 1):]
        
                x_after_change_future_new = np.reshape(
                    x_after_change_future_new, (len(x_after_change_future_new), 1)
                )
                x_after_change_past_reshape_new = np.hstack(
                    (np.reshape(x_after_change_past_new, (len(x_after_change_past_new), 1)))
                )
                x_after_change_past_reshape_new = sm.add_constant(
                    x_after_change_past_reshape_new
                )
                ### Fit and summary ###
                model_after_new = sm.OLS(
                    x_after_change_future_new, x_after_change_past_reshape_new
                )
                results_after_new = model_after_new.fit()
        
                # eps_after = np.random.normal(0.0, sigma_ts[1], len(x_after_change_past))
                # eps_after = np.reshape(eps_after, (len(x_after_change_past), 1))
                # x_fitted_after = np.zeros(T - int(np.round(mu)))
        
                # x_fitted_after[0] = results_after.params[0] / (1 - results_after.params[1])
        
                x_fitted_after_new = np.dot(
                    x_after_change_past_reshape_new,
                    (np.reshape(results_after_new.params, (len(results_after_new.params), 1))),
                )

                
                

               
                x_new = np.hstack(
                    (
                        np.reshape(x_new[0: start_lag + 1], -1),
                        np.reshape(x_fitted_before_new, -1),
                        np.reshape(
                            x_new[int(mu[0]) + 1: (int(mu[0] + 1) + start_lag + 1)],
                            -1,
                        ),
                        np.reshape(x_fitted_after_new, -1),
                    )
                )
        
                Matrix_x[:, i1] = np.transpose(x_new)
        
                x = x_new  # FIX 3: the test below must use this refitted model
                # x = np.hstack((x_fitted_before, x_fitted_after))
                residual_sum = sum(abs(x_new - x_org))
                """
                res_par0_bef.append(results_before.params[0])
                res_par1_bef.append(results_before.params[1])
                res_par0_aft.append(results_after.params[0])
                res_par1_aft.append(results_after.params[1])
                """
        
                # std_bef_aft_new[0] = np.std(
                #    x_new[0 : int(np.round(mu)) + 1] - x_fitted_before_new
                # )
        
                std_bef_aft_new[0] = np.std(
                    x_org[0: int(mu[0]) + 1] - x_new[0: int(mu[0]) + 1])
        
                mean_ts_new[0] = results_before_new.params[0]
        
                # std_bef_aft_new[1] = np.std(x_new[int(np.round(mu)) + 1 :] - x_fitted_after_new)
                std_bef_aft_new[1] = np.std(x_org[int(mu[0]) + 1:] - x_new[int(mu[0]) + 1:])
        
                mean_ts_new[1] = results_after_new.params[0]
        
            if (not change_valid) or (OF(N, int(mu[0]), p, T) > OF0):
                mu = np.array([-1])

            
                        
                
        
                # alpha_excel[i1]=results.params[0]
                # beta_excel[i1]=results.params[1]
                # sigma_ts_excel=np.std(x_fitted_new-x_org)
        
                alpha_excel[i1] = alpha[1]
                beta_excel[i1] = beta[1]
                sigma_ts_excel[i1] = sigma_ts[1]
        
            else:

                Reject_num=Reject_num+1
        
                alpha_excel[i1] = results_after_new.params[0]
                beta_excel[i1] = results_after_new.params[1]
                sigma_ts_excel[i1] = np.std(x_fitted_after_new-x_after_change_new)
        
            run_time_excel.append(_perf_counter() - _t0)  # FIX 5
        
            ce_iter_excel.append(_ce_iter)
        
            counter_loop = counter_loop + 1
            # print("Importance sampling:", s)
            # pause()
            # print("variance:", sigma2)
            # print("mu:", mu)
            # pause()
        
            residual = x - x_org  # residual
        
            ### Plot time series ###
            #time = np.arange(0, T)
            #plt.plot(time, x_org, label=r"Simulated data")
            #plt.plot(time, x, label=r"Fitted model", color="orange")
            #leg = plt.legend(prop={"size": 8})
            #for legobj in leg.legendHandles:
            #    legobj.set_linewidth(2.0)
            #plt.xlim([0, T])
            # plt.xlabel("Time")
            # plt.ylabel("Time Series")
            # plt.show()
            # print("Signal to noise ratio is:", signaltonoise(x, axis=0, ddof=0))
        
            x_bef = np.hstack(
                (np.reshape(x[0: start_lag + 1], -1), np.reshape(x_fitted_before, -1))
            )
        
            x_aft = np.hstack(
                (
                    np.reshape(
                        x[int(mu[0]) + 1: (int(mu[0] + 1) + start_lag + 1)],
                        -1,
                    ),
                    np.reshape(x_fitted_after, -1),
                )
            )
        
            TSNR_ind_bef = 10 * np.log(
                np.sum((x_bef - np.mean(x_bef)) ** 2) / (np.sum(np.std(x_bef) ** 2))
            )
            TSNR_bef.append(TSNR_ind_bef)
        
            TSNR_ind_aft = 10 * np.log(
                np.sum((x_aft - np.mean(x_aft)) ** 2) / (np.sum(np.std(x_aft) ** 2))
            )
            TSNR_aft.append(TSNR_ind_aft)
        
            SNR_ind = 10 * np.log(
                np.sum((x - np.mean(x)) ** 2)
                / (np.sum(np.std(x_bef) ** 2) + np.sum(np.std(x_aft) ** 2))
            )
        
            SNR.append(SNR_ind)
        
            ## Objective function for 0 change point ##
        
            Mu.append(math.ceil(mu[0]) + start_lag + 1 if mu[0] > 0 else -1)  # FIX 4: was math.ceil(mu)
            # Mu.append(mu)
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
        
            DoF_BPT.append((k_BPT ** 2) * (i_DoF - p_BPT - q_BPT))  # Degree of freedom
        
        P_value_bp_total = []
        counter_bp = np.zeros((len(lags_BPT)))
        
        i_DoF_BPT = 0
        for i_BPT_s in lags_BPT:
        
            element_BPT = np.arange(lags_BPT_min, len(Q_BPT), i_BPT_s, dtype=int)
            P_value_bp = 1 - stats.chi2.cdf(Q_BPT[i_BPT_s - 1], DoF_BPT[i_DoF_BPT])
        
            # Q_BPT_selected = [Q_BPT[i_inside - 1] for i_inside in element_BPT]
        
            print(
                "P-Value of Box and Pierce test results for m=",
                i_BPT_s,
                ":",
                P_value_bp,
            )
        
            i_DoF_BPT = i_DoF_BPT + 1
        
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
        
            print(
                "P-value of Ljung and Box test results for m=",
                i_LBT_s,
                ":",
                P_value_lb,
            )
        
            i_DoF_LBT = i_DoF_LBT + 1
        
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
        
        ## Counting the number of 0 ans 1 ##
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
        #time = np.arange(0, T)
        #plt.subplot(2, 1, 1)
        
        #plt.plot(time, x_plot, label=r"Simulated data")
        #plt.plot(time, x, label=r"Fitted model", color="orange")
        #leg = plt.legend()
        #for legobj in leg.legendHandles:
        #    legobj.set_linewidth(2.0)
        #plt.xlim([0, T])
        # plt.xlabel("Time")
        # plt.ylabel("Time Series")
        
        
        ### Plot histogram ###
        P_Mu = list(filter(lambda x: x > 0, Mu))
        labels, counts = np.unique(P_Mu, return_counts=True)
        plt.subplot(2, 1, 2)
        plt.bar(labels, counts, align="center")
        plt.xlim([0, T])
        # plt.xlabel("Estimated location")
        # plt.ylabel("Frequency")
        plt.axvline(x=tau_change, c="r", linestyle="--", linewidth=1)
        # plt.show()
        
        ######## Mean Squared Error (MSE) ########
        
        print("Mean Squared Error (MSE)", (1 / max(len(P_Mu), 1))
            * np.sum((P_Mu - tau_change) ** 2))
        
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
        print()
        if p_value_t_test < 0.05:
            print("t-test: probably different distributions")
        else:
            print("t-test: probably the same distribution")
        
        
        """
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
        """
        if not P_Mu:
            print("No change is detected.")
        else:
            data = np.array(P_Mu)[0:, 0]
        
            # labels = ["Algorithm 1"]
            # plt.xlabel("Algorithm No")
            # plt.ylabel("Estimated locations")
            plt.subplot(3, 1, 3)
            # bp = plt.boxplot([data], labels=labels, vert=False)
            bp = plt.boxplot([data], vert=False)
            plt.xlim([0, T])
            # print(get_box_plot_data(labels, bp))
            
        
        """
        """
        
        ### Plot box-plot of importance sampling distribution###
        data_bp = np.zeros((counter_loop, M))
        
        
        for OFF_bp_i in range(0, counter_loop):
        
            data_bp[OFF_bp_i] = OFF_bp[OFF_bp_i].flatten()
        
        
        ax = plt.subplot(111)
        for i____1 in range(counter_loop):
            ax.boxplot(data_bp[i____1], positions=[i____1])
        
        plt.xlabel("Iteration", fontsize=26)
        plt.title("box-plot of importance sampling distribution", fontsize=26)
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
        """
        plt.hist(residual, density=True, bins=30)  # density=False would make counts
        plt.ylabel("Probability")
        plt.xlabel("Data")
        q25, q75 = np.percentile(residual, [25, 75])
        bin_width = 2 * (q75 - q25) * len(residual) ** (-1 / 3)
        bins = round((residual.max() - residual.min()) / bin_width)
        print("Freedman–Diaconis number of bins:", bins)
        plt.hist(residual, bins=bins)
        plt.show()
        """
        
        
        #### Write data in excel ####
        
        
        data_excel = np.zeros(Num)
        
        for i_data_excel in range(0, Num):
        
            if Mu[i_data_excel] > 0:
        
                data_excel[i_data_excel] = Mu[i_data_excel]
        
        
      
        
        # Record detected locations of the change
        example_1 = pd.DataFrame(data=data_excel, columns=["column1"])
        
        # Record fitted model data
        example_2 = pd.DataFrame(Matrix_x)
        
        
        # Record simulated time seris data
        example_3 = pd.DataFrame(Matrix_x_real)
        
        # Record the parameters of the model
        alpha_excel = np.transpose(np.matrix(alpha_excel))
        beta_excel = np.transpose(np.matrix(beta_excel))
        sigma_ts_excel = np.transpose(np.matrix(sigma_ts_excel))
        
        Parameter_Matrix = np.hstack([alpha_excel, beta_excel, sigma_ts_excel])
        
        example_4 = pd.DataFrame(data=Parameter_Matrix, columns=[
                                "alpha", "beta", "sigma"])
        

        example_5 = pd.DataFrame([Reject_num], columns=["rejection rate"]) 
        
        ########################################################################
        ########################################################################
        ###################### Record data in excel ############################
        ########################################################################
        ########################################################################
        
        with pd.ExcelWriter(path_1 + csv_name+".xlsx") as writer:  # doctest: +SKIP
        
            example_1.to_excel(writer, sheet_name="loc")
        
            example_2.to_excel(writer, sheet_name="fitted_data")
        
            example_3.to_excel(writer, sheet_name="simulated_data")
        
            example_4.to_excel(writer, sheet_name="params")

            example_5.to_excel(writer, sheet_name="rejection rate")


            # FIX 5: run time

            pd.DataFrame({"seconds": run_time_excel, "CE iterations": ce_iter_excel}).to_excel(writer, sheet_name="run time")

            pd.DataFrame({"replications": [len(run_time_excel)], "total seconds": [float(np.sum(run_time_excel))], "mean seconds": [float(np.mean(run_time_excel))], "std seconds": [float(np.std(run_time_excel))], "mean CE iterations": [float(np.mean(ce_iter_excel))]}).to_excel(writer, sheet_name="run time summary")
        alpha_index_for_csv=alpha_index_for_csv+1   
