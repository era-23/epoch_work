import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
import glob
import os
import time
from pathlib import Path

import sklearn

# 0 = All logs (default)
# 1 = Filter out INFO logs
# 2 = Filter out INFO and WARNING logs
# 3 = Filter out INFO, WARNING, and ERROR logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Optional: Silence the oneDNN message explicitly
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plasmapy.formulary.frequencies as ppf
import xarray as xr
from astropy import units as u
from dataclass_csv import DataclassWriter
from matplotlib import ticker
from scipy.stats import sem
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import MinMaxScaler

import epoch_utils
import ml_utils

def _process_experimental_repeat(task_payload: dict):
    """
    Executes a single model fit + predict operation inside an isolated process.
    Guarantees 100% memory and C-state isolation across workers.
    """
    task_id = task_payload["task_id"]
    output_field = task_payload["output_field"]
    algorithm = task_payload["algorithm"]
    comp_name = task_payload["comp_name"]
    comp_spectrum = task_payload["comp_spectrum"]
    train_x = task_payload["train_x"]
    train_y = task_payload["train_y"]
    scaler_y = task_payload["scaler_y"]
    true_y = task_payload["true_y"]
    repeat_idx = task_payload["repeat_idx"]
    model_threads = task_payload["model_threads"]

    fold_time_start = time.process_time_ns()

    # Calculate normalized true target value
    true_y_norm, _ = ml_utils.normalise_data([true_y], scaler_y)

    # 1. Get base algorithm instance
    base_tsr = ml_utils.get_algorithm(algorithm, nThreads=model_threads)

    # 2. Deep-clone to guarantee clean estimator state
    tsr = sklearn.base.clone(base_tsr)

    # 3. Explicitly seed stochastic components (e.g. Random Forests / Summary extractors)
    seed_val = 42 + repeat_idx
    if hasattr(tsr, "random_state"):
        try:
            tsr.set_params(random_state=seed_val)
        except Exception:
            pass
    elif hasattr(tsr, "seed"):
        try:
            tsr.set_params(seed=seed_val)
        except Exception:
            pass

    # Fit & Predict on isolated process object
    tsr.fit(train_x, train_y)
    prediction = tsr.predict(comp_spectrum)
    pred_val = float(prediction[0]) if isinstance(prediction, (np.ndarray, list)) else float(prediction)

    fold_time_end = time.process_time_ns()
    exec_time_s = (fold_time_end - fold_time_start) / 1e9

    return {
        "output_field": output_field,
        "algorithm": algorithm,
        "comp_name": comp_name,
        "repeat_idx": repeat_idx,
        "prediction": pred_val,
        "true_y": true_y,
        "true_y_norm": true_y_norm[0],
        "exec_time_s": exec_time_s
    }

def _process_fold_with_single_test(r, algorithm, train_x, train_y, test_x):
    """Worker function to fit and predict a single fold repeat in parallel."""
    # 1. Get base algorithm instance
    base_tsr = ml_utils.get_algorithm(algorithm, nThreads=1)

    # 2. Deep-clone to guarantee clean estimator state
    tsr = sklearn.base.clone(base_tsr)

    # 3. Explicitly seed stochastic components (e.g. Random Forests / Summary extractors)
    seed_val = 42 + r
    if hasattr(tsr, "random_state"):
        try:
            tsr.set_params(random_state=seed_val)
        except Exception:
            pass
    elif hasattr(tsr, "seed"):
        try:
            tsr.set_params(seed=seed_val)
        except Exception:
            pass

    tsr.fit(train_x, train_y)
    pred = tsr.predict(test_x)
    return pred

def plot_predictions(
        algorithm_name : str,
        field : str,
        sim_ids : list,
        truth : list,
        preds : list,
        r2 : float,
        rmse : float,
        saveFolder : Path,
        doLog : bool,
        noTitle : bool = True
):
    if not os.path.exists(saveFolder):
        os.makedirs(saveFolder)

    unit = epoch_utils.fieldNameToUnit_dict[field]

    plt.subplots(figsize=(12, 8))
    plt.scatter(truth, sim_ids, label = "True value", marker = "o", color = "blue")
    plt.scatter(preds, sim_ids, label = "Predicted value", marker = "o", color = "red")
    plt.grid()
    if not noTitle:
        plt.title(f"Predictions from {algorithm_name} ({r'$r^2$'} = {r2:.3f}, {r'rmse'} = {rmse:.3f})")
    plt.ylabel("Simulation ID")
    if doLog:
        plt.xscale("log")
        plt.grid(which="both")
    
    plt.xlabel(f"{field} [{unit}]")

    for i in range(len(truth)):
        plt.plot([truth[i], preds[i]], [sim_ids[i], sim_ids[i]], color = "black", label = "errors")

    # Set legend
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys())
    plt.savefig(saveFolder / f"{algorithm_name}_{field}_allPredictions.png", bbox_inches="tight")

    plt.subplots(figsize=(12, 8))
    for i in range(len(truth)):
        plt.plot([truth[i], truth[i]], [preds[i], truth[i]], color = "black", label = "errors")
    plt.plot([np.min(truth), np.max(truth)], [np.min(truth), np.max(truth)], color = "blue", linestyle="dashed", label="ideal predictions")
    plt.scatter(truth, preds, marker = "o", color = "red")
    plt.grid()
    if not noTitle:
        plt.title(f"{field} -- {algorithm_name} ({r'$r^2$'} = {r2:.3f}, {r'rmse'} = {rmse:.3f})")
    if doLog:
        plt.xscale("log")
        plt.yscale("log")
        plt.grid(which="both")

    plt.xlabel(f"True values [{unit}]")
    plt.ylabel(f"Predictions [{unit}]")

    # Set legend
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys())
    plt.savefig(saveFolder / f"{algorithm_name}_{field}_prediction_error.png", bbox_inches="tight")

def cottrell_data_plots(
        dataDirectory : Path,
        inputSpectraNames : list,
        outputFields : list,
        logFields : list,
        algorithms : list,
        cottrellDatapath : Path,
        resultsFilepath : Path = None,
        includeFreqs : bool = False,
        nThreads : int = 1,
        lowFrequencyCleaningMethod : str = "linterpToSP",
):
    if not ("data" in dataDirectory.name):
        data_dir = dataDirectory / "data"
    else:
        data_dir = dataDirectory
    data_files = glob.glob(str(data_dir / "*.nc")) 

    # Input data
    inputs = {name : [] for name in inputSpectraNames}
    inputs = ml_utils.read_data(data_files, inputs, with_names = True, with_coords = True, with_iciness = False, denorm_coords = True)

    # Output data
    outputs = {outputField : [] for outputField in outputFields}
    outputs = ml_utils.read_data(data_files, outputs, with_names = True, with_coords = False)

    if "B0angle" in outputs:
        transf = np.array(outputs["B0angle"])
        outputs["B0angle"] = np.abs(transf - 90.0) 

    spec_lengths = []
    for field in inputSpectraNames:
        spec_lengths.extend([len(s) for s in inputs[field]])
    min_l = np.min(spec_lengths)
    print(f"Max spec length: {np.max(spec_lengths)} min spec length: {min_l}")

    # Resample short traces if needed
    for field in inputSpectraNames:
        if len(set(spec_lengths)) > 1: # All elements not equal
            for i in range(len(spec_lengths)):
                if len(inputs[field][i]) < np.max(spec_lengths):
                    trace = inputs[field][i]
                    resamp_series, resamp_coords = ml_utils.resample_series(trace, inputs[f"{field}_denorm_coords"][i], np.max(spec_lengths))
                    inputs[field][i] = resamp_series
                    inputs[f"{field}_denorm_coords"][i] = resamp_coords

    # Get Cottrell data
    cottrell_data = pd.read_csv(cottrellDatapath)
    max_frequency = float((cottrell_data["Frequency (MHz)"].max() * u.MHz).to(u.Hz).value)

    scaler_01 = MinMaxScaler(feature_range=(0, 1))
    inputData = []
    sim_id_to_indexNumber = {}
    for field in inputSpectraNames:
        specs = copy.deepcopy(inputs[field])
        coords = np.zeros_like(specs)
        
        for i in range(len(specs)):

            # Record sim ID and index
            sim_id_to_indexNumber[inputs["sim_ids"][i]] = i

            gyro_coords = inputs[f"{field}_coords"][i]
            hz_coords = inputs[f"{field}_denorm_coords"][i]

            # If truncation needed
            if hz_coords[-1] > max_frequency:
                truncd_series, truncd_coords, truncd_gyro_coords = ml_utils.truncate_series(specs[i], hz_coords, max_frequency, altCoordinates = gyro_coords)
                resamp_series, resamp_coords = ml_utils.resample_series(truncd_series, truncd_coords, min_l + 1)
                # specs[i] = np.log10(resamp_series, out=np.zeros_like(resamp_series), where = (resamp_series!=0.0))[1:]
                specs[i] = resamp_series[1:]
                coords[i] = np.linspace(truncd_gyro_coords[0], truncd_gyro_coords[-1], coords.shape[1])

            # If the first point is a minimum
            spec = specs[i]
            if "SP" in lowFrequencyCleaningMethod:
                if np.argmin(specs[i]) == 0: 
                    stationary_point = int(next(i for i,(v0,v1) in enumerate(zip(spec[:-1], spec[1:])) if v0>v1))
                elif np.argmax(specs[i]) == 0: # Else if the first point is a maximum
                    stationary_point = int(next(i for i,(v0,v1) in enumerate(zip(spec[:-1], spec[1:])) if v0<v1))
                else:
                    continue
                after_sp = spec[stationary_point:]
                
                if lowFrequencyCleaningMethod == "minToSP":
                    before_sp = np.ones(stationary_point) * np.min(after_sp)
                elif lowFrequencyCleaningMethod == "meanToSP":
                    before_sp = np.ones(stationary_point) * np.mean(after_sp)
                else:
                    before_sp = np.linspace(np.mean(spec), spec[stationary_point], stationary_point)
                
                specs[i] = np.concatenate((before_sp, after_sp), axis = 0)
            else: # replace early frequencies up to less than known lowest possible harmonic (3MHz)
                
                replace_idx = np.argwhere(resamp_coords < 3e6)[-1][-1]
                after_sp = spec[replace_idx:]
                if lowFrequencyCleaningMethod == "padMin":
                    before_sp = np.ones_like(spec[:replace_idx]) * np.min(after_sp)
                elif lowFrequencyCleaningMethod == "padMean":
                    before_sp = np.ones_like(spec[:replace_idx]) * np.mean(after_sp)

                specs[i] = np.concatenate((before_sp, after_sp), axis = 0)
            
            ##### Scale 0-1
            # specs[i] = scaler_01.fit_transform((10.0*np.log10(specs[i])).reshape(-1, 1)).flatten()
            ##### Scale 0-1
        
        # global_min = np.min([np.min(s) for s in specs])
        global_min = np.float64(2.2308287782833357e-12)
        print(f"Global minimum : {global_min}")
        specs = 10.0 * np.log10(specs / global_min)
        # specs = np.log10(specs)
                
        inputData.append(specs)
    if includeFreqs:
        inputData.append(coords) # Append only the last set of coordinates (they should be the same for all fields)

    assert inputs["sim_ids"] == outputs["sim_ids"]
    assert inputs["sim_ids"] == list(sim_id_to_indexNumber.keys())

    # Reshape into 3D numpy array of shape (n_cases, n_channels, n_timepoints)
    inputSpectra = np.swapaxes(np.array(inputData), 0, 1)
    # outputs = np.array(list(outputs.values()))

    logFields = np.intersect1d(outputFields, logFields)

    # Sort and resample Cottrell
    sort_indices = np.argsort(cottrell_data["Frequency (MHz)"])
    equally_spaced_freqs = np.linspace(cottrell_data["Frequency (MHz)"].min(), cottrell_data["Frequency (MHz)"].max(), inputSpectra.shape[2])
    test_x = [np.interp(equally_spaced_freqs, np.sort(cottrell_data["Frequency (MHz)"]), cottrell_data["ICE Intensity (dB)"][sort_indices])]
    if includeFreqs:
        cottrell_gyro_freqs = np.linspace(cottrell_data["Frequency (MHz)"].min() / 17.0, cottrell_data["Frequency (MHz)"].max() / 17.0, inputSpectra.shape[2])
        test_x.append(cottrell_gyro_freqs)

    train_x = inputSpectra

    test_x = np.array([np.swapaxes(np.array(test_x), 0, 1).T])
    ##### Scale 0-1
    # test_x[0][0] = scaler_01.fit_transform(test_x[0][0].reshape(-1, 1)).T # Only scale spectra, not frequencies
    ##### Scale 0-1

    print(f"Spectra in dB range from {np.min(train_x[:][0])}dB to {np.max(train_x[:][0])}dB.")

    ##### For debugging spectral ranges
    SMALL_SIZE = 10
    MEDIUM_SIZE = 20
    BIGGER_SIZE = 24

    plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
    plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
    plt.rc('axes', labelsize=BIGGER_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
    plt.rc('legend', fontsize=18)    # legend fontsize
    plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

    ## For plotting Cottrell data
    alpha_gyroFreq = ppf.gyrofrequency(B = 2.21 * u.T, particle = "alpha", to_hz = True).to(u.MHz).value
    max_freq = np.max(equally_spaced_freqs)
    gyro_harmonics = np.arange(int(max_freq/alpha_gyroFreq))[1:] * alpha_gyroFreq
    jet_idx = sim_id_to_indexNumber["137"]
    jet2_idx = sim_id_to_indexNumber["137zLong1xBF"]
    # jet2_idx = sim_id_to_indexNumber["137z2"]
    # varyBf2_idx = sim_id_to_indexNumber["137zbf2"]
    varyBf2_idx = sim_id_to_indexNumber["137zLong2xBF"]
    # varyBf4_idx = sim_id_to_indexNumber["137zbf4"]
    varyBf4_idx = sim_id_to_indexNumber["137zLong4xBF"]
    # varyBf8_idx = sim_id_to_indexNumber["137zbf8"]
    # varyBf10_idx = sim_id_to_indexNumber["137zbf10"]
    # varyBf16_idx = sim_id_to_indexNumber["137zbf16"]
    # varyB0_idx = sim_id_to_indexNumber["137zB0"]
    # varyBf_idx = sim_id_to_indexNumber["137zbf10"]
    # varyDs_idx = sim_id_to_indexNumber["137zd"]
    # varyPc_idx = sim_id_to_indexNumber["137zp"]
    sf = 1.0
    identical_JET_data = train_x[jet_idx][0] * sf
    identical_JET_data_2 = train_x[jet2_idx][0] * sf
    varyBf2_data = train_x[varyBf2_idx][0] * sf
    varyBf4_data = train_x[varyBf4_idx][0] * sf
    # varyBf8_data = train_x[varyBf8_idx][0] * sf
    # varyBf10_data = train_x[varyBf10_idx][0] * sf
    # varyBf16_data = train_x[varyBf16_idx][0] * sf
    # varyB0_data = train_x[varyB0_idx][0] * sf
    # varyBf_data = train_x[varyBf_idx][0] * sf
    # varyDs_data = train_x[varyDs_idx][0] * sf
    # varyPc_data = train_x[varyPc_idx][0] * sf

    # identical_JET_data = scaler_01.fit_transform((10.0*np.log10(train_x[jet_idx][0])).reshape(-1,1)).flatten()
    # varyB0_data = scaler_01.fit_transform(np.log10(train_x[varyB0_idx][0]).reshape(-1,1)).flatten()
    # varyBf_data = scaler_01.fit_transform(np.log10(train_x[varyBf_idx][0]).reshape(-1,1)).flatten()
    # varyDs_data = scaler_01.fit_transform(np.log10(train_x[varyDs_idx][0]).reshape(-1,1)).flatten()
    # varyPc_data = scaler_01.fit_transform(np.log10(train_x[varyPc_idx][0]).reshape(-1,1)).flatten()
    # Debug
    y_min = 0.0
    y_max = 65.0
    print(f"Identical JET parameters: B0: {outputs['B0strength'][jet_idx]}, beam frac: {outputs['beamFraction'][jet_idx]}, density: {outputs['backgroundDensity'][jet_idx]}, pitch: {outputs['pitch'][jet_idx]}")
    print(f"Identical JET parameters, long time: B0: {outputs['B0strength'][jet2_idx]}, beam frac: {outputs['beamFraction'][jet2_idx]}, density: {outputs['backgroundDensity'][jet2_idx]}, pitch: {outputs['pitch'][jet2_idx]}")
    print(f"2x beamFrac parameters, long time:   B0: {outputs['B0strength'][varyBf2_idx]}, beam frac: {outputs['beamFraction'][varyBf2_idx]}, density: {outputs['backgroundDensity'][varyBf2_idx]}, pitch: {outputs['pitch'][varyBf2_idx]}")
    print(f"4x beamFrac parameters, long time:   B0: {outputs['B0strength'][varyBf4_idx]}, beam frac: {outputs['beamFraction'][varyBf4_idx]}, density: {outputs['backgroundDensity'][varyBf4_idx]}, pitch: {outputs['pitch'][varyBf4_idx]}")
    # print(f"8x beamFrac parameters:   B0: {outputs['B0strength'][varyBf8_idx]}, beam frac: {outputs['beamFraction'][varyBf8_idx]}, density: {outputs['backgroundDensity'][varyBf8_idx]}, pitch: {outputs['pitch'][varyBf8_idx]}")
    # print(f"10x beamFrac parameters:  B0: {outputs['B0strength'][varyBf10_idx]}, beam frac: {outputs['beamFraction'][varyBf10_idx]}, density: {outputs['backgroundDensity'][varyBf10_idx]}, pitch: {outputs['pitch'][varyBf10_idx]}")
    # print(f"16x beamFrac parameters:  B0: {outputs['B0strength'][varyBf16_idx]}, beam frac: {outputs['beamFraction'][varyBf16_idx]}, density: {outputs['backgroundDensity'][varyBf16_idx]}, pitch: {outputs['pitch'][varyBf16_idx]}")

    # print(f"Vary B0 parameters:       B0: {outputs['B0strength'][varyB0_idx]}, beam frac: {outputs['beamFraction'][varyB0_idx]}, density: {outputs['backgroundDensity'][varyB0_idx]}, pitch: {outputs['pitch'][varyB0_idx]}")
    # print(f"Vary beamFrac parameters: B0: {outputs['B0strength'][varyBf_idx]}, beam frac: {outputs['beamFraction'][varyBf_idx]}, density: {outputs['backgroundDensity'][varyBf_idx]}, pitch: {outputs['pitch'][varyBf_idx]}")
    # print(f"Vary density parameters:  B0: {outputs['B0strength'][varyDs_idx]}, beam frac: {outputs['beamFraction'][varyDs_idx]}, density: {outputs['backgroundDensity'][varyDs_idx]}, pitch: {outputs['pitch'][varyDs_idx]}")
    # print(f"Vary pitch parameters:    B0: {outputs['B0strength'][varyPc_idx]}, beam frac: {outputs['beamFraction'][varyPc_idx]}, density: {outputs['backgroundDensity'][varyPc_idx]}, pitch: {outputs['pitch'][varyPc_idx]}")
    plt.figure(figsize=(11, 9))
    plt.plot(equally_spaced_freqs, test_x[0][0], color = "black", linestyle = "dashed", label = r"JET pulse #26148")
    plt.plot(equally_spaced_freqs, identical_JET_data, color = "tab:red", label = r"PIC, JET #26148 parameters ($16\tau_{c,\alpha}$)")
    plt.plot(equally_spaced_freqs, identical_JET_data_2, color = "tab:blue", label = r"PIC, JET #26148 parameters ($64\tau_{c,\alpha}$)")
    # plt.plot(equally_spaced_freqs, varyBf2_data, color = "tab:blue", label = r"PIC, #26148 with $2 \times n_\alpha/n_e$ (long)")
    # plt.plot(equally_spaced_freqs, varyBf4_data, color = "tab:orange", label = r"PIC, #26148 with $4 \times n_\alpha/n_e$ (long)")
    # plt.plot(equally_spaced_freqs, varyBf8_data, color = "tab:green", label = r"PIC, #26148 with $8 \times n_\alpha/n_e$")
    # plt.plot(equally_spaced_freqs, varyBf10_data, color = "tab:purple", label = r"PIC, #26148 with $10 \times n_\alpha/n_e$")
    # plt.plot(equally_spaced_freqs, varyBf16_data, color = "tab:brown", label = r"PIC, #26148 with $16 \times n_\alpha/n_e$")
    # plt.plot(equally_spaced_freqs, varyB0_data, color = "tab:blue", label = r"PIC, #26148 with $2 \times B_0$")
    # plt.plot(equally_spaced_freqs, varyDs_data, color = "tab:orange", label = r"PIC, #26148 with $2 \times n_e$")
    # plt.plot(equally_spaced_freqs, varyPc_data, color = "tab:green", label = r"PIC, #26148 with $2 \times \lambda$")
    # plt.plot(equally_spaced_freqs, varyBf_data, color = "tab:purple", label = r"PIC, #26148 with $2 \times n_\alpha/n_e$")
    plt.vlines(gyro_harmonics, ymin = y_min, ymax = y_max, colors="black", linestyles="dotted", alpha=0.8, label = r"$\Omega_{c,\alpha}$ harmonics")
    plt.ylabel(r"$\delta B_z$ [dB]")
    plt.xlabel("Frequency [MHz]")
    plt.grid()
    plt.legend(loc="upper left")
    plt.ylim(y_min, y_max)
    plt.xlim(0.0, 190.0)
    plt.tight_layout()
    # plt.title(inputs["sim_ids"][i])
    plt.show()

    # ## All close simulations 
    # plt.rc('legend', fontsize=14)    # legend fontsize
    # alpha_gyroFreq = ppf.gyrofrequency(B = 2.21 * u.T, particle = "alpha", to_hz = True).to(u.MHz).value
    # max_freq = np.max(equally_spaced_freqs)
    # gyro_harmonics = np.arange(int(max_freq/alpha_gyroFreq))[1:] * alpha_gyroFreq
    # jet_idx = sim_id_to_indexNumber["137"]
    # identical_JET_data = train_x[jet_idx][0]
    # close_sim_ids = [str(id) for id in range(100, 110)]
    # close_sim_idxs = [sim_id_to_indexNumber[id] for id in close_sim_ids]
    # # Debug
    # y_min = 0.0
    # y_max = 80.0
    # print(f"Identical JET parameters: B0: {outputs['B0strength'][jet_idx]}, beam frac: {outputs['beamFraction'][jet_idx]}, density: {outputs['backgroundDensity'][jet_idx]}, pitch: {outputs['pitch'][jet_idx]}")
    # plt.figure(figsize=(16, 9))
    # plt.plot(equally_spaced_freqs, test_x[0][0], color = "black", linestyle = "dashed", label = r"JET pulse #26148")
    # plt.plot(equally_spaced_freqs, identical_JET_data, color = "tab:red", linestyle = "dashed", label = f"{r'$B_0$'}: {outputs['B0strength'][jet_idx]:.2f}, {r'$n_a/n_e$'}: {outputs['beamFraction'][jet_idx]:.2e}, {r'$n_e$'}: {outputs['backgroundDensity'][jet_idx]:.2e}, pitch: {outputs['pitch'][jet_idx]:.2f}")
    # for idx in close_sim_idxs:
    #     plt.plot(equally_spaced_freqs, train_x[idx][0], label = f"{r'$B_0$'}: {outputs['B0strength'][idx]:.2f}, {r'$n_a/n_e$'}: {outputs['beamFraction'][idx]:.2e}, {r'$n_e$'}: {outputs['backgroundDensity'][idx]:.2e}, pitch: {outputs['pitch'][idx]:.2f}")
    # plt.vlines(gyro_harmonics, ymin = y_min, ymax = y_max, colors="black", linestyles="dotted", alpha=0.8)
    # plt.ylabel(r"$\delta B_z$ [dB]")
    # plt.xlabel("Frequency [MHz]")
    # plt.grid(axis="y")
    # plt.legend(loc="upper left", ncols=2)
    # plt.ylim(y_min, y_max)
    # plt.xlim(0.0, 190.0)
    # plt.tight_layout()
    # # plt.title(inputs["sim_ids"][i])
    # plt.show()

    # for i in [-1]:
    #     data = train_x[i][0]
    #     avg_spec = np.mean(train_x[:][0], axis=0)
    #     plt.figure(figsize=(8, 8))
    #     plt.plot(equally_spaced_freqs, test_x[0][0], color = "tab:blue", label = r"JET pulse #26148")
    #     plt.plot(equally_spaced_freqs, data, color = "tab:orange", label = r"PIC simulation, equal parameters")
    #     plt.plot(equally_spaced_freqs, avg_spec, color = "tab:green", label = r"Training data mean")
    #     plt.ylabel(r"$\delta B_z$ [dB]")
    #     plt.xlabel("Frequency [MHz]")
    #     plt.grid()
    #     plt.legend(loc="upper left")
    #     plt.tight_layout()
    #     # plt.title(inputs["sim_ids"][i])
    #     plt.show()

    # for simulation in inputSpectra:
    #     plt.plot(simulation[1], simulation[0], color = "blue")
    #     plt.title("data")
    #     plt.axhline(y = np.mean(simulation[0]), color = "red")
    #     plt.grid(which = "major", axis = "x")
    #     plt.show()

def regress_trainEpoch_multithreaded_beta(
        dataDirectory : Path,
        inputSpectraNames : list,
        outputFields : list,
        logFields : list,
        algorithms : list,
        testDatapath : Path,
        resultsFilepath : Path = None,
        truncate_to_frequency_mHz : float = None,
        downsampleTestData : bool = True,
        scale_01 : bool = None,
        includeFreqs : bool = False,
        nRepeats : int = 10,
        nThreads : int = 1,
        displayPlots : bool = False
):
    
    if displayPlots:
        SMALL_SIZE = 10
        MEDIUM_SIZE = 16
        BIGGER_SIZE = 20

        plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
        plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
        plt.rc('axes', labelsize=BIGGER_SIZE)    # fontsize of the x and y labels
        plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
        plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
        plt.rc('legend', fontsize=12)    # legend fontsize
        plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

    # Initialise results objects

    if not ("data" in dataDirectory.name):
        data_dir = dataDirectory / "data"
    else:
        data_dir = dataDirectory
    data_files = glob.glob(str(data_dir / "*.nc")) 

    # Input data
    inputs = {name : [] for name in inputSpectraNames}
    inputs = ml_utils.read_data(data_files, inputs, with_names = True, with_coords = True, with_iciness = False, denorm_coords = True)

    # Output data
    outputs = {outputField : [] for outputField in outputFields}
    outputs = ml_utils.read_data(data_files, outputs, with_names = True, with_coords = False)

    if "B0angle" in outputs:
        transf = np.array(outputs["B0angle"])
        outputs["B0angle"] = np.abs(transf - 90.0) 

    spec_lengths = []
    for field in inputSpectraNames:
        spec_lengths.extend([len(s) for s in inputs[field]])
    min_l = np.min(spec_lengths)
    print(f"Max spec length: {np.max(spec_lengths)} min spec length: {min_l}")
    max_common_coord = np.max([c[-1] for c in [inputs[f"{inputSpectrumName}_denorm_coords"] for inputSpectrumName in inputSpectraNames]])
    max_frequency = truncate_to_frequency_mHz * 1e6 if truncate_to_frequency_mHz is not None else max_common_coord
    scaler_train = MinMaxScaler(feature_range=(0, 1))

    inputData = []
    sim_id_to_indexNumber = {}
    for field in inputSpectraNames:
        specs = copy.deepcopy(inputs[field])
        coords = np.zeros_like(specs)
        series_lengths = []

        for i in range(len(specs)):

            # Record sim ID and index
            sim_id_to_indexNumber[inputs["sim_ids"][i]] = i

            gyro_coords = inputs[f"{field}_coords"][i]
            hz_coords = inputs[f"{field}_denorm_coords"][i]

            # If truncation needed
            if hz_coords[-1] > max_frequency:
                truncd_series, truncd_coords, truncd_gyro_coords = ml_utils.truncate_series(specs[i], hz_coords, max_frequency, altCoordinates = gyro_coords)
                series_lengths.append(len(truncd_series))
                
                resamp_series, _ = ml_utils.resample_series(truncd_series, truncd_coords, min_l + 1)

                specs[i] = resamp_series[1:]
                coords[i] = np.linspace(truncd_gyro_coords[0], truncd_gyro_coords[-1], coords.shape[1])

            spec = specs[i]
            if np.argmin(specs[i]) == 0: 
                stationary_point = int(next(i for i,(v0,v1) in enumerate(zip(spec[:-1], spec[1:])) if v0>v1))
            elif np.argmax(specs[i]) == 0: # Else if the first point is a maximum
                stationary_point = int(next(i for i,(v0,v1) in enumerate(zip(spec[:-1], spec[1:])) if v0<v1))
            else:
                continue
            after_sp = spec[stationary_point:]
            before_sp = np.linspace(np.mean(spec), spec[stationary_point], stationary_point)
            
            specs[i] = np.concatenate((before_sp, after_sp), axis = 0)

        mean_series_length = np.mean(series_lengths)
        print(f"Mean pre-resample training series length: {mean_series_length}")
        min_series_length = np.min(series_lengths)
        print(f"Min pre-resample training series length: {min_series_length}")
        max_series_length = np.max(series_lengths)
        print(f"Max pre-resample training series length: {max_series_length}")

        if scale_01:
            specs = [scaler_train.fit_transform(np.log10(s).reshape(-1, 1)).flatten() for s in specs]
        else:
            global_min = np.min([np.min(s) for s in specs])
            print(f"Global minimum : {global_min}")
            specs = 10.0 * np.log10(specs / global_min)
        
        inputData.append(specs)
    if includeFreqs:
        inputData.append(coords) # Append only the last set of coordinates (they should be the same for all fields)

    # Get Cottrell or other netcdf data
    if testDatapath.suffix == ".csv":
        cottrell_data = pd.read_csv(testDatapath)
        test_frequencies = cottrell_data["Frequency (MHz)"]
        max_frequency = float((test_frequencies.max() * u.MHz).to(u.Hz).value)

        # Fix frequencies
        sort_indices = np.argsort(test_frequencies)
        equally_spaced_freqs = np.linspace(test_frequencies.min(), test_frequencies.max(), len(inputs[inputSpectraNames[0]][0]))
        if truncate_to_frequency_mHz:
            assert np.max(equally_spaced_freqs) <= truncate_to_frequency_mHz
        test_x = [np.interp(equally_spaced_freqs, np.sort(test_frequencies), cottrell_data["ICE Intensity (dB)"][sort_indices])]
        if includeFreqs:
            cottrell_gyro_freqs = np.linspace(test_frequencies.min() / 17.0, test_frequencies.max() / 17.0, inputSpectra.shape[2])
            test_x.append(cottrell_gyro_freqs)

    elif testDatapath.suffix == ".nc":
        test_fieldNames = {name : [] for name in inputSpectraNames}
        test_data = ml_utils.read_data(glob.glob(str(testDatapath)), test_fieldNames, with_names = True, with_coords = True, with_iciness = False, denorm_coords = True)
        test_frequencies = test_data[f"{inputSpectraNames[0]}_denorm_coords"][0] # Hz
        assert np.max(test_frequencies) == test_frequencies[-1]

        # ##### DEBUG PLOT
        # plt.plot(test_frequencies / 1e6, test_data[inputSpectraNames[0]][0], label = f"original test signal (len {len(test_data[inputSpectraNames[0]][0])})")
        # plt.legend()
        # plt.show()
        # ##### DEBUG PLOT

        if truncate_to_frequency_mHz:
            if np.max(test_frequencies) > truncate_to_frequency_mHz:
                test_x = []
                for field_name in inputSpectraNames:
                    field_data, trunc_frequencies = ml_utils.truncate_series(test_data[field_name][0], test_frequencies, truncate_to_frequency_mHz * 1e6)
                    
                    # ##### DEBUG PLOT
                    # plt.plot(trunc_frequencies, field_data, label = f"truncated test signal ({len(field_data)})")
                    # plt.legend()
                    # plt.show()
                    # ##### DEBUG PLOT

                    if downsampleTestData:
                        field_data = ml_utils.mean_bin(field_data, int(np.rint(mean_series_length)))
                        trunc_frequencies = ml_utils.mean_bin(trunc_frequencies, int(np.rint(mean_series_length)))
                    resamp_series, trunc_frequencies = ml_utils.resample_series(field_data, trunc_frequencies, min_l + 1)

                    # ##### DEBUG PLOT
                    # plt.plot(trunc_frequencies, resamp_series[1:], label = f"resampled test signal ({len(field_data)})")
                    # plt.legend()
                    # plt.show()
                    # ##### DEBUG PLOT
                    
                    test_x.append(resamp_series[1:])
                test_x = np.array(test_x)
                test_frequencies = trunc_frequencies[1:]
            else:
                test_x = [test_data[f] for f in inputSpectraNames][0]
        else:
            test_x = [test_data[f] for f in inputSpectraNames][0]
        max_frequency = np.max(test_frequencies)
        if includeFreqs:
            raise NotImplementedError("Frequency in test data not implemented for netcdf test files")

    # ##### DEBUG PLOT
    # plt.plot(test_frequencies / 1e6, test_x[0], label = f"truncated/resampled test signal (len {len(test_x[0])})")
    # plt.legend()
    # plt.show()
    # ##### DEBUG PLOT

    if scale_01:
        test_x[0] = scaler_train.fit_transform(test_x[0].reshape(-1, 1)).flatten()
    
    if testDatapath.suffix == ".nc":
        # Scale to dB as with input data 
        test_x[0] = 10.0 * np.log10(test_x[0] / global_min)

    # ##### DEBUG PLOT
    # plt.plot(test_frequencies / 1e6, test_x[0], label = f"truncated test signal (dB) (len {len(test_x[0])})")
    # plt.legend()
    # plt.show()
    # ##### DEBUG PLOT

    # ##### DEBUG PLOT
    # for i in range(len(inputData[0])):
    #     if testDatapath.suffix == ".nc":
    #         plt.plot(test_frequencies / 1e6, test_x[0], label = f"truncated test signal (dB) (len {len(test_x[0])})")
    #     else:
    #         plt.plot(equally_spaced_freqs, test_x[0], label = "truncated test signal (dB)")
    #     plt.plot(resamp_coords[1:] / 1e6, inputData[0][i], label = f"training signal (dB) (len {len(inputData[0][i])})")
    #     plt.title(inputs["sim_ids"][i])
    #     plt.legend()
    #     plt.show()
    # ##### DEBUG PLOT

    assert inputs["sim_ids"] == outputs["sim_ids"]
    assert inputs["sim_ids"] == list(sim_id_to_indexNumber.keys())

    # Reshape into 3D numpy array of shape (n_cases, n_channels, n_timepoints)
    inputData = np.array(inputData)
    print(f"Spectra in dB range from {np.min(inputData[0])}dB to {np.max(inputData[0])}dB.")
    inputSpectra = np.swapaxes(inputData, 0, 1)
    # outputs = np.array(list(outputs.values()))

    logFields = np.intersect1d(outputFields, logFields)
    
    # True values (edge JET values )
    all_true_y = {"B0strength" : 2.21, "backgroundDensity" : 1.7E19, "beamFraction" : 1.5E-4, "pitch" : 0.4}

    train_x = inputSpectra

    test_x = np.array([np.swapaxes(np.array(test_x), 0, 1).T])
    # test_x[0][0] = scaler_train.fit_transform(test_x[0][0].reshape(-1, 1)).T # Only scale spectra, not frequencies
    
    all_abs_normalised_errors = {a : [] for a in algorithms}
    all_predictions = {a : [] for a in algorithms}
    all_prediction_sems = {a : [] for a in algorithms}
    all_prediction_sds = {a : [] for a in algorithms}

    all_results = []

    for output_field, output_values in outputs.items():

        if output_field not in outputFields:
            continue

        assert len(output_values) == inputSpectra.shape[0]
        output_values = np.array(output_values)
        true_y = all_true_y[output_field]
        
        if output_field in logFields:
            output_values = np.log10(output_values)
            true_y = np.log10(true_y)
        
        train_y, scaler_y = ml_utils.normalise_data(output_values)
        true_y_norm, _ = ml_utils.normalise_data([true_y], scaler_y)
        print(f"True output value: {all_true_y[output_field]} ({true_y_norm} normalised)")

        # Use nThreads to bound the number of concurrent worker processes
        max_workers = min(nThreads, nRepeats)
        
        for algorithm in algorithms:

            result = ml_utils.TSRResult()
            result.output = output_field
            result.algorithm = algorithm

            # Execute repeat folds concurrently
            predictions = []
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(_process_fold_with_single_test, r, algorithm, train_x, train_y, test_x)
                    for r in range(nRepeats)
                ]
                for future in as_completed(futures):
                    predictions.append(future.result())

            # Statistical aggregation after concurrent collection
            prediction = np.mean(predictions)
            pred_var = np.var(predictions)
            pred_sd = np.std(predictions)
            pred_se = sem(predictions)

            pred_denormed = ml_utils.denormalise_data(np.array([prediction]), scaler_y)
            pred_se_denormed = ml_utils.denormalise_data(np.array([pred_se]), scaler_y)
            pred_sd_denormed = ml_utils.denormalise_data(np.array([pred_sd]), scaler_y)

            if output_field in logFields:
                pred_denormed = 10.0**pred_denormed
                pred_se_denormed = 10.0**pred_se_denormed[0] - 10.0**scaler_y.mean_
                pred_sd_denormed = 10.0**pred_sd_denormed[0] - 10.0**scaler_y.mean_
            else:
                pred_se_denormed = pred_se_denormed[0] - scaler_y.mean_
                pred_sd_denormed = pred_sd_denormed[0] - scaler_y.mean_

            err_norm = prediction - true_y_norm[0]
            print(f"{algorithm} Mean prediction of {output_field}:  {prediction} (normalised) {pred_sd} (S.D.) {pred_se} (S.E.), {pred_denormed[0]}+-{pred_se_denormed} (original) -- {err_norm} normalised error")
            
            all_abs_normalised_errors[algorithm].append(abs(err_norm))
            all_predictions[algorithm].append(abs(pred_denormed[0]))
            all_prediction_sems[algorithm].append(pred_se_denormed)
            all_prediction_sds[algorithm].append(pred_sd_denormed)

            true_y_prelog = true_y if output_field not in logFields else 10.0**true_y
            results_dict = {
                "algorithm" : algorithm, 
                "field" : output_field, 
                "true_value" : true_y, 
                "true_value_before_log" : true_y_prelog, 
                "true_value_norm" : true_y_norm[0],
                "mean_norm_prediction" : prediction, 
                "mean_norm_error" : err_norm, 
                "var" : pred_var, 
                "std" : pred_sd, 
                "stderr" : pred_se[0], 
                "mean_denormed_prediction" : pred_denormed[0][0], 
                "mean_denormed_error" : pred_denormed[0][0] - true_y_prelog,
                "denormed_std" : pred_sd_denormed[0], 
                "denormed_stderr" : pred_se_denormed[0]
            }
            all_results.append(results_dict)

    if not os.path.exists(resultsFilepath):
        if not resultsFilepath.name.endswith(".csv") and not resultsFilepath.exists():
            os.makedirs(resultsFilepath)
        elif not resultsFilepath.parent.exists():
            os.makedirs(resultsFilepath.parent)
    resultsFilepath = resultsFilepath if str(resultsFilepath).endswith(".csv") else resultsFilepath / "cottrell_regression_results.csv"
    with open(resultsFilepath, "w") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)

    if displayPlots:
        fig, axs = plt.subplots(len(outputFields), 1, figsize=(12,10))
        for i in range(len(outputFields)):
            for algo, results in all_predictions.items():
                if outputFields[i] == "backgroundDensity":
                    axs[i].errorbar(all_predictions[algo][i] / 10**20, epoch_utils.fieldNameToText(outputFields[i]), xerr=all_prediction_sds[algo][i] / 10**20, label = algo, ms = 12, marker="D", elinewidth=2.0, capsize=8.0, capthick=2.0)
                else:
                    axs[i].errorbar(all_predictions[algo][i], epoch_utils.fieldNameToText(outputFields[i]), xerr=all_prediction_sds[algo][i], label = algo, ms = 12, marker="D", elinewidth=2.0, capsize=8.0, capthick=2.0)
            
            if outputFields[i] == "B0strength":
                axs[i].axvline(x = all_true_y["B0strength"], color = "black", linestyle=":", lw = 2.0, label="Experimental value")
                axs[i].fill_between(x = [all_true_y["B0strength"] - 0.07, all_true_y["B0strength"] + 0.07], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), color = "black", alpha = 0.3)
            elif outputFields[i] == "pitch":
                axs[i].fill_between(x = [all_true_y["pitch"] - 0.05, all_true_y["pitch"] + 0.04], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), color = "black", alpha = 0.3)
            elif outputFields[i] == "backgroundDensity":
                axs[i].axvline(x = all_true_y["backgroundDensity"] / 10**20, color = "black", linestyle=":", lw = 2.0, label="Experimental value")
            else:
                axs[i].axvline(x = all_true_y[outputFields[i]], color = "black", linestyle=":", lw = 2.0, label="Experimental value")

        axs[0].legend(loc='center', ncols = 2, bbox_to_anchor = (0.5, 2.0))
        fig.supylabel("Output field", fontsize = 20)
        fig.supxlabel("Prediction", fontsize = 20)
        axs[2].set_xscale("log")
        axs[3].set_xscale("log")
        axs[2].xaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=False))
        axs[3].xaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
        plt.tight_layout()
        for ax in axs:
            ax.grid()
        plt.show()

        fig, axs = plt.subplots(len(outputFields), 1, figsize=(12,10))
        for i in range(len(outputFields)):
            for algo, _ in all_predictions.items():
                if outputFields[i] == "backgroundDensity":
                    axs[i].errorbar(all_predictions[algo][i] / 10**20, epoch_utils.fieldNameToText(outputFields[i]), xerr=all_prediction_sds[algo][i] / 10**20, label = algo, ms = 12, marker="D", elinewidth=2.0, capsize=8.0, capthick=2.0)
                else:
                    axs[i].errorbar(all_predictions[algo][i], epoch_utils.fieldNameToText(outputFields[i]), xerr=all_prediction_sds[algo][i], label = algo, ms = 12, marker="D", elinewidth=2.0, capsize=8.0, capthick=2.0)

            if outputFields[i] == "B0strength":
                axs[i].axvline(x = all_true_y["B0strength"], color = "black", linestyle=":", lw = 2.0, label="Experimental value")
                axs[i].fill_between(x = [all_true_y["B0strength"] - 0.07, all_true_y["B0strength"] + 0.07], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), color = "black", alpha = 0.3)
            elif outputFields[i] == "pitch":
                axs[i].fill_between(x = [all_true_y["pitch"] - 0.05, all_true_y["pitch"] + 0.04], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), color = "black", alpha = 0.3)
            elif outputFields[i] == "backgroundDensity":
                axs[i].axvline(x = all_true_y["backgroundDensity"] / 10**20, color = "black", linestyle=":", lw = 2.0, label="Experimental value")
            else:
                axs[i].axvline(x = all_true_y[outputFields[i]], color = "black", linestyle=":", lw = 2.0, label="Experimental value")

        axs[0].legend(loc='center', ncols = 2, bbox_to_anchor = (0.5, 2.0))
        axs[2].xaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=False))
        axs[3].xaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
        fig.supxlabel("Prediction", fontsize = 20)
        fig.supylabel("Output field", fontsize = 20)
        axs[2].set_xscale("log")
        axs[3].set_xscale("log")
        axs[0].set_xlim(1.0, 5.0)
        axs[1].set_xlim(0.0, 1.0)
        # axs[2].set_xlim(1E19, 1E20)
        axs[2].set_xlim(0.1, 1.0)
        axs[3].set_xlim(1E-4, 1E-2)
        plt.tight_layout()
        for ax in axs:
            ax.grid()
        plt.show()

def regress_trainEpoch_testCottrell(
        dataDirectory : Path,
        inputSpectraNames : list,
        outputFields : list,
        logFields : list,
        algorithms : list,
        cottrellDatapath : Path,
        resultsFilepath : Path = None,
        includeFreqs : bool = False,
        nRepeats : int = 10,
        nThreads : int = 1,
        lowFrequencyCleaningMethod : str = "linterpToSP",
        displayPlots : bool = False
):
    if displayPlots:
        SMALL_SIZE = 10
        MEDIUM_SIZE = 16
        BIGGER_SIZE = 20

        plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
        plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
        plt.rc('axes', labelsize=BIGGER_SIZE)    # fontsize of the x and y labels
        plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
        plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
        plt.rc('legend', fontsize=12)    # legend fontsize
        plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

    # Initialise results objects

    if not ("data" in dataDirectory.name):
        data_dir = dataDirectory / "data"
    else:
        data_dir = dataDirectory
    data_files = glob.glob(str(data_dir / "*.nc")) 

    # Input data
    inputs = {name : [] for name in inputSpectraNames}
    inputs = ml_utils.read_data(data_files, inputs, with_names = True, with_coords = True, with_iciness = False, denorm_coords = True)

    # Output data
    outputs = {outputField : [] for outputField in outputFields}
    outputs = ml_utils.read_data(data_files, outputs, with_names = True, with_coords = False)

    if "B0angle" in outputs:
        transf = np.array(outputs["B0angle"])
        outputs["B0angle"] = np.abs(transf - 90.0) 

    spec_lengths = []
    for field in inputSpectraNames:
        spec_lengths.extend([len(s) for s in inputs[field]])
    min_l = np.min(spec_lengths)
    print(f"Max spec length: {np.max(spec_lengths)} min spec length: {min_l}")
    max_common_coord = np.max([c[-1] for c in [inputs[f"{inputSpectrumName}_coords"] for inputSpectrumName in inputSpectraNames]])

    # Get Cottrell data
    cottrell_data = pd.read_csv(cottrellDatapath)
    max_frequency = float((cottrell_data["Frequency (MHz)"].max() * u.MHz).to(u.Hz).value)

    scaler_01 = MinMaxScaler(feature_range=(0, 1))
    inputData = []
    sim_id_to_indexNumber = {}
    for field in inputSpectraNames:
        specs = copy.deepcopy(inputs[field])
        coords = np.zeros_like(specs)
        
        for i in range(len(specs)):

            # Record sim ID and index
            sim_id_to_indexNumber[inputs["sim_ids"][i]] = i

            gyro_coords = inputs[f"{field}_coords"][i]
            hz_coords = inputs[f"{field}_denorm_coords"][i]

            # If truncation needed
            if hz_coords[-1] > max_frequency:
                truncd_series, truncd_coords, truncd_gyro_coords = ml_utils.truncate_series(specs[i], hz_coords, max_frequency, altCoordinates = gyro_coords)
                resamp_series, resamp_coords = ml_utils.resample_series(truncd_series, truncd_coords, min_l + 1)
                # specs[i] = np.log10(resamp_series, out=np.zeros_like(resamp_series), where = (resamp_series!=0.0))[1:]
                specs[i] = resamp_series[1:]
                coords[i] = np.linspace(truncd_gyro_coords[0], truncd_gyro_coords[-1], coords.shape[1])

            # If the first point is a minimum
            spec = specs[i]
            if "SP" in lowFrequencyCleaningMethod:
                if np.argmin(specs[i]) == 0: 
                    stationary_point = int(next(i for i,(v0,v1) in enumerate(zip(spec[:-1], spec[1:])) if v0>v1))
                elif np.argmax(specs[i]) == 0: # Else if the first point is a maximum
                    stationary_point = int(next(i for i,(v0,v1) in enumerate(zip(spec[:-1], spec[1:])) if v0<v1))
                else:
                    continue
                after_sp = spec[stationary_point:]
                
                if lowFrequencyCleaningMethod == "minToSP":
                    before_sp = np.ones(stationary_point) * np.min(after_sp)
                elif lowFrequencyCleaningMethod == "meanToSP":
                    before_sp = np.ones(stationary_point) * np.mean(after_sp)
                else:
                    before_sp = np.linspace(np.mean(spec), spec[stationary_point], stationary_point)
                
                specs[i] = np.concatenate((before_sp, after_sp), axis = 0)
            else: # replace early frequencies up to less than known lowest possible harmonic (3MHz)
                
                replace_idx = np.argwhere(hz_coords < 2e6)[-1][-1]
                after_sp = spec[replace_idx:]
                if lowFrequencyCleaningMethod == "padMin":
                    before_sp = np.ones(replace_idx) * np.min(after_sp)
                elif lowFrequencyCleaningMethod == "padMean":
                    before_sp = np.ones(replace_idx) * np.mean(after_sp)

                specs[i] = np.concatenate((before_sp, after_sp), axis = 0)
        
        global_min = np.min([np.min(s) for s in specs])
        print(f"Global minimum : {global_min}")
        specs = 10.0 * np.log10(specs / global_min)
        
        inputData.append(specs)
    if includeFreqs:
        inputData.append(coords) # Append only the last set of coordinates (they should be the same for all fields)

    assert inputs["sim_ids"] == outputs["sim_ids"]
    assert inputs["sim_ids"] == list(sim_id_to_indexNumber.keys())

    # Reshape into 3D numpy array of shape (n_cases, n_channels, n_timepoints)
    inputData = np.array(inputData)
    print(f"Spectra in dB range from {np.min(inputData[0])}dB to {np.max(inputData[0])}dB.")
    inputSpectra = np.swapaxes(inputData, 0, 1)
    # outputs = np.array(list(outputs.values()))

    logFields = np.intersect1d(outputFields, logFields)

    # Sort and resample Cottrell
    sort_indices = np.argsort(cottrell_data["Frequency (MHz)"])
    equally_spaced_freqs = np.linspace(cottrell_data["Frequency (MHz)"].min(), cottrell_data["Frequency (MHz)"].max(), inputSpectra.shape[2])
    test_x = [np.interp(equally_spaced_freqs, np.sort(cottrell_data["Frequency (MHz)"]), cottrell_data["ICE Intensity (dB)"][sort_indices])]
    if includeFreqs:
        cottrell_gyro_freqs = np.linspace(cottrell_data["Frequency (MHz)"].min() / 17.0, cottrell_data["Frequency (MHz)"].max() / 17.0, inputSpectra.shape[2])
        test_x.append(cottrell_gyro_freqs)
    
    # True values (edge JET values )
    all_true_y = {"B0strength" : 2.21, "backgroundDensity" : 1.7E19, "beamFraction" : 1.5E-4, "pitch" : 0.4}

    train_x = inputSpectra

    test_x = np.array([np.swapaxes(np.array(test_x), 0, 1).T])
    # test_x[0][0] = scaler_train.fit_transform(test_x[0][0].reshape(-1, 1)).T # Only scale spectra, not frequencies
    
    all_abs_normalised_errors = {a : [] for a in algorithms}
    all_predictions = {a : [] for a in algorithms}
    all_prediction_sems = {a : [] for a in algorithms}
    all_prediction_sds = {a : [] for a in algorithms}

    all_results = []

    for output_field, output_values in outputs.items():

        if output_field not in outputFields:
            continue

        # ##### Debugging
        # pct_diffs = np.array([np.abs(v - all_true_y[output_field]) for v in output_values])
        # print(f"Closest indices to {output_field} {all_true_y[output_field]}: {pct_diffs.argsort()[:20]}")
        # continue
        # ##### /Debugging

        assert len(output_values) == inputSpectra.shape[0]
        output_values = np.array(output_values)
        true_y = all_true_y[output_field]
        
        if output_field in logFields:
            output_values = np.log10(output_values)
            true_y = np.log10(true_y)
        
        train_y, scaler_y = ml_utils.normalise_data(output_values)
        true_y_norm, _ = ml_utils.normalise_data([true_y], scaler_y)
        print(f"True output value: {all_true_y[output_field]} ({true_y_norm} normalised)")

        # Record denormalisation parameters
        # print(f"Original data mean: {np.mean(output_values)}, original data SD: {np.std(output_values)}")

        for algorithm in algorithms:

            # print(f"Building {algorithm} model for {output_field} from {inputSpectraNames}....")
            
            # Results
            result = ml_utils.TSRResult()
            result.output = output_field
            result.algorithm = algorithm
            
            tsr = ml_utils.get_algorithm(algorithm, nThreads)

            # print(f"Testing algorithm {algorithm} on Cottrell data....")
            # print("Training model....")
            
            # Fit
            predictions = []
            for r in range(nRepeats):
                print(f"Fitting and predicting repeat {r}...")
                tsr.fit(train_x, train_y)

                # Predict
                # print("Predicting Cottrell parameters based on model....")
                predictions.append(tsr.predict(test_x))
            prediction = np.mean(predictions)
            pred_var = np.var(predictions)
            pred_sd = np.std(predictions)
            pred_se = sem(predictions)

            # prediction = np.array([random.random()]) # Debugging
            # print(f"Fold inference time: {fold_inference_time_ns} CPU ns or {fold_inf_time_clock_ns} clock ns.")

            pred_denormed = ml_utils.denormalise_data(np.array([prediction]), scaler_y)
            pred_se_denormed = ml_utils.denormalise_data(np.array([pred_se]), scaler_y)
            pred_sd_denormed = ml_utils.denormalise_data(np.array([pred_sd]), scaler_y)
            if output_field in logFields:
                pred_denormed = 10.0**pred_denormed
                pred_se_denormed = 10.0**pred_se_denormed[0] - 10.0**scaler_y.mean_
                pred_sd_denormed = 10.0**pred_sd_denormed[0] - 10.0**scaler_y.mean_
            else:
                pred_se_denormed = pred_se_denormed[0] - scaler_y.mean_
                pred_sd_denormed = pred_sd_denormed[0] - scaler_y.mean_
            err_norm = prediction-true_y_norm[0]
            print(f"{algorithm} Mean prediction of {output_field}:  {prediction} (normalised) {pred_sd} (S.D.) {pred_se} (S.E.), {pred_denormed[0]}+-{pred_se_denormed} (original) -- {err_norm} normalised error")
            all_abs_normalised_errors[algorithm].append(abs(err_norm))
            all_predictions[algorithm].append(abs(pred_denormed[0]))
            all_prediction_sems[algorithm].append(pred_se_denormed)
            all_prediction_sds[algorithm].append(pred_sd_denormed)

            true_y_prelog = true_y if output_field not in logFields else 10.0**true_y
            results_dict = {
                "algorithm" : algorithm, 
                "field" : output_field, 
                "true_value" : true_y, 
                "true_value_before_log" : true_y_prelog, 
                "true_value_norm" : true_y_norm[0],
                "mean_norm_prediction" : prediction, 
                "mean_norm_error" : err_norm, 
                "var" : pred_var, 
                "std" : pred_sd, 
                "stderr" : pred_se[0], 
                "mean_denormed_prediction" : pred_denormed[0][0], 
                "mean_denormed_error" : pred_denormed[0][0] - true_y_prelog,
                "denormed_std" : pred_sd_denormed[0], 
                "denormed_stderr" : pred_se_denormed[0]
            }
            # print(results_dict)
            all_results.append(results_dict)

    # plt.subplots(figsize=(8.5, 8))
    # for algo, results in all_abs_normalised_errors.items():
    #     plt.scatter(outputFields, results, label = algo, s = 50, marker="s")
    # plt.ylim(-0.1, 1.5)
    # plt.axhline(y = 1.0, linestyle = "--", color="black")
    # plt.xlabel("Output")
    # plt.ylabel("Absolute normalised error [a.u.]")
    # plt.legend(loc='center', ncols = 2, bbox_to_anchor = (0.5, 1.2))
    # plt.tight_layout()
    # plt.grid()
    # plt.show()

    if not os.path.exists(resultsFilepath):
        if not resultsFilepath.name.endswith(".csv") and not resultsFilepath.exists():
            os.makedirs(resultsFilepath)
        elif not resultsFilepath.parent.exists():
            os.makedirs(resultsFilepath.parent)
    resultsFilepath = resultsFilepath if str(resultsFilepath).endswith(".csv") else resultsFilepath / "cottrell_regression_results.csv"
    with open(resultsFilepath, "w") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)

    if displayPlots:
        fig, axs = plt.subplots(len(outputFields), 1, figsize=(12,10))
        for i in range(len(outputFields)):
            for algo, results in all_predictions.items():
                if outputFields[i] == "backgroundDensity":
                    axs[i].errorbar(all_predictions[algo][i] / 10**20, epoch_utils.fieldNameToText(outputFields[i]), xerr=all_prediction_sds[algo][i] / 10**20, label = algo, ms = 12, marker="D", elinewidth=2.0, capsize=8.0, capthick=2.0)
                else:
                    axs[i].errorbar(all_predictions[algo][i], epoch_utils.fieldNameToText(outputFields[i]), xerr=all_prediction_sds[algo][i], label = algo, ms = 12, marker="D", elinewidth=2.0, capsize=8.0, capthick=2.0)
            
            if outputFields[i] == "B0strength":
                axs[i].axvline(x = all_true_y["B0strength"], color = "black", linestyle=":", lw = 2.0, label="Experimental value")
                axs[i].fill_between(x = [all_true_y["B0strength"] - 0.07, all_true_y["B0strength"] + 0.07], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), color = "black", alpha = 0.3)
            elif outputFields[i] == "pitch":
                axs[i].fill_between(x = [all_true_y["pitch"] - 0.05, all_true_y["pitch"] + 0.04], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), color = "black", alpha = 0.3)
            elif outputFields[i] == "backgroundDensity":
                axs[i].axvline(x = all_true_y["backgroundDensity"] / 10**20, color = "black", linestyle=":", lw = 2.0, label="Experimental value")
            else:
                axs[i].axvline(x = all_true_y[outputFields[i]], color = "black", linestyle=":", lw = 2.0, label="Experimental value")

        axs[0].legend(loc='center', ncols = 2, bbox_to_anchor = (0.5, 2.0))
        fig.supylabel("Output field", fontsize = 20)
        fig.supxlabel("Prediction", fontsize = 20)
        axs[2].set_xscale("log")
        axs[3].set_xscale("log")
        axs[2].xaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=False))
        axs[3].xaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
        plt.tight_layout()
        for ax in axs:
            ax.grid()
        plt.show()

        fig, axs = plt.subplots(len(outputFields), 1, figsize=(12,10))
        for i in range(len(outputFields)):
            for algo, _ in all_predictions.items():
                if outputFields[i] == "backgroundDensity":
                    axs[i].errorbar(all_predictions[algo][i] / 10**20, epoch_utils.fieldNameToText(outputFields[i]), xerr=all_prediction_sds[algo][i] / 10**20, label = algo, ms = 12, marker="D", elinewidth=2.0, capsize=8.0, capthick=2.0)
                else:
                    axs[i].errorbar(all_predictions[algo][i], epoch_utils.fieldNameToText(outputFields[i]), xerr=all_prediction_sds[algo][i], label = algo, ms = 12, marker="D", elinewidth=2.0, capsize=8.0, capthick=2.0)

            if outputFields[i] == "B0strength":
                axs[i].axvline(x = all_true_y["B0strength"], color = "black", linestyle=":", lw = 2.0, label="Experimental value")
                axs[i].fill_between(x = [all_true_y["B0strength"] - 0.07, all_true_y["B0strength"] + 0.07], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), color = "black", alpha = 0.3)
            elif outputFields[i] == "pitch":
                axs[i].fill_between(x = [all_true_y["pitch"] - 0.05, all_true_y["pitch"] + 0.04], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), color = "black", alpha = 0.3)
            elif outputFields[i] == "backgroundDensity":
                axs[i].axvline(x = all_true_y["backgroundDensity"] / 10**20, color = "black", linestyle=":", lw = 2.0, label="Experimental value")
            else:
                axs[i].axvline(x = all_true_y[outputFields[i]], color = "black", linestyle=":", lw = 2.0, label="Experimental value")

        axs[0].legend(loc='center', ncols = 2, bbox_to_anchor = (0.5, 2.0))
        axs[2].xaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=False))
        axs[3].xaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
        fig.supxlabel("Prediction", fontsize = 20)
        fig.supylabel("Output field", fontsize = 20)
        axs[2].set_xscale("log")
        axs[3].set_xscale("log")
        axs[0].set_xlim(1.0, 5.0)
        axs[1].set_xlim(0.0, 1.0)
        # axs[2].set_xlim(1E19, 1E20)
        axs[2].set_xlim(0.1, 1.0)
        axs[3].set_xlim(1E-4, 1E-2)
        plt.tight_layout()
        for ax in axs:
            ax.grid()
        plt.show()

def regress_trainLinear_multithreaded_beta(
    dataDirectory: Path,
    testDatapath: Path,
    testName: str,
    algorithms: list,
    resultsFilepath: Path,
    nThreads: int = 1,
    nRepeats: int = 1,
    displayPlots: bool = False,
    normaliseDB: bool = False,
    normalise01: bool = False,
    noise_freq_minimum: float = 5.0
):
    if displayPlots:
        SMALL_SIZE = 10
        MEDIUM_SIZE = 16
        BIGGER_SIZE = 20

        plt.rc('font', size=SMALL_SIZE)
        plt.rc('axes', titlesize=BIGGER_SIZE)
        plt.rc('axes', labelsize=BIGGER_SIZE)
        plt.rc('xtick', labelsize=MEDIUM_SIZE)
        plt.rc('ytick', labelsize=MEDIUM_SIZE)
        plt.rc('legend', fontsize=12)
        plt.rc('figure', titlesize=BIGGER_SIZE)

    aeon_only = np.all([str.startswith(a, "aeon") for a in algorithms])

    # Get filepaths
    training_dir = dataDirectory
    training_files = glob.glob(str(training_dir / "*.h5"))

    # Select configuration by experimental dataset
    if testName.lower() == "lhd":
        outputFields = [
            "B0", 
            "log(density)",
            "log(fi_conc)", 
            "pitch", 
            "background_temp"
        ]
        test_files = glob.glob(str(testDatapath / "*.dat"))
        test_true_params = pd.read_csv(testDatapath / "lhd_data_parameters.csv")
        csv_sep = r"\s+"
    elif testName.lower() == "jet":
        outputFields = [
            "B0", 
            "log(density)", 
            "log(fi_conc)",
            "pitch",
            "background_temp"
        ]
        test_files = glob.glob(str(testDatapath))
        test_true_params = pd.DataFrame.from_dict(
            {"filename": ["cottrell_93_experimental_data.csv"], "B0": [2.21], "log(density)": [19.23], "log(fi_conc)": [-3.82], "pitch": [0.4], "background_temp": [3.0]},
            orient="columns"
        )
        csv_sep = ","

    # Load simulated H5 training spectra
    inputData = []
    for f in training_files:
        data: xr.DataTree = xr.open_datatree(f)
        inputData.append(data)
        data.close()

    if len(inputData) == 0:
        raise Exception(f"No input data found at '{training_dir}' (searching for '*.h5')")

    inputFreqs = np.array(inputData[0]["spectra"].F)
    if len(inputData) > 1:
        assert np.allclose(inputData[0]["spectra"].F.data, inputData[1]["spectra"].F.data)
        inputParams = np.concat((np.array(inputData[0]["parameters"].X.data, dtype=np.float64), np.array(inputData[1]["parameters"].X.data, dtype=np.float64)), axis=1)
        inputSpectra = np.concat((np.array(inputData[0]["spectra"].Y.data, dtype=np.float64), np.array(inputData[1]["spectra"].Y.data, dtype=np.float64)), axis=1).T
    else:
        inputParams = np.array(inputData[0]["parameters"].X.data, dtype=np.float64)
        inputSpectra = np.array(inputData[0]["spectra"].Y.data, dtype=np.float64).T
    targetFields = {k: v for k, v in zip(outputFields, inputParams)}

    if aeon_only:
        inputSpectra = np.expand_dims(inputSpectra, axis=1)

    # Process Experimental test data files
    test_x = {}
    for f in test_files:
        test_data = pd.read_csv(f, sep=csv_sep, header=0, names=["frequency", "power"])
        max_lhd_frequency = float((test_data["frequency"].max() * u.MHz).value)
        max_training_freq = inputFreqs.max()
        max_common_freq = float(np.min([max_lhd_frequency, max_training_freq]))

        # Truncate
        test_data_trunc_sort = test_data[(test_data["frequency"] > 0.0) & (test_data["frequency"] < max_common_freq)].sort_values(by="frequency")

        # Binning and max-pooling
        clean_df = test_data_trunc_sort.drop_duplicates(subset=["frequency"], keep="first").sort_values("frequency")
        freqs_old = clean_df["frequency"].to_numpy()
        power_old = clean_df["power"].to_numpy()
        freqs_new = np.sort(inputFreqs)

        midpoints = (freqs_new[:-1] + freqs_new[1:]) / 2.0
        bin_edges = np.concatenate([
            [freqs_new[0] - (midpoints[0] - freqs_new[0])],
            midpoints,
            [freqs_new[-1] + (freqs_new[-1] - midpoints[-1])]
        ])

        power_max_pooled = np.zeros_like(freqs_new)
        for i in range(len(freqs_new)):
            bin_min = bin_edges[i]
            bin_max = bin_edges[i + 1]
            mask = (freqs_old >= bin_min) & (freqs_old < bin_max)
            if np.any(mask):
                power_max_pooled[i] = np.max(power_old[mask])
            else:
                power_max_pooled[i] = np.interp(freqs_new[i], freqs_old, power_old, left=0.0, right=0.0)

        test_data_resamp = pd.DataFrame({
            "frequency": freqs_new,
            "power": power_max_pooled
        })

        # Remove low frequency noise
        if noise_freq_minimum is not None:
            test_data_resamp.loc[test_data_resamp["frequency"] < noise_freq_minimum, "power"] = test_data_resamp["power"].min()

        assert np.allclose(freqs_new, test_data_resamp["frequency"])
        test_x[Path(f).name] = np.expand_dims(np.nan_to_num(test_data_resamp["power"]), axis=0)

    assert len(test_x) > 0

    # Normalization preprocessing
    if normaliseDB:
        global_input_min = np.min(np.where(inputSpectra == 0.0, np.inf, inputSpectra), axis=-1, keepdims=True)
        if testName.lower() == "lhd":
            global_input_min *= 10**(0.5)
        train_x = np.nan_to_num(10.0 * np.log10(inputSpectra / global_input_min), posinf=0.0, neginf=0.0)
    elif normalise01:
        min_vals = np.min(inputSpectra, axis=-1, keepdims=True)
        max_vals = np.max(inputSpectra, axis=-1, keepdims=True)
        val_range = max_vals - min_vals
        train_x = np.nan_to_num((inputSpectra - min_vals) / val_range, posinf=0.0, neginf=0.0)

        for name, x in test_x.items():
            min_vals = np.min(x, axis=-1, keepdims=True)
            max_vals = np.max(x, axis=-1, keepdims=True)
            val_range = max_vals - min_vals
            test_x[name][0] = np.nan_to_num((x - min_vals) / val_range, posinf=0.0, neginf=0.0)
    else:
        train_x = inputSpectra

    # Ensure correct datatype and contiguous array
    train_x = np.ascontiguousarray(train_x, dtype=np.float64)
    for spec_name, spec_vals in test_x.items():
        test_x[spec_name] = np.ascontiguousarray(spec_vals, dtype=np.float64)
        # for i in range(450,453):
        #     plt.plot(test_x[spec_name][0])
        #     plt.plot(train_x[i][0], label = f"training spectrum #{i}")
        #     plt.legend()
        #     plt.show()

    # Set worker processes and ensure 1 model thread per worker process
    model_threads = 1
    max_workers = max(1, nThreads // model_threads)

    all_tasks = []
    scalers_by_field = {}
    task_id_counter = 0

    for output_field, output_values in targetFields.items():
        if output_field not in outputFields:
            continue

        output_values = np.array(output_values)
        train_y, scaler_y = ml_utils.normalise_data(output_values)
        scalers_by_field[output_field] = (train_y, scaler_y)

        for algo in algorithms:
            for comp_name, comp_spectrum in test_x.items():
                true_y = test_true_params[test_true_params["filename"] == comp_name][output_field].values[0]

                for r in range(nRepeats):
                    all_tasks.append({
                        "task_id": task_id_counter,
                        "output_field": output_field,
                        "algorithm": algo,
                        "comp_name": comp_name,
                        "comp_spectrum": comp_spectrum,
                        "train_x": train_x,
                        "train_y": train_y,
                        "scaler_y": scaler_y,
                        "true_y": true_y,
                        "repeat_idx": r,
                        "model_threads": model_threads
                    })
                    task_id_counter += 1

    raw_predictions_group = {}

    print(f"Executing {len(all_tasks)} experimental tasks concurrently across {max_workers} worker processes...")

    # ProcessPoolExecutor guarantees 100% memory and C-state isolation
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_process_experimental_repeat, task)
            for task in all_tasks
        ]

        for future in as_completed(futures):
            res = future.result()
            key = (res["output_field"], res["algorithm"], res["comp_name"])
            
            if key not in raw_predictions_group:
                raw_predictions_group[key] = {
                    "predictions": [],
                    "true_y": res["true_y"],
                    "true_y_norm": res["true_y_norm"]
                }
            raw_predictions_group[key]["predictions"].append(res["prediction"])

    # Aggregate repeat predictions & format outputs
    all_results = []

    for (output_field, algorithm, comp_name), data in raw_predictions_group.items():
        _, scaler_y = scalers_by_field[output_field]
        predictions = data["predictions"]
        true_y = data["true_y"]
        true_y_norm = data["true_y_norm"]

        prediction = float(np.mean(predictions))
        pred_var = float(np.var(predictions)) if len(predictions) > 1 else 0.0
        pred_sd = float(np.std(predictions)) if len(predictions) > 1 else 0.0
        pred_se = float(sem(predictions)) if len(predictions) > 1 else 0.0

        pred_denormed = ml_utils.denormalise_data(np.array([prediction]), scaler_y)
        pred_se_denormed = ml_utils.denormalise_data(np.array([pred_se]), scaler_y)
        pred_sd_denormed = ml_utils.denormalise_data(np.array([pred_sd]), scaler_y)

        pred_se_denormed_val = float(pred_se_denormed[0][0] - scaler_y.mean_[0])
        pred_sd_denormed_val = float(pred_sd_denormed[0][0] - scaler_y.mean_[0])
        err_norm = float(prediction - true_y_norm)
        mean_denormed_pred = float(pred_denormed[0][0])

        print(
            f"[{algorithm} - {output_field} - {comp_name}] Mean prediction: {prediction:.5f} (norm) | "
            f"Denormed: {mean_denormed_pred:.5f} ± {pred_se_denormed_val:.5f} | Norm Error: {err_norm:.5f}"
        )

        results_dict = {
            "algorithm": algorithm,
            "field": output_field,
            "true_filename": comp_name,
            "true_value": true_y,
            "true_value_before_log": true_y,
            "true_value_norm": true_y_norm,
            "mean_norm_prediction": prediction,
            "mean_norm_error": err_norm,
            "var": pred_var,
            "std": pred_sd,
            "stderr": pred_se,
            "mean_denormed_prediction": mean_denormed_pred,
            "mean_denormed_error": mean_denormed_pred - true_y,
            "denormed_std": pred_sd_denormed_val,
            "denormed_stderr": pred_se_denormed_val
        }
        all_results.append(results_dict)

    # Save output CSV
    results_path_obj = Path(resultsFilepath)
    if not results_path_obj.name.endswith(".csv"):
        results_path_obj = results_path_obj / "lhd_regression_results.csv"

    results_path_obj.parent.mkdir(parents=True, exist_ok=True)

    if len(all_results) > 0:
        with open(results_path_obj, "w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        print(f"Results successfully written to: {results_path_obj.resolve()}")

def regress_trainLinear(
        dataDirectory : Path,
        outputFields : list,
        algorithms : list,
        testDatapath : Path,
        testName : str = "lhd",
        resultsFilepath : Path = None,
        nRepeats : int = 10,
        nThreads : int = 1,
        noise_freq_minimum : float = 5.0,
        normalise01 : bool = False,
        normaliseDB : bool = False,
        displayPlots : bool = False
):
    if displayPlots:
        SMALL_SIZE = 10
        MEDIUM_SIZE = 16
        BIGGER_SIZE = 20

        plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
        plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
        plt.rc('axes', labelsize=BIGGER_SIZE)    # fontsize of the x and y labels
        plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
        plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
        plt.rc('legend', fontsize=12)    # legend fontsize
        plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

    aeon_only = np.all([str.startswith(a, "aeon") for a in algorithms])

    # Get filepaths
    training_dir = dataDirectory
    training_files = glob.glob(str(training_dir / "*.h5"))

    # Modify behaviour based on whether we're testing on LHD or JET experimental data
    if testName.lower() == "lhd":
        outputFields = [
            "B0", 
            "log(density)",
            "log(fi_conc)", 
            "pitch", 
            "background_temp"
        ]
        test_files = glob.glob(str(testDatapath / "*.dat"))
        test_true_params = pd.read_csv(testDatapath / "lhd_data_parameters.csv")
        csv_sep = r"\s+"
    elif testName.lower() == "jet":
        outputFields = [
            "B0", 
            "log(density)", 
            "log(fi_conc)",
            "pitch",
            "background_temp"
        ]
        test_files = glob.glob(str(testDatapath))
        test_true_params = pd.DataFrame.from_dict(
            {"filename": ["cottrell_93_experimental_data.csv"], "B0" : [2.21], "log(density)" : [19.23], "log(fi_conc)" : [-3.82], "pitch" : [0.4], "background_temp" : [3.0]}, orient="columns"
        )
        csv_sep = ","

    # JWSC h5 simulation data schema:
    # spectra/F == frequencies
    # spectra/Y == growth rates
    # parameters/X == input values
    inputData = []
    for f in training_files:
        data : xr.DataTree = xr.open_datatree(f)
        inputData.append(data)
        data.close()

    if len(inputData) == 0:
        raise Exception(f"No input data found at '{training_dir}' (searching for '*.h5')")

    inputFreqs = np.array(inputData[0]["spectra"].F, dtype=np.float64)
    if len(inputData) > 1:
        assert np.allclose(inputData[0]["spectra"].F.data, inputData[1]["spectra"].F.data)
        inputParams = np.concat((np.array(inputData[0]["parameters"].X.data, dtype=np.float64), np.array(inputData[1]["parameters"].X.data, dtype=np.float64)), axis=1)
        inputSpectra = np.concat((np.array(inputData[0]["spectra"].Y.data, dtype=np.float64), np.array(inputData[1]["spectra"].Y.data, dtype=np.float64)), axis=1).T
    else:
        inputParams = np.array(inputData[0]["parameters"].X.data, dtype=np.float64)
        inputSpectra = np.array(inputData[0]["spectra"].Y.data, dtype=np.float64).T
    targetFields = {k : v for k, v in zip(outputFields, inputParams)}

    # Ensure fields match correct values
    print(f"B0 min: {targetFields['B0'].min()}")
    print(f"B0 max: {targetFields['B0'].max()}")
    print(f"log(density) min: {targetFields['log(density)'].min()}")
    print(f"log(density) max: {targetFields['log(density)'].max()}")
    print(f"log(fi_conc) min: {targetFields['log(fi_conc)'].min()}")
    print(f"log(fi_conc) max: {targetFields['log(fi_conc)'].max()}")
    print(f"pitch min: {targetFields['pitch'].min()}")
    print(f"pitch max: {targetFields['pitch'].max()}")
    # print(f"temp min: {targetFields["background_temp"].min()}")
    # print(f"temp max: {targetFields["background_temp"].max()}")

    # Reshape into 3D numpy array of shape (n_cases, n_channels, n_timepoints)
    if aeon_only:
        inputSpectra = np.expand_dims(inputSpectra, axis = 1)

    # Get Experimental LHD data
    test_x = {}
    for f in test_files:
        test_data = pd.read_csv(f, sep = csv_sep, header=0, names = ["frequency", "power"], dtype=np.float64)
        max_lhd_frequency = float((test_data["frequency"].max() * u.MHz).value)
        max_training_freq = inputFreqs.max()
        max_common_freq = float(np.min([max_lhd_frequency, max_training_freq]))
        print(f"Max freq in simulated linear data: {max_training_freq} (len {len(inputFreqs)}), max in LHD experimental data: {max_lhd_frequency} (len {test_data.shape[0]}), truncating to {max_common_freq}...")
        # lhd_data.plot(x = "frequency", y = "power")
        # plt.title(Path(f).name)
        # plt.show()
        
        # Truncate
        test_data_trunc_sort = test_data[(test_data["frequency"] > 0.0) & (test_data["frequency"] < max_common_freq)].sort_values(by = "frequency")
        print(f"Simulated linear data length: {len(inputFreqs)}, LHD experimental data length: {test_data_trunc_sort.shape[0]}")
        # lhd_data_trunc_sort.plot(x = "frequency", y = "power")
        # plt.title(Path(f).name)
        # plt.show()

        # Resample and interpolate
        clean_df = test_data_trunc_sort.drop_duplicates(subset=["frequency"], keep="first").sort_values("frequency")
        freqs_old = clean_df["frequency"].to_numpy(dtype=np.float64)
        power_old = clean_df["power"].to_numpy(dtype=np.float64)
        freqs_new = np.sort(inputFreqs)

        # Binning for max-pooling operation
        # Midpoints define the boundaries between adjacent target frequencies
        midpoints = (freqs_new[:-1] + freqs_new[1:]) / 2.0
        bin_edges = np.concatenate([
            [freqs_new[0] - (midpoints[0] - freqs_new[0])], # Left boundary of first bin
            midpoints,
            [freqs_new[-1] + (freqs_new[-1] - midpoints[-1])] # Right boundary of last bin
        ])

        # Apply Max-Pooling over each bin window
        power_max_pooled = np.zeros_like(freqs_new)
        for i in range(len(freqs_new)):
            bin_min = bin_edges[i]
            bin_max = bin_edges[i + 1]
            
            # Identify original points falling inside the current frequency bin
            mask = (freqs_old >= bin_min) & (freqs_old < bin_max)
            
            if np.any(mask):
                # Extract peak height inside this bin
                power_max_pooled[i] = np.max(power_old[mask])
            else:
                # Fallback to linear interpolation for empty bins (sparse regions without points)
                power_max_pooled[i] = np.interp(freqs_new[i], freqs_old, power_old, left=0.0, right=0.0)

        test_data_resamp = pd.DataFrame({
            "frequency": freqs_new,
            "power": power_max_pooled
        })

        # Remove low freq noise
        test_data_resamp.loc[test_data_resamp["frequency"] < noise_freq_minimum, "power"] = test_data_resamp["power"].min() # Below 3MHz is electron noise

        # # Plot comparison
        # plt.figure(figsize=(10, 5))
        # plt.plot(freqs_old, power_old, label=f"Original Non-Uniform ({len(freqs_old)} pts)", alpha=0.5)
        # plt.plot(freqs_new, lhd_data_resamp["power"], label=f"Max-Pooled Uniform ({len(freqs_new)} pts)", linestyle="--", color="orange")
        # plt.legend()
        # plt.show()

        assert np.allclose(freqs_new, test_data_resamp["frequency"])

        test_x[Path(f).name] = np.expand_dims(np.nan_to_num(test_data_resamp["power"]), axis = 0)

    assert len(test_x) > 0

    # #########
    # Experiment with amplitude normalisation here -- 
    # either 0-1 normalisation for both test and train, or dB scale equivalence (compare to the test LHD data)
    # #########
    if normaliseDB:
        global_input_min = np.min(np.where(inputSpectra == 0.0, np.inf, inputSpectra), axis=-1, keepdims=True)
        if testName == "lhd":
            global_input_min *= 10**(0.5)
        train_x = np.nan_to_num(10.0 * np.log10(inputSpectra / global_input_min), posinf=0.0,  neginf=0.0)
    elif normalise01:
        min_vals = np.min(inputSpectra, axis=-1, keepdims=True)
        max_vals = np.max(inputSpectra, axis=-1, keepdims=True)
        val_range = max_vals - min_vals
        train_x = np.nan_to_num((inputSpectra - min_vals) / val_range, posinf=0.0,  neginf=0.0)

        for name, x in test_x.items():
            min_vals = np.min(x, axis=-1, keepdims=True)
            max_vals = np.max(x, axis=-1, keepdims=True)
            val_range = max_vals - min_vals
            test_x[name][0] = np.nan_to_num((x - min_vals) / val_range, posinf=0.0,  neginf=0.0)
    else:
        train_x = inputSpectra

    # Ensure correct datatype and contiguous array
    train_x = np.ascontiguousarray(train_x, dtype=np.float64)
    for spec_name, spec_vals in test_x.items():
        test_x[spec_name] = np.ascontiguousarray(spec_vals, dtype=np.float64)

    # for x in train_x:
    #     plt.plot(inputFreqs, x[0], label = "training case")
    #     plt.plot(inputFreqs, test_x[Path(test_files[0]).name][0], label = "test case")
    #     plt.legend()
    #     plt.show()

    all_abs_normalised_errors = {a : [] for a in algorithms}
    all_predictions = {a : [] for a in algorithms}
    all_prediction_sems = {a : [] for a in algorithms}
    all_prediction_sds = {a : [] for a in algorithms}

    all_results = []

    # True values (edge LHD values )
    # all_true_y = {"B0" : 1.581, "log(density)" : 19.53, "log(fi_conc)" : -4.0, "pitch" : 0.25, "background_temp" : 50}

    for output_field, output_values in targetFields.items():

        if output_field not in outputFields:
            continue

        print(f"Regressing spectra against {output_field}...")

        assert len(output_values) == inputSpectra.shape[0]
        output_values = np.array(output_values)
        
        train_y, scaler_y = ml_utils.normalise_data(output_values)

        # Record denormalisation parameters
        print(f"Original data mean: {np.mean(output_values)}, original data SD: {np.std(output_values)}")

        for algorithm in algorithms:

            print(f"Building {algorithm} model for {output_field}....")
            
            # Results
            result = ml_utils.TSRResult()
            result.output = output_field
            result.algorithm = algorithm
            
            tsr = ml_utils.get_algorithm(algorithm, nThreads)
            
            # Fit
            for comp_name, comp_spectrum in test_x.items():

                true_y = test_true_params[test_true_params["filename"] == comp_name][output_field].values[0]
                true_y_norm, _ = ml_utils.normalise_data([true_y], scaler_y)

                predictions = []
                for r in range(nRepeats):
                    print(f"Fitting and predicting repeat {r}...")
                    tsr.fit(train_x, train_y)

                    # Predict
                    predictions.append(tsr.predict(comp_spectrum))
                prediction = np.mean(predictions)
                pred_var = np.var(predictions)
                pred_sd = np.std(predictions)
                pred_se = sem(predictions)

                pred_denormed = ml_utils.denormalise_data(np.array([prediction]), scaler_y)
                pred_se_denormed = ml_utils.denormalise_data(np.array([pred_se]), scaler_y)
                pred_sd_denormed = ml_utils.denormalise_data(np.array([pred_sd]), scaler_y)
                pred_se_denormed = pred_se_denormed[0] - scaler_y.mean_
                pred_sd_denormed = pred_sd_denormed[0] - scaler_y.mean_
                err_norm = prediction-true_y_norm[0]
                print(f"{algorithm} Mean prediction of {output_field}:  {prediction} (normalised) {pred_sd} (S.D.) {pred_se} (S.E.), {pred_denormed[0]}+-{pred_se_denormed} (original) -- {err_norm} normalised error")
                all_abs_normalised_errors[algorithm].append(abs(err_norm))
                all_predictions[algorithm].append(abs(pred_denormed[0]))
                all_prediction_sems[algorithm].append(pred_se_denormed)
                all_prediction_sds[algorithm].append(pred_sd_denormed)

                results_dict = {
                    "algorithm" : algorithm, 
                    "field" : output_field, 
                    "true_filename" : comp_name,
                    "true_value" : true_y, 
                    "true_value_before_log" : true_y, 
                    "true_value_norm" : true_y_norm[0],
                    "mean_norm_prediction" : prediction, 
                    "mean_norm_error" : err_norm, 
                    "var" : pred_var, 
                    "std" : pred_sd, 
                    "stderr" : pred_se[0], 
                    "mean_denormed_prediction" : pred_denormed[0][0], 
                    "mean_denormed_error" : pred_denormed[0][0] - true_y,
                    "denormed_std" : pred_sd_denormed[0], 
                    "denormed_stderr" : pred_se_denormed[0]
                }
                # print(results_dict)
                all_results.append(results_dict)

    if not os.path.exists(resultsFilepath):
        if not resultsFilepath.name.endswith(".csv") and not resultsFilepath.exists():
            os.makedirs(resultsFilepath)
        elif not resultsFilepath.parent.exists():
            os.makedirs(resultsFilepath.parent)
    resultsFilepath = resultsFilepath if str(resultsFilepath).endswith(".csv") else resultsFilepath / "lhd_regression_results.csv"
    with open(resultsFilepath, "w") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)

def regress_scanArgs(
        directory : Path,
        inputSpectraNames : list,
        outputFields : list,
        logFields : list,
        algorithms : list,
        includeFreqs : bool = True,
        normalise : bool = True,
        logInputs : bool = True,
        resultsFilepath : Path = None,
        doPlot : bool = True,
        noTitle : bool = False,
        hydraTypeArgs : list = [],
        mRocketTypeArgs : list = [],
        rocketTypeArgs : list = [],
        rdstTypeArgs : list = [],
        c22TypeArgs : list = [],
        nThreads : int = 1
):
    # Initialise results objects
    battery = ml_utils.TSRBattery()
    allPredictionsRecord = []
    battery.package = "Aeon"


    data_dir = directory
    data_files = glob.glob(str(data_dir / "*.nc")) 
    if len(data_files) < 1:
        data_dir = directory / "data"
        data_files = glob.glob(str(data_dir / "*.nc"))
        if len(data_files) < 1:
            print(f"No files found in {directory} or {directory / 'data'}")
            raise RuntimeError(f"No files found in {directory} or {directory / 'data'}")
    battery.directory = str(directory.resolve())
    battery.algorithms = algorithms
    battery.normalised = normalise

    # Input data
    inputs = {name : [] for name in inputSpectraNames}
    inputs = ml_utils.read_data(data_files, inputs, with_names = True, with_coords = True, denorm_coords = True)
    battery.inputSpectra = np.array(inputSpectraNames)

    # Output data
    outputs = {outputField : [] for outputField in outputFields}
    outputs = ml_utils.read_data(data_files, outputs, with_names = False, with_coords = False)
    battery.outputFields = np.array(outputFields)
    battery.numOutputs = len(outputs.keys())

    if "B0angle" in outputs:
        transf = np.array(outputs["B0angle"])
        outputs["B0angle"] = np.abs(transf - 90.0) 

    spec_lengths = []
    for field in inputSpectraNames:
        spec_lengths.extend([len(s) for s in inputs[field]])
    min_l = np.min(spec_lengths)
    print(f"Max spec length: {np.max(spec_lengths)} min spec length: {min_l}")
    max_common_coord = np.max([c[-1] for c in [inputs[f"{inputSpectrumName}_coords"] for inputSpectrumName in inputSpectraNames]])
    
    inputData = []
    for field in inputSpectraNames:
        specs = inputs[field]
        coords = inputs[f"{field}_denorm_coords"]
        for i in range(len(specs)):
            if len(specs[i]) > min_l:
                truncd_series, truncd_coords = ml_utils.truncate_series(specs[i], inputs[f"{field}_denorm_coords"][i], max_common_coord)
                resamp_series, resamp_coords = ml_utils.resample_series(truncd_series, truncd_coords, min_l, f"{field.split('/')[0]}_run_{inputs['sim_ids'][i]}", directory / "spectra_homogenisation/")
                specs[i] = resamp_series
                coords[i] = resamp_coords
        spec_data = specs
        if logInputs:
            for i in range(len(spec_data)):
                trace = spec_data[i] 
                spec_data[i] = [np.log10(trace[1]) if trace[1] != 0.0 else 0.0] + np.log10(trace[1:]).tolist()
        inputData.append(spec_data)
    if includeFreqs:
        inputData.append(coords) # Append only the last set of coordinates (they should be the same for all fields)

    # Reshape into 3D numpy array of shape (n_cases, n_channels, n_timepoints)
    inputSpectra = np.swapaxes(np.array(inputData), 0, 1)
    # outputs = np.array(list(outputs.values()))

    logFields = np.intersect1d(outputFields, logFields)
    battery.logFields = np.array(logFields)
    battery.original_output_means = dict.fromkeys(outputFields)
    battery.original_output_stdevs = dict.fromkeys(outputFields)

    battery.equalLengthTimeseries = True
    battery.numObservations = inputSpectra.shape[0]
    battery.numInputDimensions = inputSpectra.shape[1]
    battery.numTimepointsIfEqual = inputSpectra.shape[2]
    battery.multivariate = battery.numInputDimensions > 1

    battery.cvStrategy = "LeaveOneOut"
    battery.cvFolds = 100
    battery.cvRepeats = 1
    battery.results = []

    trainingTimeTotal_ns = 0
    cvTimeTotal_ns = 0
    fold_training_times_ns = []
    fold_inference_times_cpu_ns = []
    fold_inference_times_clock_ns = []

    # Dumb hack
    best_results = {"backgroundDensity" : 0.598, "beamFraction" : 0.312, "B0strength" : 0.505, "pitch" : 0.531}

    clock_time_start = time.time()
    cv_time_start = time.process_time_ns()
    for output_field, output_values in outputs.items():
        
        assert len(output_values) == inputSpectra.shape[0]
        case_indices = np.arange(len(output_values))
        output_values = np.array(output_values)
        cv = LeaveOneOut()
        tt_split = list(enumerate(cv.split(case_indices)))

        if output_field in logFields:
            output_values = np.log10(output_values)

        # Record denormalisation parameters
        _, scaler = ml_utils.normalise_data(output_values)
        print(f"Original data mean: {np.mean(output_values)}, original data SD: {np.std(output_values)}")
        print(f"Mean (0.0) in normalised RMSE units is {scaler.mean_} in original {output_field} units (or {10**scaler.mean_} in log space).")
        print(f"SD in normalised RMSE units is {np.sqrt(scaler.var_)} in original {output_field} units (or {10**np.sqrt(scaler.var_)} in log space).")
        print(f"Best RMSE = {best_results[output_field]}, which denormalises to {scaler.inverse_transform([[best_results[output_field]]])[0][0] - scaler.mean_[0]}, or {10**scaler.inverse_transform([[best_results[output_field]]])[0][0]} in log space.")
        print(f"ALT LOG: Best RMSE high = {10**(scaler.mean_[0] + (np.sqrt(scaler.var_) * best_results[output_field]))}")
        print(f"ALT LOG: Best RMSE low = {10**(scaler.mean_[0] - (np.sqrt(scaler.var_) * best_results[output_field]))}")
        battery.original_output_means[output_field] = scaler.mean_
        battery.original_output_stdevs[output_field] = np.sqrt(scaler.var_)

        for algorithm in algorithms:

            if algorithm in ["aeon.HydraRegressor", "aeon.MultiRocketHydraRegressor"]:
                algoArgs = hydraTypeArgs
            elif algorithm == "aeon.MultiRocketRegressor":
                algoArgs = mRocketTypeArgs
            elif algorithm == "aeon.RocketRegressor":
                algoArgs = rocketTypeArgs
                # Try higher alpha constraints to heavily penalise large coefficients
                strong_ridge = RidgeCV(alphas=[10.0, 100.0, 1000.0])
                algoArgs.append({"estimator" : strong_ridge})
            elif algorithm == "aeon.RDSTRegressor":
                algoArgs = rdstTypeArgs
            elif algorithm == "aeon.Catch22Regressor":
                algoArgs = c22TypeArgs
                strong_ridge = RidgeCV(alphas=[10.0, 100.0, 1000.0])
                shallow_forest = RandomForestRegressor(
                    n_estimators=150,
                    max_depth=3,
                    min_samples_leaf=8,
                    max_features="sqrt", # Only look at ~4-5 features per split
                    random_state=42
                )
                algoArgs.append({"estimator" : strong_ridge})
                algoArgs.append({"estimator" : shallow_forest})
            else:
                algoArgs = [{}]

            for argSet in algoArgs:

                print(f"Building {algorithm} model for {output_field} from {inputSpectraNames} with args {argSet}....")
                
                # Results
                result = ml_utils.TSRResult()
                result.output = output_field
                result.algorithm = algorithm
                
                tsr = ml_utils.get_algorithm(algorithm, nThreads, **argSet)

                for argName, argVal in argSet.items():
                    if not ml_utils.is_jsonable(argVal):
                        argSet[argName] = type(argVal).__name__
                result.algorithmArgs = argSet

                # CV Folds
                all_test_indices = []
                all_test_points = []
                all_train_R2s = []
                all_test_R2s = []
                all_predictions = []
                all_test_points_denormed = []
                all_predictions_denormed = []
                
                for fold, (train, test) in tt_split:
                    fold_start_training_time = time.process_time_ns()
                    print(f"Fold: {fold} (test indices: {test})....")
                    # print(f"    Train indices: {train}")
                    # print(f"    Test indices:  {test}")

                    train_x = [inputSpectra[t] for t in train]
                    train_y = output_values[train]
                    test_x = [inputSpectra[t] for t in test]
                    test_y = output_values[test]

                    # Renormalise for each split
                    train_y, scaler = ml_utils.normalise_data(train_y)
                    test_y, _ = ml_utils.normalise_data(test_y, scaler = scaler)
                    print(f"scaler mean: {scaler.mean_}")
                    print(f"1.0 in normalised RMSE units is {scaler.inverse_transform([[1.0]])} in original {output_field} units (may be logged).")

                    print("    Training model....")
                    # Fit
                    tsr.fit(train_x, train_y)
                    fold_end_training_time = time.process_time_ns()
                    
                    # Timing
                    fold_time_ns = fold_end_training_time - fold_start_training_time
                    fold_training_times_ns.append(fold_time_ns)
                    trainingTimeTotal_ns += fold_time_ns
                    # print(f"Fold training time: {fold_time_ns / 1E9} s")

                    # Predict
                    fold_inf_time_clock_start = time.perf_counter_ns()
                    fold_inference_time_start = time.process_time_ns()
                    predictions = tsr.predict(test_x)
                    fold_inf_time_clock_end = time.perf_counter_ns()
                    fold_inference_time_end = time.process_time_ns()
                    fold_inference_time_ns = fold_inference_time_end - fold_inference_time_start
                    fold_inf_time_clock_ns = fold_inf_time_clock_end - fold_inf_time_clock_start
                    fold_inference_times_cpu_ns.append(fold_inference_time_ns)
                    fold_inference_times_clock_ns.append(fold_inf_time_clock_ns)
                    # print(f"Fold inference time: {fold_inference_time_ns} CPU ns or {fold_inf_time_clock_ns} clock ns.")

                    preds_denormed = ml_utils.denormalise_data(predictions, scaler)
                    test_y_denormed = ml_utils.denormalise_data(test_y, scaler)
                    if output_field in logFields:
                        preds_denormed = 10.0**preds_denormed
                        test_y_denormed = 10.0**test_y_denormed
                    print(f"    Predictions:  {predictions} (normalised), {preds_denormed} (original)")
                    print(f"    Ground truth: {test_y} (normalised), {test_y_denormed} (original)")
                    # score = tsr.score(test_x, test_y, metric='r2')
                    # all_test_R2s.append(score)
                    skl_rmse = root_mean_squared_error(test_y, predictions)
                    training_r2 = tsr.score(train_x, train_y, metric='r2')
                    all_train_R2s.append(training_r2)
                    # print(f"    knn r2:       {score}")
                    # print(f"    sklearn rmse: {skl_rmse} (actuals S.D.: {np.std(test_y)})")

                    all_test_indices.extend(test.tolist())
                    all_test_points.extend(test_y.tolist())
                    all_test_points_denormed.extend(test_y_denormed)
                    all_predictions.extend(list(predictions))
                    all_predictions_denormed.extend(preds_denormed)

                    # Log predictions
                    testLens = [len(predictions), len(test), len(test_y), len(test_y_denormed), len(predictions), len(preds_denormed)]
                    assert len(set(testLens)) == 1 # All lists have equal length
                    for i in range(len(predictions)):
                        predRecord = ml_utils.TSRPrediction(
                            algorithm=algorithm,
                            inputChannels=np.array(inputSpectraNames),
                            outputQuantity=output_field,
                            datapoint_ID=test[i],
                            fold_ID=fold,
                            trueValue_normalised=test_y[i],
                            trueValue_denormalised=test_y_denormed[i][0],
                            trueValue_denormalised_log10=np.log10(test_y_denormed[i][0]),
                            predictedValue_normalised=predictions[i],
                            predictedValue_denormalised=preds_denormed[i][0],
                            predictedValue_denormalised_log10=np.log10(preds_denormed[i][0])
                        )
                        allPredictionsRecord.append(predRecord)

                rmse, rmse_var, rmse_se = ml_utils.root_mean_squared_error(all_predictions, all_test_points)
                r2 = r2_score(all_test_points, all_predictions)

                mean_training_r2 = np.mean(all_train_R2s)
                train_r2_sem = sem(all_train_R2s)
                train_r2_var = np.var(all_train_R2s)
                
                summary_str = f"{output_field} -- {algorithm}: Mean r2 = {r2:.5f}, mean RMSE: {rmse:.5f}+-{rmse_se:.5f}"
                # print("--------------------------------------------------------------------------------------------------------------------------")
                print(summary_str)
                print("--------------------------------------------------------------------------------------------------------------------------")
                result.cvR2_mean = r2
                result.cvRMSE_mean = rmse
                result.cvRMSE_var = rmse_var
                result.cvRMSE_stderr = rmse_se
                result.cvMAE_mean = mean_absolute_error(y_true=all_test_points, y_pred=all_predictions, multioutput="uniform_average")
                mae_all = mean_absolute_error(y_true=all_test_points, y_pred=all_predictions, multioutput="raw_values")
                result.cvMAE_var = np.var(mae_all)
                result.cvMAE_stderr = sem(mae_all)
                result.cvMAPE_mean = mean_absolute_percentage_error(y_true=all_test_points, y_pred=all_predictions, multioutput="uniform_average")
                mape_all = mean_absolute_percentage_error(y_true=all_test_points, y_pred=all_predictions, multioutput="raw_values")
                result.cvMAPE_var = np.var(mape_all)
                result.cvMAPE_stderr = sem(mape_all)
                result.trainR2_mean = mean_training_r2
                result.trainR2_stderr = train_r2_sem
                result.trainR2_var = train_r2_var

                battery.results.append(result)

                # if doPlot:
                #     plot_predictions(
                #         algorithm_name = algorithm,
                #         field = output_field,
                #         sim_ids = all_test_indices, 
                #         truth = all_test_points_denormed,
                #         preds = all_predictions_denormed,
                #         r2 = result.cvR2_mean,
                #         rmse = result.cvRMSE_mean,
                #         saveFolder = resultsFilepath.parent / "predictions" / algorithm, 
                #         doLog = output_field in logFields,
                #         noTitle = noTitle
                #     )
    
    clock_time_end = time.time()
    cv_time_end = time.process_time_ns()
    cvTimeTotal_ns = cv_time_end - cv_time_start
    clock_time = clock_time_end - clock_time_start
    # print(f"Clock time: {clock_time / 60.0} min. Process time: {cvTimeTotal_ns / 6E10} min.")

    battery.cvTimeTotal_CPUhours = float(cvTimeTotal_ns) / 3.6E12
    battery.inferenceTimeMeanPerFold_CPUns = int(np.rint(np.mean(fold_inference_times_cpu_ns)))
    battery.inferenceTimeMeanPerFold_CPUms = float(battery.inferenceTimeMeanPerFold_CPUns) / 1E6
    battery.inferenceTimeMeanPerFold_ClockNs = int(np.rint(np.mean(fold_inference_times_clock_ns)))
    battery.inferenceTimeMeanPerFold_ClockMs = float(battery.inferenceTimeMeanPerFold_ClockNs) / 1E6
    battery.trainingTimeMeanPerFold_CPUhours = np.mean(fold_training_times_ns)  / 3.6E12
    battery.trainingTimeTotal_CPUns = trainingTimeTotal_ns
    battery.trainingTimeTotal_CPUhours = float(trainingTimeTotal_ns) / 3.6E12

    # Write results and all predictions
    ml_utils.write_ML_result_to_file(battery, resultsFilepath)
    # if len(allPredictionsRecord) > 0:
    #     with open(resultsFilepath.parent / "predictions" / f"{resultsFilepath.name.replace('.json', '').replace('.', '')}_predictions.csv", "w") as f:
    #         w = DataclassWriter(f, allPredictionsRecord, ml_utils.TSRPrediction)
    #         w.write()

def regress_scanFrequencies(
        dataDirectory : Path,
        inputSpectraNames : list,
        outputFields : list,
        logFields : list,
        algorithms : list,
        frequencyBandwidths : list,
        resultsFilepath : Path = None,
        includeAltFreqs : bool = False,
        scaleInputs : bool = False,
        logInputs : bool = False,
        doPlot : bool = True,
        noTitle : bool = False,
        nThreads : int = 1
):
    SMALL_SIZE = 10
    MEDIUM_SIZE = 16
    BIGGER_SIZE = 20

    plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
    plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
    plt.rc('axes', labelsize=BIGGER_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
    plt.rc('legend', fontsize=12)    # legend fontsize
    plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

    # Initialise results objects
    battery = ml_utils.TSRBattery()
    battery.package = "Aeon"
    battery.directory = str(dataDirectory.resolve())
    battery.algorithms = algorithms

    if "data" not in dataDirectory.name:
        data_dir = dataDirectory / "data"
    else:
        data_dir = dataDirectory
    data_files = glob.glob(str(data_dir / "*.nc")) 

    # Input data
    inputs = {name : [] for name in inputSpectraNames}
    inputs = ml_utils.read_data(data_files, inputs, with_names = True, with_coords = True, with_iciness = False, denorm_coords = True)
    battery.inputSpectra = np.array(inputSpectraNames)

    # Output data
    outputs = {outputField : [] for outputField in outputFields}
    outputs = ml_utils.read_data(data_files, outputs, with_names = False, with_coords = False)
    battery.outputFields = np.array(outputFields)
    battery.numOutputs = len(outputs.keys())

    logFields = np.intersect1d(outputFields, logFields)
    battery.logFields = np.array(logFields)
    battery.original_output_means = dict.fromkeys(outputFields)
    battery.original_output_stdevs = dict.fromkeys(outputFields)

    battery.equalLengthTimeseries = True
    battery.multivariate = battery.numInputDimensions > 1

    # Frequency bandwidths
    frequencyBandwidths = [float(f) for f in frequencyBandwidths]
    frequencyUnit = 'MHz'
    if frequencyBandwidths[-1] <= 80.0: # max frequency is only 80, so must be gyrofrequencies.
        frequencyUnit = 'gyrofrequencies'

    battery.cvStrategy = "LeaveOneOut"
    battery.cvFolds = 100
    battery.cvRepeats = 1
    battery.results = []

    spec_lengths = []
    last_freqs = []
    for field in inputSpectraNames:
        spec_lengths.extend([len(s) for s in inputs[field]])
        last_freqs.extend([x[-1] for x in inputs[f"{field}_denorm_coords"]])
    min_l = np.min(spec_lengths)
    print(f"Max spec length: {np.max(spec_lengths)} min spec length: {min_l}")

    if scaleInputs:
        scaler_train = MinMaxScaler(feature_range=(0, 1))

    allPredictionsRecord = []

    for frequency_bandwidth in frequencyBandwidths:
        
        print(f"Spectra range from a maximum frequency of {(np.min(last_freqs) * u.Hz).to(u.MHz)} to {(np.max(last_freqs) * u.Hz).to(u.MHz)}. Truncating to {frequency_bandwidth} {frequencyUnit}")
        frequency_bandwidth = float((frequency_bandwidth * u.MHz).to(u.Hz).value) if frequencyUnit == 'MHz' else frequency_bandwidth
        inputData = []
        for field in inputSpectraNames:
            specs = copy.deepcopy(inputs[field])
            coords = np.zeros_like(specs)
            # Append gyrofreqs
            for i in range(len(specs)):
                gyro_coords = inputs[f"{field}_coords"][i]
                denormed_coords = inputs[f"{field}_denorm_coords"][i]
                if frequencyUnit == 'MHz':
                    if denormed_coords[-1] > frequency_bandwidth: # Truncate based on denormalised frequencies (i.e. Hz)
                        truncd_series, truncd_coords, truncd_gyroCoords = ml_utils.truncate_series(specs[i], denormed_coords, frequency_bandwidth, altCoordinates = gyro_coords)
                        resamp_series, _ = ml_utils.resample_series(truncd_series, truncd_coords, min_l, f"{field.split('/')[0]}_run_{inputs['sim_ids'][i]}", dataDirectory / "spectra_homogenisation/")
                        if logInputs:
                            resamp_series = np.array([np.log10(resamp_series[1]) if resamp_series[1] != 0.0 else 0.0] + np.log10(resamp_series[1:]).tolist())
                        specs[i] = scaler_train.fit_transform(resamp_series.reshape(-1, 1)).flatten() if scaleInputs else resamp_series
                    if includeAltFreqs:
                        coords[i] = np.linspace(truncd_gyroCoords[0], truncd_gyroCoords[-1], coords.shape[1])
                elif frequencyUnit == 'gyrofrequencies':
                    if gyro_coords[-1] > frequency_bandwidth: # Truncate based on denormalised frequencies (i.e. Hz)
                        truncd_series, truncd_coords, truncd_freqCoords = ml_utils.truncate_series(specs[i], gyro_coords, frequency_bandwidth, altCoordinates = denormed_coords)
                        resamp_series, _ = ml_utils.resample_series(truncd_series, truncd_coords, min_l, f"{field.split('/')[0]}_run_{inputs['sim_ids'][i]}", dataDirectory / "spectra_homogenisation/")
                        if logInputs:
                            resamp_series = np.array([np.log10(resamp_series[1]) if resamp_series[1] != 0.0 else 0.0] + np.log10(resamp_series[1:]).tolist())
                        specs[i] = scaler_train.fit_transform(resamp_series.reshape(-1, 1)).flatten() if scaleInputs else resamp_series
                    if includeAltFreqs:
                        coords[i] = np.linspace(truncd_freqCoords[0], truncd_freqCoords[-1], coords.shape[1])
                else:
                    print("Unknown frequency bandwidth unit. Exiting")
                    raise AttributeError()
            inputData.append(specs)
        if includeAltFreqs:
            inputData.append(coords)

        # Reshape into 3D numpy array of shape (n_cases, n_channels, n_timepoints)
        inputSpectra = np.swapaxes(np.array(inputData), 0, 1)

        logFields = np.intersect1d(outputFields, logFields)

        battery.numObservations = inputSpectra.shape[0]
        battery.numInputDimensions = inputSpectra.shape[1]
        battery.numTimepointsIfEqual = inputSpectra.shape[2]

        for output_field, output_values in outputs.items():
        
            assert len(output_values) == inputSpectra.shape[0]
            case_indices = np.arange(len(output_values))
            output_values = np.array(output_values)
            cv = LeaveOneOut()
            tt_split = list(enumerate(cv.split(case_indices)))

            if output_field in logFields:
                output_values = np.log10(output_values)

            # Record denormalisation parameters
            _, scaler = ml_utils.normalise_data(output_values)
            print(f"Original data mean: {np.mean(output_values)}, original data SD: {np.std(output_values)}")
            print(f"Mean (0.0) in normalised RMSE units is {scaler.mean_} in original {output_field} units (or {10**scaler.mean_} in log space).")
            print(f"SD in normalised RMSE units is {np.sqrt(scaler.var_)} in original {output_field} units (or {10**np.sqrt(scaler.var_)} in log space).")
            battery.original_output_means[output_field] = scaler.mean_
            battery.original_output_stdevs[output_field] = np.sqrt(scaler.var_)

            for algorithm in algorithms:
                print(f"Building {algorithm} model for {output_field} from {inputSpectraNames}....")
                
                # Results
                result = ml_utils.TSRResult()
                result.output = output_field
                result.algorithm = algorithm
                result.frequencyBandwidth = frequency_bandwidth
                
                tsr = ml_utils.get_algorithm(algorithm, nThreads)

                # CV Folds
                all_test_indices = []
                all_test_points = []
                all_predictions = []
                all_test_points_denormed = []
                all_predictions_denormed = []
                
                for fold, (train, test) in tt_split:
                    print(f"Fold: {fold} (test indices: {test})....")

                    train_x = [inputSpectra[t] for t in train]
                    train_y = output_values[train]
                    scaled_x = [inputSpectra[t] for t in test]
                    test_y = output_values[test]

                    # Renormalise for each split
                    train_y, scaler = ml_utils.normalise_data(train_y)
                    test_y, _ = ml_utils.normalise_data(test_y, scaler = scaler)
                    print(f"scaler mean: {scaler.mean_}")
                    print(f"1.0 in normalised RMSE units is {scaler.inverse_transform([[1.0]])[0] - scaler.mean_} in original {output_field} units (may be logged).")

                    print("    Training model....")
                    # Fit
                    tsr.fit(train_x, train_y)

                    # Predict
                    predictions = tsr.predict(scaled_x)

                    preds_denormed = ml_utils.denormalise_data(predictions, scaler)
                    test_y_denormed = ml_utils.denormalise_data(test_y, scaler)
                    if output_field in logFields:
                        preds_denormed = 10.0**preds_denormed
                        test_y_denormed = 10.0**test_y_denormed
                    print(f"    Predictions:  {predictions} (normalised), {preds_denormed} (original)")
                    print(f"    Ground truth: {test_y} (normalised), {test_y_denormed} (original)")
                    skl_rmse = root_mean_squared_error(test_y, predictions)
                    print(f"    sklearn rmse: {skl_rmse} (actuals S.D.: {np.std(test_y)})")

                    all_test_indices.extend(test.tolist())
                    all_test_points.extend(test_y.tolist())
                    all_test_points_denormed.extend(test_y_denormed)
                    all_predictions.extend(list(predictions))
                    all_predictions_denormed.extend(preds_denormed)

                    # Log predictions
                    testLens = [len(predictions), len(test), len(test_y), len(test_y_denormed), len(predictions), len(preds_denormed)]
                    assert len(set(testLens)) == 1 # All lists have equal length
                    for i in range(len(predictions)):
                        predRecord = ml_utils.TSRPrediction(
                            algorithm=algorithm,
                            frequencyBandwidth=frequency_bandwidth,
                            inputChannels=np.array(inputSpectraNames),
                            outputQuantity=output_field,
                            datapoint_ID=test[i],
                            fold_ID=fold,
                            trueValue_normalised=test_y[i],
                            trueValue_denormalised=test_y_denormed[i][0],
                            trueValue_denormalised_log10=np.log10(test_y_denormed[i][0]),
                            predictedValue_normalised=predictions[i],
                            predictedValue_denormalised=preds_denormed[i][0],
                            predictedValue_denormalised_log10=np.log10(preds_denormed[i][0])
                        )
                        allPredictionsRecord.append(predRecord)

                rmse, rmse_var, rmse_se = ml_utils.root_mean_squared_error(all_predictions, all_test_points)
                r2 = r2_score(all_test_points, all_predictions)
                summary_str = f"{output_field} -- {algorithm}: Mean r2 = {r2:.5f}, mean RMSE: {rmse:.5f}+-{rmse_se:.5f}"
                print("--------------------------------------------------------------------------------------------------------------------------")
                print(summary_str)
                print("--------------------------------------------------------------------------------------------------------------------------")
                result.cvR2_mean = r2
                result.cvRMSE_mean = rmse
                result.cvRMSE_var = rmse_var
                result.cvRMSE_stderr = rmse_se
                result.cvMAE_mean = mean_absolute_error(y_true=all_test_points, y_pred=all_predictions, multioutput="uniform_average")
                mae_all = mean_absolute_error(y_true=all_test_points, y_pred=all_predictions, multioutput="raw_values")
                result.cvMAE_var = np.var(mae_all)
                result.cvMAE_stderr = sem(mae_all)
                result.cvMAPE_mean = mean_absolute_percentage_error(y_true=all_test_points, y_pred=all_predictions, multioutput="uniform_average")
                mape_all = mean_absolute_percentage_error(y_true=all_test_points, y_pred=all_predictions, multioutput="raw_values")
                result.cvMAPE_var = np.var(mape_all)
                result.cvMAPE_stderr = sem(mape_all)

                battery.results.append(result)

                if doPlot:
                    plot_predictions(
                        algorithm_name = algorithm,
                        field = output_field,
                        sim_ids = all_test_indices, 
                        truth = all_test_points_denormed,
                        preds = all_predictions_denormed,
                        r2 = result.cvR2_mean,
                        rmse = result.cvRMSE_mean,
                        saveFolder = resultsFilepath.parent / "predictions" / algorithm, 
                        doLog = output_field in logFields,
                        noTitle = noTitle
                    )

    # Write results and all predictions
    ml_utils.write_ML_result_to_file(battery, resultsFilepath.parent / resultsFilepath.name.replace('.csv', '.json'))
    if len(allPredictionsRecord) > 0:
        predsPath = resultsFilepath.parent / "predictions"
        if not os.path.exists(predsPath):
            os.makedirs(predsPath)
        with open(predsPath / f"{resultsFilepath.name.replace('.json', '').replace('.', '')}_predictions.csv", "w") as f:
            w = DataclassWriter(f, allPredictionsRecord, ml_utils.TSRPrediction)
            w.write()

def regress_non_ts(
        directory : Path,
        inputSpectraNames : list,
        outputFields : list,
        logFields : list,
        algorithms : list,
        includeFreqs : bool = True,
        scaleInputs : bool = False,
        logInputs : bool = True,
        resultsFilepath : Path = None,
        doPlot : bool = True,
        noTitle : bool = False
):
    # Initialise results objects
    battery = ml_utils.TSRBattery()
    allPredictionsRecord = []
    battery.package = "Aeon"

    if directory.name != "data":
        data_dir = directory / "data"
    else:
        data_dir = directory
    data_files = glob.glob(str(data_dir / "*.nc")) 
    battery.directory = str(directory.resolve())
    battery.algorithms = algorithms
    battery.normalised = True
    battery.scaledInputs = scaleInputs

    # Input data
    inputs = {name : [] for name in inputSpectraNames}
    inputs = ml_utils.read_data(data_files, inputs, with_names = True, with_coords = True, with_iciness = False, denorm_coords = True)
    battery.inputSpectra = np.array(inputSpectraNames)

    # Output data
    outputs = {outputField : [] for outputField in outputFields}
    outputs = ml_utils.read_data(data_files, outputs, with_names = False, with_coords = False)
    battery.outputFields = np.array(outputFields)
    battery.numOutputs = len(outputs.keys())

    if "B0angle" in outputs:
        transf = np.array(outputs["B0angle"])
        outputs["B0angle"] = np.abs(transf - 90.0) 

    spec_lengths = []
    for field in inputSpectraNames:
        spec_lengths.extend([len(s) for s in inputs[field]])
    min_l = np.min(spec_lengths)
    print(f"Max spec length: {np.max(spec_lengths)} min spec length: {min_l}")
    max_common_coord = np.max([c[-1] for c in [inputs[f"{inputSpectrumName}_denorm_coords"] for inputSpectrumName in inputSpectraNames]])
    
    scaler_train = MinMaxScaler(feature_range=(0, 1))
    inputData = []
    for field in inputSpectraNames:
        specs = inputs[field]
        coords = inputs[f"{field}_denorm_coords"]
        for i in range(len(specs)):
            if len(specs[i]) > min_l:
                truncd_series, truncd_coords = ml_utils.truncate_series(specs[i], inputs[f"{field}_denorm_coords"][i], max_common_coord)
                resamp_series, resamp_coords = ml_utils.resample_series(truncd_series, truncd_coords, min_l, f"{field.split('/')[0]}_run_{inputs['sim_ids'][i]}", directory / "spectra_homogenisation/")
                specs[i] = resamp_series
                coords[i] = resamp_coords
        spec_data = specs if not scaleInputs else [scaler_train.fit_transform(s.reshape(-1, 1)).flatten()for s in specs]
        if logInputs:
            for i in range(len(spec_data)):
                trace = spec_data[i] 
                spec_data[i] = [np.log10(trace[1]) if trace[1] != 0.0 else 0.0] + np.log10(trace[1:]).tolist()
        inputData.append(spec_data)
    if includeFreqs:
        inputData.append(coords) # Append only the last set of coordinates (they should be the same for all fields)

    # Reshape into 2D numpy array of shape (n_cases, n_timepoints * n_channels)
    raw_X = np.array(inputData).swapaxes(0, 1)
    inputSpectra = raw_X.reshape(raw_X.shape[0], -1)

    logFields = np.intersect1d(outputFields, logFields)
    battery.logFields = np.array(logFields)
    battery.original_output_means = dict.fromkeys(outputFields)
    battery.original_output_stdevs = dict.fromkeys(outputFields)

    battery.equalLengthTimeseries = True
    battery.numObservations = raw_X.shape[0]
    battery.numInputDimensions = raw_X.shape[1]
    battery.numTimepointsIfEqual = raw_X.shape[2]
    battery.multivariate = battery.numInputDimensions > 1

    battery.cvStrategy = "LeaveOneOut"
    battery.cvFolds = battery.numObservations
    battery.cvRepeats = 1
    battery.results = []

    trainingTimeTotal_ns = 0
    cvTimeTotal_ns = 0
    fold_training_times_ns = []
    fold_inference_times_cpu_ns = []
    fold_inference_times_clock_ns = []

    # Dumb hack
    best_results = {"backgroundDensity" : 0.435279, "beamFraction" : 0.316314, "B0strength" : 0.024969, "pitch" : 0.589228}

    clock_time_start = time.time()
    cv_time_start = time.process_time_ns()
    for output_field, output_values in outputs.items():
        
        assert len(output_values) == inputSpectra.shape[0]
        case_indices = np.arange(len(output_values))
        output_values = np.array(output_values)
        cv = LeaveOneOut()
        tt_split = list(enumerate(cv.split(case_indices)))

        if output_field in logFields:
            output_values = np.log10(output_values)

        # Record denormalisation parameters
        _, scaler = ml_utils.normalise_data(output_values)
        print(f"Original data mean: {np.mean(output_values)}, original data SD: {np.std(output_values)}")
        print(f"Mean (0.0) in normalised RMSE units is {scaler.mean_} in original {output_field} units (or {10**scaler.mean_} in log space).")
        print(f"SD in normalised RMSE units is {np.sqrt(scaler.var_)} in original {output_field} units (or {10**np.sqrt(scaler.var_)} in log space).")
        print(f"Best RMSE = {best_results[output_field]}, which denormalises to {scaler.inverse_transform([[best_results[output_field]]])[0][0] - scaler.mean_[0]}, or {10**scaler.inverse_transform([[best_results[output_field]]])[0][0]} in log space.")
        print(f"ALT LOG: Best RMSE high = {10**(scaler.mean_[0] + (np.sqrt(scaler.var_) * best_results[output_field]))}")
        print(f"ALT LOG: Best RMSE low = {10**(scaler.mean_[0] - (np.sqrt(scaler.var_) * best_results[output_field]))}")
        battery.original_output_means[output_field] = scaler.mean_
        battery.original_output_stdevs[output_field] = np.sqrt(scaler.var_)

        for algorithm in algorithms:
            print(f"Building {algorithm} model for {output_field} from {inputSpectraNames}....")
            
            # Results
            result = ml_utils.TSRResult()
            result.output = output_field
            result.algorithm = algorithm
            
            model = ml_utils.get_algorithm(algorithm)

            # CV Folds
            all_test_indices = []
            all_train_R2s = []
            all_test_points = []
            all_predictions = []
            all_test_points_denormed = []
            all_predictions_denormed = []
            
            for fold, (train, test) in tt_split:
                fold_start_training_time = time.process_time_ns()
                print(f"Fold: {fold} (test indices: {test})....")
                # print(f"    Train indices: {train}")
                # print(f"    Test indices:  {test}")

                train_x = [inputSpectra[t] for t in train]
                train_y = output_values[train]
                test_x = [inputSpectra[t] for t in test]
                test_y = output_values[test]

                # Renormalise for each split
                train_y, scaler = ml_utils.normalise_data(train_y)
                test_y, _ = ml_utils.normalise_data(test_y, scaler = scaler)
                print(f"scaler mean: {scaler.mean_}")
                print(f"1.0 in normalised RMSE units is {scaler.inverse_transform([[1.0]])} in original {output_field} units (may be logged).")

                print("    Training model....")
                # Fit
                model.fit(train_x, train_y)
                fold_end_training_time = time.process_time_ns()
                
                # Timing
                fold_time_ns = fold_end_training_time - fold_start_training_time
                fold_training_times_ns.append(fold_time_ns)
                trainingTimeTotal_ns += fold_time_ns
                print(f"Fold training time: {fold_time_ns / 1E9} s")

                # Predict
                fold_inf_time_clock_start = time.perf_counter_ns()
                fold_inference_time_start = time.process_time_ns()
                predictions = model.predict(test_x)
                fold_inference_time_end = time.process_time_ns()
                fold_inf_time_clock_end = time.perf_counter_ns()
                fold_inference_time_ns = fold_inference_time_end - fold_inference_time_start
                fold_inf_time_clock_ns = fold_inf_time_clock_end - fold_inf_time_clock_start
                fold_inference_times_cpu_ns.append(fold_inference_time_ns)
                fold_inference_times_clock_ns.append(fold_inf_time_clock_ns)
                print(f"Fold inference time: {fold_inference_time_ns} CPU ns or {fold_inf_time_clock_ns} clock ns.")

                preds_denormed = ml_utils.denormalise_data(predictions, scaler)
                test_y_denormed = ml_utils.denormalise_data(test_y, scaler)
                if output_field in logFields:
                    preds_denormed = 10.0**preds_denormed
                    test_y_denormed = 10.0**test_y_denormed
                print(f"    Predictions:  {predictions} (normalised), {preds_denormed} (original)")
                print(f"    Ground truth: {test_y} (normalised), {test_y_denormed} (original)")
                # score = model.score(test_x, test_y)
                skl_rmse = root_mean_squared_error(test_y, predictions)
                training_r2 = model.score(train_x, train_y)
                all_train_R2s.append(training_r2)
                print(f"    training r2:  {training_r2}")
                # print(f"    knn r2:       {score}")
                print(f"    sklearn rmse: {skl_rmse} (actuals S.D.: {np.std(test_y)})")

                all_test_indices.extend(test.tolist())
                all_test_points.extend(test_y.tolist())
                all_test_points_denormed.extend(test_y_denormed)
                all_predictions.extend(list(predictions))
                all_predictions_denormed.extend(preds_denormed)

                # Log predictions
                testLens = [len(predictions), len(test), len(test_y), len(test_y_denormed), len(predictions), len(preds_denormed)]
                assert len(set(testLens)) == 1 # All lists have equal length
                for i in range(len(predictions)):
                    predRecord = ml_utils.TSRPrediction(
                        algorithm=algorithm,
                        inputChannels=np.array(inputSpectraNames),
                        outputQuantity=output_field,
                        datapoint_ID=test[i],
                        fold_ID=fold,
                        trueValue_normalised=test_y[i],
                        trueValue_denormalised=test_y_denormed[i][0],
                        trueValue_denormalised_log10=np.log10(test_y_denormed[i][0]),
                        predictedValue_normalised=predictions[i],
                        predictedValue_denormalised=preds_denormed[i][0],
                        predictedValue_denormalised_log10=np.log10(preds_denormed[i][0])
                    )
                    allPredictionsRecord.append(predRecord)

            rmse, rmse_var, rmse_se = ml_utils.root_mean_squared_error(all_predictions, all_test_points)
            r2 = r2_score(all_test_points, all_predictions)

            mean_training_r2 = np.mean(all_train_R2s)
            train_r2_sem = sem(all_train_R2s)
            train_r2_var = np.var(all_train_R2s)
            
            summary_str = f"{output_field} -- {algorithm}: Mean test r2 = {r2:.5f}, mean test RMSE = {rmse:.5f}+-{rmse_se:.5f}, mean train r2 = {mean_training_r2}+-{train_r2_sem}"
            print("--------------------------------------------------------------------------------------------------------------------------")
            print(summary_str)
            print("--------------------------------------------------------------------------------------------------------------------------")
            result.cvR2_mean = r2
            result.cvRMSE_mean = rmse
            result.cvRMSE_var = rmse_var
            result.cvRMSE_stderr = rmse_se
            result.cvMAE_mean = mean_absolute_error(y_true=all_test_points, y_pred=all_predictions, multioutput="uniform_average")
            mae_all = mean_absolute_error(y_true=all_test_points, y_pred=all_predictions, multioutput="raw_values")
            result.cvMAE_var = np.var(mae_all)
            result.cvMAE_stderr = sem(mae_all)
            result.cvMAPE_mean = mean_absolute_percentage_error(y_true=all_test_points, y_pred=all_predictions, multioutput="uniform_average")
            mape_all = mean_absolute_percentage_error(y_true=all_test_points, y_pred=all_predictions, multioutput="raw_values")
            result.cvMAPE_var = np.var(mape_all)
            result.cvMAPE_stderr = sem(mape_all)
            result.trainR2_mean = mean_training_r2
            result.trainR2_stderr = train_r2_sem
            result.trainR2_var = train_r2_var

            battery.results.append(result)

            if doPlot:
                plot_predictions(
                    algorithm_name = algorithm,
                    field = output_field,
                    sim_ids = all_test_indices, 
                    truth = all_test_points_denormed,
                    preds = all_predictions_denormed,
                    r2 = result.cvR2_mean,
                    rmse = result.cvRMSE_mean,
                    saveFolder = resultsFilepath.parent / "predictions" / algorithm, 
                    doLog = output_field in logFields,
                    noTitle = noTitle
                )
    
    clock_time_end = time.time()
    cv_time_end = time.process_time_ns()
    cvTimeTotal_ns = cv_time_end - cv_time_start
    clock_time = clock_time_end - clock_time_start
    print(f"Clock time: {clock_time / 60.0} min. Process time: {cvTimeTotal_ns / 6E10} min.")

    battery.cvTimeTotal_CPUhours = float(cvTimeTotal_ns) / 3.6E12
    battery.inferenceTimeMinPerFold_CPUns = int(np.rint(np.min(fold_inference_times_cpu_ns)))
    battery.inferenceTimeMinPerFold_CPUms = float(battery.inferenceTimeMinPerFold_CPUns) / 1E6
    battery.inferenceTimeMinPerFold_ClockNs = int(np.rint(np.min(fold_inference_times_clock_ns)))
    battery.inferenceTimeMinPerFold_ClockMs = float(battery.inferenceTimeMinPerFold_ClockNs) / 1E6
    battery.inferenceTimeMeanPerFold_CPUns = int(np.rint(np.mean(fold_inference_times_cpu_ns)))
    battery.inferenceTimeMeanPerFold_CPUms = float(battery.inferenceTimeMeanPerFold_CPUns) / 1E6
    battery.inferenceTimeMeanPerFold_ClockNs = int(np.rint(np.mean(fold_inference_times_clock_ns)))
    battery.inferenceTimeMeanPerFold_ClockMs = float(battery.inferenceTimeMeanPerFold_ClockNs) / 1E6
    battery.trainingTimeMinPerFold_CPUhours = np.min(fold_training_times_ns)  / 3.6E12
    battery.trainingTimeMeanPerFold_CPUhours = np.mean(fold_training_times_ns)  / 3.6E12
    battery.trainingTimeTotal_CPUns = trainingTimeTotal_ns
    battery.trainingTimeTotal_CPUhours = float(trainingTimeTotal_ns) / 3.6E12

    # Write results and all predictions
    ml_utils.write_ML_result_to_file(battery, resultsFilepath)
    if len(allPredictionsRecord) > 0:
        prds_path = resultsFilepath.parent / "predictions"
        prds_path.mkdir(parents = True, exist_ok=True)
        with open(prds_path / f"{resultsFilepath.name.replace('.json', '').replace('.', '')}_predictions.csv", "w") as f:
            w = DataclassWriter(f, allPredictionsRecord, ml_utils.TSRPrediction)
            w.write()

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser("parser")
    parser.add_argument(
        "--dataDir",
        action="store",
        help="Directory containing netCDF files of simulation output.",
        required = True,
        type=Path
    )
    parser.add_argument(
        "--resultsFilepath",
        action="store",
        help="Filepath of csv to which to write results.",
        required = False,
        type=Path
    )
    parser.add_argument(
        "--algorithms",
        action="store",
        help="Algorithms to run.",
        required = False,
        type=str,
        nargs="*"
    )
    parser.add_argument(
        "--inputSpectra",
        action="store",
        help="Spectra to use for TSR input.",
        required = False,
        type=str,
        nargs="*"
    )
    parser.add_argument(
        "--frequencyBandwidths",
        action="store",
        help="Frequency bandwidths to scan.",
        required = False,
        type=float,
        nargs="*"
    )
    parser.add_argument(
        "--cottrellPlots",
        action="store_true",
        help="Plots of Cottrell training data for inspection (no regression).",
        required = False
    )
    parser.add_argument(
        "--trainLinear",
        action="store_true",
        help="Train regression on linear (.h5 format) data.",
        required = False
    )
    parser.add_argument(
        "--trainEpoch",
        action="store_true",
        help="Train regression on EPOCH (.nc format) data.",
        required = False
    )
    parser.add_argument(
        "--testLhd",
        action="store_true",
        help="Test regression on LHD (.dat format) data.",
        required = False
    )
    parser.add_argument(
        "--testJet",
        action="store_true",
        help="Test regression on JET (.csv format) data.",
        required = False
    )
    parser.add_argument(
        "--beta",
        action="store_true",
        help="Use beta multithreaded regression of linear/EPOCH spectra.",
        required = False
    )
    parser.add_argument(
        "--frequency",
        action="store_true",
        help="Run accuracy vs frequency bandwidth experiment.",
        required = False
    )
    parser.add_argument(
        "--scanArgs",
        action="store_true",
        help="Run experiments with different Regressor arguments.",
        required = False
    )
    parser.add_argument(
        "--benchmarkNonTS",
        action="store_true",
        help="Run experiments benchmarking against non-time-series algorithms.",
        required = False
    )
    parser.add_argument(
        "--testFilepath",
        action="store",
        help="Filepath of experimental/test data to regress against.",
        required = False,
        type=Path
    )
    parser.add_argument(
        "--nRepeats",
        action="store",
        help="Number of repeats to use for training and prediction.",
        required = False,
        type=int,
        default=1
    )
    parser.add_argument(
        "--nThreads",
        action="store",
        help="Number of threads to use for training and prediction.",
        required = False,
        type=int,
        default=1
    )
    parser.add_argument(
        "--includeFreqs",
        action="store_true",
        help="Beta test: include frequencies in Hz (not gyrofrequency) as a channel.",
        required = False
    )
    parser.add_argument(
        "--scaleInputs",
        action="store_true",
        help="Scale spectra to 0-1 amplitude.",
        required = False
    )
    parser.add_argument(
        "--dB",
        action="store_true",
        help="Convert spectra to dB based on global noise floor minimum.",
        required = False
    )
    parser.add_argument(
        "--truncateToMHz",
        action="store",
        help="Truncate spectra to this frequency in MHz.",
        required = False,
        type=float,
        default=None
    )
    parser.add_argument(
        "--logInputs",
        action="store_true",
        help="Take logarithms of input spectra.",
        required = False
    )
    parser.add_argument(
        "--lowFrequencyCleaningMethod",
        action="store",
        help="Method to use for removing low frequency noise from spectra in Cottrell regression beta.",
        required = False,
        type=str,
        nargs=1
    )
    parser.add_argument(
        "--displayPlots",
        action="store_true",
        help="Generate and display plots (primarily for Cottrell regression).",
        required = False
    )
    parser.add_argument(
        "--downsampleTestData",
        action="store_true",
        help="Downsample test data using mean binning to compensate for oversampled test data (which can introduce features not present in training data).",
        required = False
    )

    args = parser.parse_args()

    # hydra_type_nkernels_nGroups = [
    #     {"n_kernels" : 8, "n_groups" : 64},
    #     {"n_kernels" : 4, "n_groups" : 64},
    #     {"n_kernels" : 12, "n_groups" : 64},
    #     {"n_kernels" : 16, "n_groups" : 64},
    #     {"n_kernels" : 32, "n_groups" : 64},
    #     {"n_kernels" : 8, "n_groups" : 16},
    #     {"n_kernels" : 8, "n_groups" : 32},
    #     {"n_kernels" : 8, "n_groups" : 96},
    #     {"n_kernels" : 8, "n_groups" : 128},
    # ]
    # mRocket_type_nKernels_maxDilations = [
    #     {"n_kernels" : 10000, "max_dilations_per_kernel" : 32},
    #     {"n_kernels" : 5000, "max_dilations_per_kernel" : 32},
    #     {"n_kernels" : 1000, "max_dilations_per_kernel" : 32},
    #     {"n_kernels" : 15000, "max_dilations_per_kernel" : 32},
    #     {"n_kernels" : 20000, "max_dilations_per_kernel" : 32},
    #     {"n_kernels" : 10000, "max_dilations_per_kernel" : 8},
    #     {"n_kernels" : 10000, "max_dilations_per_kernel" : 16},
    #     {"n_kernels" : 10000, "max_dilations_per_kernel" : 64},
    #     {"n_kernels" : 10000, "max_dilations_per_kernel" : 96},
    # ]

    if args.benchmarkNonTS:
        regress_non_ts(
            directory = args.dataDir, 
            inputSpectraNames = [
                "Magnetic_Field_Bz/power/frequencyPowerSpectrum",
                "Electric_Field_Ex/power/frequencyPowerSpectrum",
                "Electric_Field_Ey/power/frequencyPowerSpectrum",
            ], 
            outputFields = [
                "B0strength", 
                "pitch", 
                "backgroundDensity", 
                "beamFraction"
            ], 
            logFields = [
                "backgroundDensity", 
                "beamFraction"
            ], 
            algorithms = args.algorithms, 
            resultsFilepath=args.resultsFilepath,
            doPlot=False,
            noTitle=True
        )

    if args.scanArgs:
        regress_scanArgs(
            directory = args.dataDir, 
            inputSpectraNames = [
                "Magnetic_Field_Bz/power/frequencyPowerSpectrum",
                "Electric_Field_Ex/power/frequencyPowerSpectrum",
                "Electric_Field_Ey/power/frequencyPowerSpectrum",
            ], 
            outputFields = [
                "B0strength", 
                "pitch", 
                "backgroundDensity", 
                "beamFraction"
            ], 
            logFields = [
                "backgroundDensity", 
                "beamFraction"
            ], 
            algorithms = args.algorithms, 
            resultsFilepath=args.resultsFilepath,
            doPlot=False,
            noTitle=True,
            hydraTypeArgs = [{"n_kernels" : 8, "n_groups" : 64}, {"n_kernels" : 8, "n_groups" : 32}, {"n_kernels" : 8, "n_groups" : 16}],
            mRocketTypeArgs = [{"n_kernels" : 10000}, {"n_kernels" : 5000}, {"n_kernels" : 2000}, {"n_kernels" : 1000}],
            rocketTypeArgs = [],
            rdstTypeArgs = [{"max_shapelets" : 10000}, {"max_shapelets" : 5000}, {"max_shapelets" : 2000}, {"max_shapelets" : 1000}, {"alpha_similarity" : 0.6}, {"alpha_similarity" : 0.7}, {"alpha_similarity" : 0.8}],
            c22TypeArgs = [],
            nThreads = args.nThreads)
    
    if args.frequency:
        regress_scanFrequencies(
            dataDirectory = args.dataDir, 
            inputSpectraNames = args.inputSpectra if (args.inputSpectra is not None) else [
                "Magnetic_Field_Bz/power/frequencyPowerSpectrum",
                "Electric_Field_Ex/power/frequencyPowerSpectrum",
                "Electric_Field_Ey/power/frequencyPowerSpectrum",
            ], 
            outputFields = [
                "B0strength", 
                "pitch", 
                "backgroundDensity", 
                "beamFraction"
            ], 
            logFields = [
                "backgroundDensity", 
                "beamFraction"
            ], 
            algorithms = args.algorithms,
            frequencyBandwidths= args.frequencyBandwidths,
            resultsFilepath = args.resultsFilepath,
            includeAltFreqs = args.includeFreqs,
            scaleInputs = args.scaleInputs,
            logInputs = args.logInputs,
            doPlot = False,
            nThreads = args.nThreads)

    if args.trainEpoch and args.testJet:
        if args.beta:
            regress_trainEpoch_multithreaded_beta(
                dataDirectory = args.dataDir, 
                inputSpectraNames = [
                    "Magnetic_Field_Bz/power/frequencyPowerSpectrum",
                ], 
                outputFields = [
                    "B0strength", 
                    "pitch", 
                    "backgroundDensity", 
                    "beamFraction"
                ], 
                logFields = [
                    "backgroundDensity", 
                    "beamFraction"
                ], 
                algorithms = args.algorithms,
                testDatapath = args.testFilepath,
                resultsFilepath = args.resultsFilepath,
                truncate_to_frequency_mHz = args.truncateToMHz,
                downsampleTestData = args.downsampleTestData,
                scale_01 = args.scaleInputs,
                includeFreqs = args.includeFreqs,
                nRepeats = args.nRepeats,
                nThreads = args.nThreads,
                displayPlots = args.displayPlots,
            )
        else:
            regress_trainEpoch_testCottrell(
                dataDirectory = args.dataDir, 
                inputSpectraNames = [
                    "Magnetic_Field_Bz/power/frequencyPowerSpectrum",
                ], 
                outputFields = [
                    "B0strength", 
                    "pitch", 
                    "backgroundDensity", 
                    "beamFraction"
                ], 
                logFields = [
                    "backgroundDensity", 
                    "beamFraction"
                ], 
                algorithms = 
                    args.algorithms,
                # [
                    # "aeon.HydraRegressor", 
                    # "aeon.RocketRegressor", 
                    # "aeon.MiniRocketRegressor", 
                    # "aeon.MultiRocketRegressor", 
                    # "aeon.MultiRocketHydraRegressor", 
                    # "aeon.QUANTRegressor", 
                    # "aeon.KNeighborsTimeSeriesRegressor",
                    # "aeon.RDSTRegressor",
                    # "aeon.TimeSeriesForestRegressor",
                    # "aeon.Catch22Regressor",
                    # "aeon.RandomIntervalRegressor",
                    # "aeon.RandomIntervalSpectralEnsembleRegressor",
                    # "aeon.SummaryRegressor",
                    # "aeon.DummyRegressor",
                    # "aeon.TSFreshRegressor",
                    # "aeon.FreshPRINCERegressor"
                # ], 
                cottrellDatapath = args.testFilepath,
                resultsFilepath=args.resultsFilepath,
                includeFreqs=args.includeFreqs,
                nRepeats=args.nRepeats,
                nThreads = args.nThreads,
                displayPlots=args.displayPlots,
            )
    elif args.cottrellPlots:
        cottrell_data_plots(
            dataDirectory = args.dataDir, 
            inputSpectraNames = [
                "Magnetic_Field_Bz/power/frequencyPowerSpectrum",
            ], 
            outputFields = [
                "B0strength", 
                "pitch", 
                "backgroundDensity", 
                "beamFraction"
            ], 
            logFields = [
                "backgroundDensity", 
                "beamFraction"
            ], 
            algorithms = [
                "aeon.HydraRegressor", 
                "aeon.RocketRegressor", 
                "aeon.MiniRocketRegressor", 
                "aeon.MultiRocketRegressor", 
                "aeon.MultiRocketHydraRegressor", 
                "aeon.QUANTRegressor", 
                "aeon.KNeighborsTimeSeriesRegressor",
                "aeon.RDSTRegressor",
                "aeon.TimeSeriesForestRegressor",
                "aeon.Catch22Regressor",
                "aeon.RandomIntervalRegressor",
                "aeon.RandomIntervalSpectralEnsembleRegressor",
                "aeon.SummaryRegressor",
                # "aeon.DummyRegressor",
                "aeon.TSFreshRegressor",
                "aeon.FreshPRINCERegressor"
            ], 
            cottrellDatapath = args.testFilepath,
            resultsFilepath=args.resultsFilepath,
            includeFreqs=args.includeFreqs,
            nThreads = args.nThreads,
            lowFrequencyCleaningMethod=args.lowFrequencyCleaningMethod[0])

    if args.trainLinear:
        if args.beta:
            regress_trainLinear_multithreaded_beta(
                dataDirectory = args.dataDir, 
                algorithms = args.algorithms,
                testDatapath = args.testFilepath,
                testName = "lhd" if args.testLhd else ("jet" if args.testJet else None),
                resultsFilepath=args.resultsFilepath,
                nRepeats=args.nRepeats,
                nThreads = args.nThreads,
                normalise01=args.scaleInputs,
                normaliseDB=args.dB,
                displayPlots=args.displayPlots,
            )
        else:
            regress_trainLinear(
                dataDirectory = args.dataDir, 
                outputFields = [
                    "B0", 
                    "log(density)",
                    "log(fi_conc)", 
                    "pitch", 
                    "background_temp"
                ], 
                algorithms = args.algorithms,
                testDatapath = args.testFilepath,
                testName = "lhd" if args.testLhd else ("jet" if args.testJet else None),
                resultsFilepath=args.resultsFilepath,
                nRepeats=args.nRepeats,
                nThreads = args.nThreads,
                normalise01=args.scaleInputs,
                normaliseDB=args.dB,
                displayPlots=args.displayPlots,
            )