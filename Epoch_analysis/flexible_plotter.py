import argparse
import csv
import glob
import os
from pathlib import Path
import epydeck
from matplotlib import ticker, colormaps, cycler, rcParams
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from sdf_xarray import SDFPreprocess
import numpy as np
import xarray as xr
import pandas as pd
import xrft
import epoch_utils
import ml_utils
import plasmapy.formulary.frequencies as ppf
import plasmapy.formulary.speeds as pps
import astropy.units as u
import scipy.constants as sc
import netCDF4 as nc
from scipy.interpolate import make_smoothing_spline
from inference.plotting import matrix_plot

class ScalarFormatterForceFormat(ScalarFormatter):
    def _set_format(self):  # Override function that finds format to use.
        self.format = "%.1f"  # Give format here

def update_annot(ind, annot, sc, names):
    
    pos = sc.get_offsets()[ind["ind"][0]]
    annot.xy = pos
    text = " ".join([str(names[n]) for n in ind["ind"]])
    annot.set_text(text)

def hover(event, annot, fig, sc, ax, names):
    vis = annot.get_visible()
    if event.inaxes == ax:
        cont, ind = sc.contains(event)
        if cont:
            update_annot(ind, annot, sc, names)
            annot.set_visible(True)
            fig.canvas.draw_idle()
        else:
            if vis:
                annot.set_visible(False)
                fig.canvas.draw_idle()

def all_power_spectra(dataFolder : Path, fields : list):

    # Get all datafiles
    data_files = glob.glob(str(dataFolder / "*.nc"))

    allSpectra = []

    allSpectra = ml_utils.read_data(
        data_files, 
        {f : [] for f in fields},
        with_names = True, 
        with_coords=True
    )
    
    b0 = np.array(ml_utils.read_data(
        data_files, 
        {"B0strength" : []},
        with_names = True
    )["B0strength"])
    
    # Check all corrdinates are aligned
    # coords = [v for k,v in allSpectra.items() if k.endswith("_coords")]
    # for i in range(len(coords)-1):
    #     assert np.allclose(coords[i], coords[i+1])

    for field in fields:
        
        # Raw data
        spectra = np.array([np.array(s) for s in allSpectra[field]])
        print(spectra.shape)

        # For each simulation, take log10 of power^2 / B0^2
        # for i in range(spectra.shape[0]):
        #     spectra[i] = np.log10(spectra[i]**2 / b0[i]**2)
        
        plt.subplots(figsize=(12,8))
        heatmap = plt.imshow(spectra, cmap="plasma", aspect='auto', origin='lower')
        # heatmap = plt.imshow(np.log10(spectra), cmap="plasma", aspect='auto', origin='lower')
        plt.title(f"{epoch_utils.fieldNameToText(field)}")
        plt.xlim(allSpectra[field + "_coords"][0][0], allSpectra[field + "_coords"][0][-1])
        plt.ylim(float(allSpectra["sim_ids"][0]), float(allSpectra["sim_ids"][-1]))
        plt.xlabel(r"Frequency/$\Omega_\alpha$")
        plt.ylabel("Simulation ID")
        cbar = plt.colorbar(heatmap)
        cbar.ax.set_ylabel("power/T")
        plt.tight_layout()
        plt.show()
        
def power_spectrum(dataFile : Path, field : str, max_freq_MHz : float = 120.5, doPlot : bool = True):
    
    data = xr.open_datatree(
            dataFile,
            engine="netcdf4"
    )

    B0 = float(data.attrs["B0strength"])
    one_gf_hz = data.ionGyrofrequency_radPs / (2.0 * np.pi)
    print(one_gf_hz)
    one_gf_MHz = (one_gf_hz * u.Hz).to(u.MHz).value
    print((one_gf_hz * u.Hz).to(u.MHz))
    # cottrell_gfs = 187E6 / one_gf_hz
    # print(cottrell_gfs)
    s = field.split("/")
    group = "/" if len(s) == 1 else '/'.join(s[:-1])
    fieldName = s[-1]
    power_trace = data[group].variables[fieldName]
    fieldData = power_trace.data.astype("float")
    coords_gfs = data[group].coords[power_trace.dims[0]]
    coords_MHz = data[group].coords[power_trace.dims[0]] * (one_gf_hz / 1e6)
    coords_MHz_trunc = coords_MHz[coords_MHz < max_freq_MHz]
    fieldData_trunc = fieldData[:len(coords_MHz_trunc)]
    fieldName = epoch_utils.fieldNameToText(field)

    DARK_GREEN = "#006400"
    
    if doPlot:
        fig, axs = plt.subplots(figsize=(12, 10))

        # Plot truncated data
        axs.plot(coords_MHz_trunc, fieldData_trunc)

        # Define coordinate limits and formatting
        axs.grid(which='both', axis='x')
        axs.set_xlabel(r"Frequency [MHz]", fontsize=24)
        axs.set_ylabel(f"Power spectrum of {fieldName} over all k [T^2]", fontsize=24)
        axs.set_xlim(0.0, max_freq_MHz)

        ymin, ymax = axs.get_ylim()

        # Vertical lines at integer gyrofrequencies
        gf_frequencies = np.arange(one_gf_MHz, max_freq_MHz, one_gf_MHz)
        axs.vlines(x=gf_frequencies, ymin=ymin, ymax=ymax, colors=DARK_GREEN, linestyles="--", alpha=0.5)

        # --- SECONDARY X-AXIS (Top: Gyrofrequencies \Omega_{ci}) ---
        # Forward and inverse conversion functions between MHz and \Omega_{ci}
        mhz_to_oci = lambda x: x / one_gf_MHz
        oci_to_mhz = lambda x: x * one_gf_MHz

        secax = axs.secondary_xaxis('top', functions=(mhz_to_oci, oci_to_mhz))
        secax.set_xlabel(r"Frequency [$\Omega_{ci}$]", fontsize=24, color=DARK_GREEN)

        # Set top ticks to land explicitly at whole gyrofrequencies
        max_oci = max_freq_MHz / one_gf_MHz
        secax.set_xticks(np.arange(1, np.floor(max_oci) + 1, 1))

        secax.spines['top'].set_color(DARK_GREEN)
        secax.tick_params(axis='x', which='both', colors=DARK_GREEN, labelsize=22)

        # --- INCREASE TICK LABEL SIZES ---
        # Primary axes tick labels
        axs.tick_params(axis='both', which='major', labelsize=22)
        axs.tick_params(axis='both', which='minor', labelsize=20)

        # Secondary axis tick labels
        secax.tick_params(axis='x', which='major', labelsize=22)

        # Title
        plt.title(
            f"{dataFile.name} --\nB0:{B0}, log(density): {np.log10(float(data.attrs['backgroundDensity']))}, "
            f"alpha conc: {float(data.attrs['beamFraction'])},\npitch: {float(data.attrs['pitch'])}, "
            f"background temp: {(2378928 * sc.k * u.J).to(u.eV)}",
            fontsize=14,
            pad=15
        )

        plt.tight_layout()
        plt.show()

        # fig, axs = plt.subplots(figsize=(15, 10))
        # axs.plot(coords, 10.0 * np.log10(fieldData / B0))
        # axs.set_xticks(ticks=np.arange(np.floor(coords[0]), np.ceil(coords[-1])+1.0, 1.0), minor=True)
        # axs.grid(which='both', axis='x')
        # axs.set_xlabel(r"Frequency [$\Omega_{ci}$]")
        # axs.set_ylabel(f"Sum of power in {fieldName} over all k [dB]")
        # plt.show()

        # Used to showcase how much of a spectrum is being truncated

        # SMALL_SIZE = 10
        # MEDIUM_SIZE = 20
        # BIGGER_SIZE = 24

        # plt.rc('font', size=SMALL_SIZE)          # controls default text sizes
        # plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
        # plt.rc('axes', labelsize=BIGGER_SIZE)    # fontsize of the x and y labels
        # plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
        # plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
        # plt.rc('legend', fontsize=BIGGER_SIZE)    # legend fontsize
        # plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

        # fig, axs = plt.subplots(figsize=(10, 8))
        # cottrell_coords = coords[coords<=cottrell_gfs]
        # cottrell_data = fieldData[:len(cottrell_coords)]
        # trunc_coords = coords[coords<=50.0]
        # trunc_data = fieldData[len(cottrell_coords):len(trunc_coords)]
        # axs.plot(trunc_coords[len(cottrell_coords):], trunc_data, color = "tab:green", label = r"Run 75: full $B_z$")
        # cottrell_data[0] = 0.0
        # axs.plot(cottrell_coords, cottrell_data, color = "tab:orange", label = r"Run 75: training $B_z$")
        # axs.set_yscale("log")
        # axs.set_xticks(ticks=np.arange(np.floor(trunc_coords[0]), np.ceil(trunc_coords[-1])+1.0, 1.0), minor=True)
        # axs.grid(which='both', axis='x')
        # axs.set_xlabel(r"Frequency [$\Omega_{c,\alpha}$]")
        # axs.set_ylabel(r"Spectral power [$T^2$]")
        # plt.tight_layout()
        # plt.legend(loc = "upper right")
        # plt.show()

    return fieldData, coords_gfs

def compare_spectra(folder : Path, simNumbers : list, maxXcoord : float = 50.0, axesToEquate = list, logScale : bool = False):
    
    # Limit to two simulations for now
    assert len(simNumbers) == 2

    # Finding folder with all angle data...
    assert "angles" in folder.name
    # Get angle subfolders
    # Get data folders for each angle
    angle_folders = glob.glob(str(folder / "9[0-9]/data/"))
    assert len(angle_folders) > 0

    set_number = folder.name.split("_")[-1]

    # Finding data folder with combined spectra...
    combinedSpectra_folder = set(glob.glob(str(folder.parent / f"combined_spectra_{set_number}/data/")))
    assert len(combinedSpectra_folder) == 1
    combinedSpectra_folder = Path(combinedSpectra_folder.pop())

    # fig, ((axBz1, axBz2), (axEx1, axEx2), (axEy1, axEy2)) = plt.subplots(3, 2, sharex=True, figsize=(16, 20))
    fig, ((axEx1, axEx2), (axEy1, axEy2), (axBz1, axBz2)) = plt.subplots(3, 2, sharex=True, figsize=(16, 20))
    # fig.suptitle(f"{simNumbers[0]} vs {simNumbers[1]}")
    
    f = ScalarFormatterForceFormat(useMathText=True, useOffset=False)
    f.set_scientific(True)
    # axBz1.set_title(f"Run {simNumbers[0]}")
    axBz1.set_ylabel(r"$\delta B_z$ [$\mathrm{T}^2$]")
    axBz1.yaxis.set_major_formatter(f)
    f = ScalarFormatterForceFormat(useMathText=True, useOffset=False)
    f.set_scientific(True)
    # axBz2.set_title(f"Run {simNumbers[1]}")
    axBz2.yaxis.set_major_formatter(f)
    
    f = ScalarFormatterForceFormat(useMathText=True, useOffset=False)
    f.set_scientific(True)
    axEx1.set_title(f"Run {simNumbers[0]}")
    axEx1.set_ylabel(r"$\delta E_x$ [$\frac{\mathrm{V}^2}{\mathrm{m}^2}$]")
    axEx1.yaxis.set_major_formatter(f)
    f = ScalarFormatterForceFormat(useMathText=True, useOffset=False)
    f.set_scientific(True)
    axEx2.set_title(f"Run {simNumbers[1]}")
    axEx2.yaxis.set_major_formatter(f)
    
    f = ScalarFormatterForceFormat(useMathText=True, useOffset=False)
    f.set_scientific(True)
    # axEy1.set_title(f"Run {simNumbers[0]}")
    axEy1.set_ylabel(r"$\delta E_y$ [$\frac{\mathrm{V}^2}{\mathrm{m}^2}$]")
    axEy1.yaxis.set_major_formatter(f)
    f = ScalarFormatterForceFormat(useMathText=True, useOffset=False)
    f.set_scientific(True)
    # axEy2.set_title(f"Run {simNumbers[1]}")
    axEy2.yaxis.set_major_formatter(f)

    axBz1.set_xlabel(r"Frequency [$\Omega_{c, \alpha}$]")
    axBz2.set_xlabel(r"Frequency [$\Omega_{c, \alpha}$]")

    axes = {simNumbers[0] : (axBz1, axEx1, axEy1), simNumbers[1] : (axBz2, axEx2, axEy2)}
    allData = {"Bz" : [], "Ex" : [], "Ey": []}

    for simNumber in simNumbers:

        combined_data_xr = xr.open_datatree(combinedSpectra_folder / f"run_{simNumber}_combined_stats.nc", engine="netcdf4")
        print(f"Run {simNumber} parameters:")
        print(f"Background Density: {combined_data_xr.backgroundDensity:.3e}")
        print(f"Beam fraction: {combined_data_xr.beamFraction:.3e}")
        print(f"B0 strength: {combined_data_xr.B0strength:.3e}")
        print(f"Pitch: {combined_data_xr.pitch:.3e}")

        for angle_dataPath in angle_folders:
            angle_dataPath = Path(angle_dataPath)
            print(f"Processing {simNumber} -- {angle_dataPath.absolute()}...")

            # Get this angle simulation's data
            angle_data_xr = xr.open_datatree(angle_dataPath / f"run_{simNumber}_stats.nc", engine="netcdf4")

            # Plots
            axBz = axes[simNumber][0]
            axEx = axes[simNumber][1]
            axEy = axes[simNumber][2]

            # Slice to maximum frequency
            bzData = angle_data_xr["Magnetic_Field_Bz/power/frequencyPowerSpectrum"].sel(frequency = slice(0.1, maxXcoord))
            exData = angle_data_xr["Electric_Field_Ex/power/frequencyPowerSpectrum"].sel(frequency = slice(0.1, maxXcoord))
            eyData = angle_data_xr["Electric_Field_Ey/power/frequencyPowerSpectrum"].sel(frequency = slice(0.1, maxXcoord))
            coords = bzData.coords["frequency"] # Assumes coords are constant for the different spectra
            axBz.plot(
                coords.data, 
                bzData.data, 
                label = f"{angle_data_xr.attrs['B0angle']}" + r'$^\circ$'
            )
            axEx.plot(
                coords.data, 
                exData.data,
                label = f"{angle_data_xr.attrs['B0angle']}" + r'$^\circ$'
            )
            axEy.plot(
                coords.data, 
                eyData.data,
                label = f"{angle_data_xr.attrs['B0angle']}" + r'$^\circ$'
            )

        # Slice to maximum frequency
        bzData = combined_data_xr["Magnetic_Field_Bz/power/frequencyPowerSpectrum"].sel(frequency = slice(0.1, maxXcoord))
        exData = combined_data_xr["Electric_Field_Ex/power/frequencyPowerSpectrum"].sel(frequency = slice(0.1, maxXcoord))
        eyData = combined_data_xr["Electric_Field_Ey/power/frequencyPowerSpectrum"].sel(frequency = slice(0.1, maxXcoord))
        coords = bzData.coords["frequency"] # Assumes coords are constant for the different spectra
        allData["Bz"].extend(bzData)
        allData["Ex"].extend(exData)
        allData["Ey"].extend(eyData)
        axBz.plot(
            coords.data, 
            bzData.data, 
            label = "Sum"
        )
        axEx.plot(
            coords.data, 
            exData.data, 
            label = "Sum"
        )
        axEy.plot(
            coords.data, 
            eyData.data, 
            label = "Sum"
        )
    
    axes = {"Bz" : (axBz1, axBz2), "Ex" : (axEx1, axEx2), "Ey": (axEy1, axEy2)}
    for field, axs in axes.items():
        for ax in axs:
            ax.grid()
            if logScale:
                ax.set_yscale("log")
            else:
                ax.set_ylim(bottom=0)
            if field in axesToEquate:
                if logScale:
                    ax.set_ylim(bottom=np.min(allData[field])*0.001)
                    ax.set_ylim(top=np.max(allData[field])*5.0)
                else:
                    ax.set_ylim(top=np.max(allData[field])*1.05)
            
    handles, labels = axBz1.get_legend_handles_labels()
    labels, handles = zip(*sorted(zip(labels, handles), key=lambda t: t[0]))
    axEy1.legend(handles, labels, loc = "upper right")
    axEy2.legend(handles, labels, loc = "upper right")
    # fig.tight_layout()
    fig.align_labels()
    fig.subplots_adjust(wspace=0.15, hspace=0.05)
    plt.show()

def dispersion_relations_for_papers(
        dataFolder : Path, 
        outFolder : Path, 
        simNumber : int, 
        field : str, 
        startTimeWindow : float = None,
        endTimeWindow : float = None,
        maxK : float = 100.0,
        maxW : float = 100.0,
        fastSpecies : str = 'He-4 2+', 
        bkgdSpecies : str = 'D+'
    ):
    
    plt.rcParams.update({'axes.titlesize': 32.0})
    plt.rcParams.update({'axes.labelsize': 36.0})
    plt.rcParams.update({'xtick.labelsize': 28.0})
    plt.rcParams.update({'ytick.labelsize': 28.0})
    plt.rcParams.update({'legend.fontsize': 24.0})

    if "Bz" in field:
        field = "Magnetic_Field_Bz"
    elif "Ex" in field:
        field = "Electric_Field_Ex"
    elif "Ey" in field:
        field = "Electric_Field_Ey"

    print("Reading data....")
    # Open datafiles as xarray
    ds = xr.open_mfdataset(
        str(dataFolder / "*.sdf"),
        data_vars='minimal', 
        coords='minimal', 
        compat='override', 
        preprocess=SDFPreprocess()
    )

    # Drop initial conditions because they may not represent a solution
    ds = ds.sel(time=ds.coords["time"]>ds.coords["time"][0])

    # Read input deck
    inputDeck = {}
    with open(str(dataFolder / "input.deck")) as id:
        inputDeck = epydeck.loads(id.read())

    ion_gyroperiod = 2.0 * np.pi / ppf.gyrofrequency(inputDeck["constant"]["b0_strength"] * u.T, particle = fastSpecies)
    number_density_bkgd = float(inputDeck["constant"]["background_density"]) * (1.0 - inputDeck['constant']['frac_beam'])
    alfven_velocity = pps.Alfven_speed(inputDeck["constant"]["b0_strength"] * u.T, density = number_density_bkgd / u.m**3, ion = bkgdSpecies)

    print("Normalising data....")
    ds = epoch_utils.normalise_data(ds, f"run_{simNumber}", ion_gyroperiod, alfven_velocity)

    # Filter to time window if requested
    tStart_str = "None"
    tEnd_str = "None" 
    if startTimeWindow is not None:
        tStart_str = startTimeWindow
        ds = ds.sel(time=ds.coords["time"]>startTimeWindow)
    if endTimeWindow is not None:
        tEnd_str = endTimeWindow
        ds = ds.sel(time=ds.coords["time"]<endTimeWindow)

    # Take FFT
    print("Taking FFT....")
    original_spec : xr.DataArray = xrft.xrft.fft(ds[field].load(), true_amplitude=True, true_phase=True, window=None)
    original_spec = original_spec.rename(freq_time="frequency", freq_x_space="wavenumber")
    # Remove zero-frequency component
    original_spec = original_spec.where(original_spec.wavenumber!=0.0, None)

    # Dispersion relations
    print("Creating t-k spectrum....")
    tk_spec = epoch_utils.create_t_k_spectrum(f"run_{simNumber}_t{tStart_str}-{tEnd_str}", original_spec, maxK = maxK, load=True, debug=True)
    dotFftUnits = r'$\cdot\frac{\Omega_{c,\alpha}}{v_A}$'
    tk_unit = f"{epoch_utils.fieldNameToUnit(field)}{dotFftUnits}"
    epoch_utils.create_t_k_plot(tk_spec, field, tk_unit, outFolder, f"run_{simNumber}_t{tStart_str}-{tEnd_str}", maxK, display=False)
    print("Creating w-k spectrum....")
    dummyStats = nc.Dataset(outFolder / f"dummy_{simNumber}_{field}_t{tStart_str}-{tEnd_str}_{maxK}_{maxW}.nc", mode="w")
    dotFftUnits = r'$\cdot\frac{\Omega_{c,\alpha}^2}{v_A}$'
    wk_unit = f"{epoch_utils.fieldNameToUnit(field)}{dotFftUnits}"
    _ = epoch_utils.create_omega_k_plots(original_spec, dummyStats, field, wk_unit, outFolder, f"run_{simNumber}_t{tStart_str}-{tEnd_str}", inputDeck, bkgdSpecies, fastSpecies, maxK=maxK, maxW=maxW, display=False, debug=True)
    
    # Power spectra
    print("Creating power spectra (xrft)....")
    plt.rcParams.update({'axes.labelsize': 26.0})
    dummyStats2 = nc.Dataset(outFolder / f"dummy_{simNumber}_{field}_t{tStart_str}-{tEnd_str}_{maxK}_{maxW}_2.nc", mode="w")
    ps, psd = epoch_utils.create_power_spectra(ds[field].load(), dummyStats2, f"run_{simNumber}_t{tStart_str}-{tEnd_str}")

    fig, axs = plt.subplots(figsize=(15, 10))
    axs.plot(ps.coords['frequency'], ps)
    axs.set_xticks(ticks=np.arange(np.floor(ps.coords['frequency'][0]), np.ceil(ps.coords['frequency'][-1])+1.0, 1.0), minor=True)
    axs.set_xticks(ticks=np.arange(np.floor(ps.coords['frequency'][0]), np.ceil(ps.coords['frequency'][-1])+1.0, 10.0))
    axs.grid(which='both', axis='both')
    axs.grid(which='major', axis="both")
    axs.set_xlabel(r"Frequency [$\Omega_{c,\alpha}$]")
    axs.set_ylabel(f"Normalised {epoch_utils.fieldNameToText(field)} power spectrum [{r'$('}{epoch_utils.fieldNameToUnit(field)}{r')^2$'}]")
    axs.grid()
    fig.tight_layout()
    filename = Path(f"run_{simNumber}_t{tStart_str}-{tEnd_str}_PS.png")
    fig.savefig(str(outFolder / filename))

    # Power spectrum (truncated)
    fig, axs = plt.subplots(figsize=(15, 10))
    ps_trunc = ps.sel(frequency=ps.coords["frequency"]<maxW)
    axs.plot(ps_trunc.coords['frequency'], ps_trunc)
    axs.set_xticks(ticks=np.arange(np.floor(ps_trunc.coords['frequency'][0]), np.ceil(ps_trunc.coords['frequency'][-1])+1.0, 1.0), minor=True)
    axs.set_xticks(ticks=np.arange(np.floor(ps_trunc.coords['frequency'][0]), np.ceil(ps_trunc.coords['frequency'][-1])+1.0, 10.0))
    axs.grid(which='both', axis='both')
    axs.grid(which='major', axis="both")
    axs.set_xlabel(r"Frequency [$\Omega_{c,\alpha}$]")
    axs.set_ylabel(f"Normalised {epoch_utils.fieldNameToText(field)} power spectrum [{r'$('}{epoch_utils.fieldNameToUnit(field)}{r')^2$'}]")
    axs.grid()
    fig.tight_layout()
    filename = Path(f"run_{simNumber}_t{tStart_str}-{tEnd_str}_PS_TRUNCATED.png")
    fig.savefig(str(outFolder / filename))

    # Power spectral density
    fig, axs = plt.subplots(figsize=(15, 10))
    axs.plot(psd.coords['frequency'], psd)
    axs.set_xticks(ticks=np.arange(np.floor(psd.coords['frequency'][0]), np.ceil(psd.coords['frequency'][-1])+1.0, 1.0), minor=True)
    axs.set_xticks(ticks=np.arange(np.floor(psd.coords['frequency'][0]), np.ceil(psd.coords['frequency'][-1])+1.0, 10.0))
    axs.grid(which='both', axis='both')
    axs.grid(which='major', axis="both")
    axs.set_xlabel(r"Frequency [$\Omega_{c,\alpha}$]")
    axs.set_ylabel(f"Normalised {epoch_utils.fieldNameToText(field)} power spectral density [{r'$('}{epoch_utils.fieldNameToUnit(field)}{r')^2/\Omega_{c,\alpha}$'}]")
    axs.grid()
    fig.tight_layout()
    filename = Path(f"run_{simNumber}_t{tStart_str}-{tEnd_str}_PSD.png")
    fig.savefig(str(outFolder / filename))

    # Power spectral density
    fig, axs = plt.subplots(figsize=(15, 10))
    psd_trunc = psd.sel(frequency=psd.coords["frequency"]<maxW)
    axs.plot(psd_trunc.coords['frequency'], psd_trunc)
    axs.set_xticks(ticks=np.arange(np.floor(psd_trunc.coords['frequency'][0]), np.ceil(psd_trunc.coords['frequency'][-1])+1.0, 1.0), minor=True)
    axs.set_xticks(ticks=np.arange(np.floor(psd_trunc.coords['frequency'][0]), np.ceil(psd_trunc.coords['frequency'][-1])+1.0, 10.0))
    axs.grid(which='both', axis='both')
    axs.grid(which='major', axis="both")
    axs.set_xlabel(r"Frequency [$\Omega_{c,\alpha}$]")
    axs.set_ylabel(f"Normalised {epoch_utils.fieldNameToText(field)} power spectral density [{r'$('}{epoch_utils.fieldNameToUnit(field)}{r')^2/\Omega_{c,\alpha}$'}]")
    axs.grid()
    fig.tight_layout()
    filename = Path(f"run_{simNumber}_t{tStart_str}-{tEnd_str}_PSD_TRUNCATED.png")
    fig.savefig(str(outFolder / filename))
    
    print("Done.")

def energy_plots_for_papers(
        folder : Path, 
        outputFolder : Path = None,
        maxTime : float = None,
        displayPlots : bool = True,
        doLog : bool = False,
        noTitle : bool = False,
        equateAxes : bool = False,
        compareTracesBeta : bool = False
):
    plt.rcParams.update({'axes.titlesize': 32.0})
    plt.rcParams.update({'axes.labelsize': 32.0})
    plt.rcParams.update({'xtick.labelsize': 28.0})
    plt.rcParams.update({'ytick.labelsize': 28.0})
    plt.rcParams.update({'legend.fontsize': 20.0})

    angles = glob.glob(str(folder / "9*"))
    upperBound = float("-inf")
    lowerBound = float("inf")
    energyTraces = {}
    energyFields = [
        "/Energy/backgroundIonMeanEnergyDensity", 
        "/Energy/electronMeanEnergyDensity", 
        "/Energy/magneticFieldMeanEnergyDensity", 
        "/Energy/electricFieldMeanEnergyDensity", 
        "/Energy/fastIonMeanEnergyDensity"
    ]
    timeCoords = None

    # Get all data
    for angle in angles:
        
        # Get simulation stats files
        simFiles = glob.glob(str(Path(angle) / "data" / "*_stats.nc"))

        for s in simFiles:
            stats = xr.open_datatree(
                s,
                engine="netcdf4"
            )
            energyTraces[s] = dict.fromkeys(energyFields)

            if timeCoords is None: # Assuming constant
                timeCoords = stats["/Energy"].coords["time"].data
            
            totalDeltaED = np.zeros_like(stats["/Energy/backgroundIonMeanEnergyDensity"].to_numpy())
            for field in energyFields:
                deltaED = (stats[field] - stats[field].isel({"time" : 0})).to_numpy() / float(stats["/Energy/fastIonMeanEnergyDensity"].isel({"time" : 0}).data)
                totalDeltaED += deltaED
                energyTraces[s][field] = 100.0 * deltaED
            energyTraces[s]["totalMeanEnergyDensity"] = 100.0 * totalDeltaED
            if equateAxes:
                for trace in energyTraces[s].values():
                    if np.max(trace) > upperBound:
                        upperBound = np.max(trace)
                    if np.min(trace) < lowerBound:
                        lowerBound = np.min(trace)
                # Increase by 5% for viewability
                upperBound *= 1.05
                lowerBound *= 1.05

    # Plot
    for statsFile, tracesByField in energyTraces.items():
        
        simNumber = Path(statsFile).name.split("_")[1]
        angle = Path(statsFile).parent.parent.name

        if compareTracesBeta:
            sameSim = [s for s in energyTraces.keys() if f"run_{simNumber}" in s and f"data/{angle}/" not in s][0]
            sameAngle = [s for s in energyTraces.keys() if f"data/{angle}/" in s and f"run_{simNumber}" not in s][0]
            sameSimTraces = energyTraces[sameSim]
            sameAngleTraces = energyTraces[sameAngle]

        # Initialise plotting
        fig, ax = plt.subplots(figsize=(15, 8))
        filename = Path(f"run_{simNumber}_angle_{angle}_percentage_energy_change.png")
        totalDeltaED = np.zeros_like(tracesByField["/Energy/backgroundIonMeanEnergyDensity"])
        
        # Iterate deltas
        for variable, percentageED in tracesByField.items(): 
            
            colour = next((epoch_utils.E_TRACE_SPECIES_COLOUR_MAP[c] for c in epoch_utils.E_TRACE_SPECIES_COLOUR_MAP.keys() if c in variable), False)
            ax.plot(timeCoords, percentageED, label=f"{epoch_utils.SPECIES_NAME_MAP[variable]}", color = colour)
            if compareTracesBeta:
                if variable == "totalMeanEnergyDensity": # Fixes legend
                    ax.plot(timeCoords, sameSimTraces[variable], label="Same simulation", linestyle = '--', color = colour, alpha = 0.6)
                    ax.plot(timeCoords, sameAngleTraces[variable], label="Same angle", linestyle = ':', color = colour, alpha = 0.6)
                else:
                    ax.plot(timeCoords, sameSimTraces[variable], linestyle = '--', color = colour, alpha = 0.6)
                    ax.plot(timeCoords, sameAngleTraces[variable], linestyle = ':', color = colour, alpha = 0.6)
        
        ax.legend()
        ax.set_xlabel(r"Time [$\tau_{ci}$]")
        ax.set_ylabel("Change in energy density [%]")
        if equateAxes:
            ax.set_ylim(bottom=lowerBound, top=upperBound)
        if doLog:
            ax.set_yscale("symlog")
        ax.grid()
        if not noTitle:
            ax.set_title(f"Run {simNumber} Angle {angle}: Change in ED relative to initial FI energy")
        fig.tight_layout()
        if outputFolder is not None:
            fig.savefig(outputFolder / filename)
        if displayPlots:
            plt.show()
        plt.close("all")

def plot_lhd_regression(csvResultsPath : Path, ground_truth_spectra_name : str, save_dir : Path = None):
    # Schema
    # results_dict = {
    #     "algorithm" : algorithm, 
    #     "field" : output_field, 
    #     "true_filename" : ground truth filename
    #     "true_value" : true_y, 
    #     "true_value_before_log" : true_y_prelog, 
    #     "true_value_norm" : true_y_norm[0],
    #     "mean_norm_prediction" : prediction, 
    #     "mean_norm_error" : err_norm, 
    #     "var" : pred_var, 
    #     "std" : pred_sd, 
    #     "stderr" : pred_se[0], 
    #     "mean_denormed_prediction" : pred_denormed[0][0], 
    #     "mean_denormed_error" : pred_denormed[0][0] - true_y_prelog,
    #     "denormed_std" : pred_sd_denormed[0], 
    #     "denormed_stderr" : pred_se_denormed[0]
    # }

    lhd_number = ground_truth_spectra_name.split("_")[-1].removesuffix(".dat")
    
    results = pd.read_csv(csvResultsPath)
    results = results.loc[results["true_filename"] == ground_truth_spectra_name]
    outputFields = results["field"].unique()
    results = results.sort_values(by = "algorithm")
    # exclude_algos = ["aeon.DummyRegressor", "aeon.KNeighborsTimeSeriesRegressor", "aeon.RocketRegressor", "aeon.RandomIntervalSpectralEnsembleRegressor", "aeon.MultiRocketRegressor"]
    # exclude_algos = ["aeon.DummyRegressor", "aeon.KNeighborsTimeSeriesRegressor", "aeon.RDSTRegressor", "aeon.MultiRocketRegressor", "aeon.MultiRocketHydraRegressor"]
    exclude_algos = ["aeon.DummyRegressor", "aeon.KNeighborsTimeSeriesRegressor"]

    # Order fields
    ordered_fields = []
    for f in epoch_utils.COMBINED_FIELD_ORDER:
        if f in outputFields:
            ordered_fields.append(f)
    for f in outputFields:
        if f not in epoch_utils.COMBINED_FIELD_ORDER:
            ordered_fields.append(f)

    assert len(ordered_fields) == len(outputFields)
    assert set(ordered_fields) == set(outputFields)

    outputFields = np.array(ordered_fields)

    # # ECML
    # colours = {
    #     "aeon.Catch22Regressor" : "tab:blue",
    #     "aeon.HydraRegressor" : "tab:orange",
    #     "aeon.MultiRocketHydraRegressor" : "tab:green",
    #     # "aeon.QUANTRegressor" : "tab:red",
    #     "aeon.RDSTRegressor" : "tab:purple",
    #     "aeon.RandomIntervalRegressor" : "tab:brown",
    #     "aeon.SummaryRegressor" : "tab:pink",
    #     "aeon.TimeSeriesForestRegressor" : "tab:gray",
    #     "aeon.MiniRocketRegressor" : "tab:olive",
    #     "aeon.MultiRocketRegressor" : "tab:cyan",
    #     "aeon.QUANTRegressor" : "tab:red",
    # }
    colours = {}

    num_algorithms = len(set(results["algorithm"].unique()) - set(exclude_algos))
    if len(colours) == 0 and num_algorithms > 10:
        cmap = colormaps['tab20']
        colors = [cmap(i) for i in np.linspace(0, 1, 20)]  # 5 steps across the colormap

        rcParams['axes.prop_cycle'] = cycler(color=colors)

    axis_positions = np.linspace(-1.2, 1.2, num_algorithms)
    axis_positions = [1.0, 0.75, 0.5, 0.25, 0.0, -0.25, -0.5, -0.75, -1.0, 1.0, 0.75, 0.5, 0.25, 0.0, -0.25, -0.5, -0.75, -1.0]
    error_alpha = 0.4
    error_hatch = "/"
    error_color = "black"
    fig, axs = plt.subplots(len(outputFields), 1, figsize=(12,10))
    for i in range(len(outputFields)):
        plot_position_counter = 0
        field = outputFields[i]
        field_results = results[results["field"] == field]
        axs[i].set_ylim((-2.0, 2.0))
        axs[i].set_yticks(ticks=[0.0], labels=[epoch_utils.fieldNameToSymbolWithUnit(field)])
        for index, result in field_results.iterrows():
            if result["algorithm"] not in exclude_algos:
                axs[i].errorbar(result["mean_denormed_prediction"], axis_positions[plot_position_counter], xerr=result["denormed_std"], label = result["algorithm"], ms = 12, marker="D", elinewidth=2.0, capsize=8.0, capthick=2.0)
                plot_position_counter += 1

        if "B0" in field:
            axs[i].fill_between(x = [result["true_value_before_log"] - 0.07, result["true_value_before_log"] + 0.07], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), hatch = error_hatch, color = error_color, alpha = error_alpha)
            axs[i].axvline(x = result["true_value_before_log"], color = "black", linestyle=":", lw = 2.0, label=f"LHD #{lhd_number}")
        elif "beamFraction" in field or "conc" in field:
            axs[i].fill_between(x = [np.log10(10**result["true_value_before_log"] / 5.0), np.log10(10**result["true_value_before_log"] * 2.0)], y1 = 0, y2 = 1, hatch = error_hatch, transform = axs[i].get_xaxis_transform(), color = error_color, alpha = error_alpha)
            axs[i].axvline(x = result["true_value_before_log"], color = "black", linestyle=":", lw = 2.0, label=f"LHD #{lhd_number}")
        elif "pitch" in field:
            axs[i].fill_between(x = [0.0, result["true_value_before_log"] + 0.25], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), hatch = error_hatch, color = error_color, alpha = error_alpha)
            axs[i].axvline(x = result["true_value_before_log"], color = "black", linestyle=":", lw = 2.0, label=f"LHD #{lhd_number}")
        elif "density" in str(field).lower():
            axs[i].fill_between(x = [np.log10(10**result["true_value_before_log"] - 0.5e19), np.log10(10**result["true_value_before_log"] + 0.5e19)], y1 = 0, y2 = 1, hatch = error_hatch, transform = axs[i].get_xaxis_transform(), color = error_color, alpha = error_alpha)
            axs[i].axvline(x = result["true_value_before_log"], color = "black", linestyle=":", lw = 2.0, label=f"LHD #{lhd_number}")
        elif "temp" in str(field).lower():
            axs[i].fill_between(x = [result["true_value_before_log"] - 10, result["true_value_before_log"] + 10], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), hatch = error_hatch, color = error_color, alpha = error_alpha)
            axs[i].axvline(x = result["true_value_before_log"], color = "black", linestyle=":", lw = 2.0, label=f"LHD #{lhd_number}")
            
        # axs[i].axvline(x = result["true_value_before_log"], color = "black", linestyle=":", lw = 2.0, label=f"LHD #{lhd_number}")
        best = field_results[abs(field_results["mean_denormed_error"]) == abs(field_results["mean_denormed_error"]).min()]
        hyd = field_results[field_results["algorithm"] == "aeon.HydraRegressor"]
        print(f"Best algorithm for {field}: {best['algorithm'].values[0]}, Prediction: {best['mean_denormed_prediction'].values[0]}, S.D. {best['denormed_std'].values[0]}, Hydra Prediction: {hyd['mean_denormed_prediction'].values[0]}, Hydra S.D. {hyd['denormed_std'].values[0]}")

    axs[0].legend(loc='center', ncols = 2, bbox_to_anchor = (0.3, 2.3))
    fig.supxlabel("Prediction", fontsize = 24)
    fig.supylabel("Target Field", fontsize = 24)
    axs[0].set_xlim(1.4, 1.6)
    axs[1].set_xlim(0.0, 0.5)
    axs[2].set_xlim(18.5, 20.0)
    axs[3].set_xlim(-5.0, -2.0)
    axs[4].set_xlim(10.0, 400.0)
    #axs[2].set_xscale("log")
    #axs[2].xaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    #axs[2].xaxis.set_minor_formatter(ticker.FormatStrFormatter("%.1f"))
    #axs[3].xaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
    #axs[3].set_xscale("log")

    plt.tight_layout()
    for ax in axs:
        ax.grid(axis="x", which="both")
    if save_dir is not None:
        plt.savefig(save_dir / f"tser_lhd_vs_{lhd_number}_{csvResultsPath.parent.name}.png")
    plt.show()

def plot_cottrell_regression(
        csvResultsPath : Path, 
        data_type : str = "epoch", # "epoch" or "linear"
        save_dir : Path = None,
    ):

    # Schema
    # results_dict = {
    #     "algorithm" : algorithm, 
    #     "field" : output_field, 
    #     "true_value" : true_y, 
    #     "true_value_before_log" : true_y_prelog, 
    #     "true_value_norm" : true_y_norm[0],
    #     "mean_norm_prediction" : prediction, 
    #     "mean_norm_error" : err_norm, 
    #     "var" : pred_var, 
    #     "std" : pred_sd, 
    #     "stderr" : pred_se[0], 
    #     "mean_denormed_prediction" : pred_denormed[0][0], 
    #     "mean_denormed_error" : pred_denormed[0][0] - true_y_prelog,
    #     "denormed_std" : pred_sd_denormed[0], 
    #     "denormed_stderr" : pred_se_denormed[0]
    # }
    
    results = pd.read_csv(csvResultsPath)
    outputFields = results["field"].unique()
    results = results.sort_values(by = "algorithm")
    # exclude_algos = ["aeon.KNeighborsTimeSeriesRegressor", "aeon.TimeSeriesForestRegressor", "aeon.RandomIntervalSpectralEnsembleRegressor", "aeon.RocketRegressor"]
    # exclude_algos = ["aeon.KNeighborsTimeSeriesRegressor", "aeon.TimeSeriesForestRegressor", "aeon.RandomIntervalRegressor", "aeon.QUANTRegressor"]
    # exclude_algos = [ "aeon.KNeighborsTimeSeriesRegressor", "aeon.RandomIntervalSpectralEnsembleRegressor", "aeon.QUANTRegressor", "aeon.RandomIntervalRegressor"]
    # exclude_algos = ["aeon.DummyRegressor", "aeon.KNeighborsTimeSeriesRegressor"]
    # exclude_algos = ["aeon.DummyRegressor", "aeon.KNeighborsTimeSeriesRegressor", "aeon.RocketRegressor", "aeon.QUANTRegressor", "aeon.TSFreshRegressor", "aeon.RandomIntervalSpectralEnsembleRegressor", "aeon.MultiRocketRegressor"]
    exclude_algos = [
        "aeon.DummyRegressor", 
        "aeon.KNeighborsTimeSeriesRegressor", 
        "aeon.QUANTRegressor", 
        "aeon.RandomIntervalRegressor", 
        "aeon.RandomIntervalSpectralEnsembleRegressor",
        "aeon.FreshPRINCERegressor",
        "aeon.TSFreshRegressor"]

    # Order fields
    ordered_fields = []
    for f in epoch_utils.COMBINED_FIELD_ORDER:
        if f in outputFields:
            ordered_fields.append(f)
    for f in outputFields:
        if f not in epoch_utils.COMBINED_FIELD_ORDER:
            ordered_fields.append(f)

    assert len(ordered_fields) == len(outputFields)
    assert set(ordered_fields) == set(outputFields)

    outputFields = np.array(ordered_fields)

    colours = {}
    # Original (PPCF)
    colours = {
        "aeon.HydraRegressor" : "tab:blue",
        "aeon.MultiRocketRegressor" : "tab:orange",
        "aeon.MultiRocketHydraRegressor" : "tab:green",
        "aeon.TimeSeriesForestRegressor" : "tab:red",
        "aeon.RDSTRegressor" : "tab:purple",
        "aeon.Catch22Regressor" : "tab:brown",
        "aeon.RocketRegressor" : "tab:pink",
        "aeon.MiniRocketRegressor" : "tab:gray",
        "aeon.SummaryRegressor" : "tab:olive"
    }

    # # ECML
    # colours = {
    #     "aeon.Catch22Regressor" : "tab:blue",
    #     "aeon.HydraRegressor" : "tab:orange",
    #     "aeon.MultiRocketHydraRegressor" : "tab:green",
    #     # "aeon.QUANTRegressor" : "tab:red",
    #     "aeon.RDSTRegressor" : "tab:purple",
    #     "aeon.RandomIntervalRegressor" : "tab:brown",
    #     "aeon.SummaryRegressor" : "tab:pink",
    #     "aeon.TimeSeriesForestRegressor" : "tab:gray",
    #     "aeon.MiniRocketRegressor" : "tab:olive",
    #     "aeon.MultiRocketRegressor" : "tab:cyan",
    #     "aeon.QUANTRegressor" : "tab:red",
    # }

    num_algorithms = len(set(results["algorithm"].unique()) - set(exclude_algos))

    ##### Uncomment for more colours
    # if len(colours) == 0 and num_algorithms > 10:
    #     cmap = colormaps['tab20']
    #     colors = [cmap(i) for i in np.linspace(0, 1, 20)]  # 5 steps across the colormap

    #     rcParams['axes.prop_cycle'] = cycler(color=colors)

    axis_positions = np.linspace(-1.2, 1.2, num_algorithms)
    error_alpha = 0.25
    error_hatch = "/"
    error_color = "black"
    fig, axs = plt.subplots(len(outputFields), 1, figsize=(11,9))
    for i in range(len(outputFields)):
        plot_position_counter = 0
        field = outputFields[i]
        field_results = results[results["field"] == field]
        axs[i].set_ylim((-2.0, 2.0))
        axs[i].set_yticks(ticks=[0.0], labels=[epoch_utils.fieldNameToSymbolWithUnit(field)])
        for index, result in field_results.iterrows():
            if result["algorithm"] not in exclude_algos:
                # colour = colours.get(result["algorithm"], plt.colormaps['tab20'](index))
                # if data_type == "epoch" and ("density" in field.lower()):
                #     # axs[i].errorbar(result["mean_denormed_prediction"] / 10**20, axis_positions[plot_position_counter], xerr=result["denormed_std"] / 10**20, label = result["algorithm"], ms = 12, marker="D", color = colour, elinewidth=2.0, capsize=8.0, capthick=2.0)
                #     axs[i].errorbar(result["mean_denormed_prediction"] / 1e19, axis_positions[plot_position_counter], xerr = result["denormed_std"] / 1e19, label = result["algorithm"], ms = 12, marker="D", elinewidth=2.0, capsize=8.0, capthick=2.0)
                # elif data_type == "epoch" and ("beamFraction" in field):
                #     axs[i].errorbar(result["mean_denormed_prediction"] / 1e-4, axis_positions[plot_position_counter], xerr = result["denormed_std"] / 1e-4, label = result["algorithm"], ms = 12, marker="D", elinewidth=2.0, capsize=8.0, capthick=2.0)
                # else:
                #     # axs[i].errorbar(result["mean_denormed_prediction"], axis_positions[plot_position_counter], xerr=result["denormed_std"], label = result["algorithm"], ms = 12, marker="D", color = colour, elinewidth=2.0, capsize=8.0, capthick=2.0)
                #     axs[i].errorbar(result["mean_denormed_prediction"], axis_positions[plot_position_counter], xerr=result["denormed_std"], label = result["algorithm"], ms = 12, marker="D", elinewidth=2.0, capsize=8.0, capthick=2.0)
                
                log_prediction = np.log10(result['mean_denormed_prediction'])
                std = result["denormed_std"]

                if data_type == "epoch" and ("density" in field.lower() or "beamFraction" in field):
                    # print(f"Prediction:        {result['mean_denormed_prediction']}")
                    # print(f"log10(Prediction): {np.log10(result['mean_denormed_prediction'])}")
                    # print(f"Denormalised SD:   {result['denormed_std']}")
                    print(result["algorithm"])
                    print(f"Denormalised SD:              {result['denormed_std']}")
                    print(f"log10(Denorm SD):             {np.log10(result['denormed_std'])}")
                    print(f"abs(log10(Pred) - log10(SD)): {abs(np.log10(result['mean_denormed_prediction']) - np.log10(result['denormed_std']))}")
                    print(f"abs(log10(Pred - SD)):        {abs(np.log10(result['mean_denormed_prediction'] - result['denormed_std']))}")
                    lower_error = log_prediction - np.log10(np.maximum(result['mean_denormed_prediction'] - result["denormed_std"], 1e-30))
                    upper_error = np.log10(result['mean_denormed_prediction'] + result["denormed_std"]) - log_prediction
                    axs[i].errorbar(log_prediction, axis_positions[plot_position_counter], xerr = [[lower_error], [upper_error]], label = result["algorithm"], ms = 12, marker="D", elinewidth=2.0, capsize=8.0, capthick=2.0, color = colours.get(result["algorithm"]))
                else:
                    axs[i].errorbar(result["mean_denormed_prediction"], axis_positions[plot_position_counter], xerr=std, label = result["algorithm"], ms = 12, marker="D", elinewidth=2.0, capsize=8.0, capthick=2.0, color = colours.get(result["algorithm"]))
                plot_position_counter += 1
        
        if "B0" in field:
            axs[i].fill_between(x = [result["true_value_before_log"] - 0.07, result["true_value_before_log"] + 0.07], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), color = error_color, alpha = error_alpha, hatch = error_hatch)
            axs[i].axvline(x = result["true_value_before_log"], color = "black", linestyle=":", lw = 2.0, label="JET (Cottrell '93) value")
        elif "beamFraction" in field or "conc" in field:
            if data_type == "epoch":
                axs[i].fill_between(x = [np.log10(result["true_value_before_log"] - 0.0001), np.log10(result["true_value_before_log"] + 0.0003)], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), color = error_color, alpha = error_alpha, hatch = error_hatch)
                axs[i].axvline(x = np.log10(result["true_value_before_log"]), color = "black", linestyle=":", lw = 2.0, label="JET (Cottrell '93) value")
            else:
                axs[i].fill_between(x = [np.log10(10**result["true_value_before_log"] - 0.0001), np.log10(10**result["true_value_before_log"] + 0.0003)], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), color = error_color, alpha = error_alpha, hatch = error_hatch)
                axs[i].axvline(x = result["true_value_before_log"], color = "black", linestyle=":", lw = 2.0, label="JET (Cottrell '93) value")
        elif "pitch" in field:
            axs[i].fill_between(x = [result["true_value_before_log"] - 0.05, result["true_value_before_log"] + 0.04], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), color = error_color, alpha = error_alpha, hatch = error_hatch)
            axs[i].axvline(x = result["true_value_before_log"], color = "black", linestyle=":", lw = 2.0, label="JET (Cottrell '93) value")
        elif "density" in str(field).lower():
            if data_type == "epoch":
                axs[i].fill_between(x = [np.log10(result["true_value_before_log"] - 0.4E19), np.log10(result["true_value_before_log"] + 0.4E19)], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), color = error_color, alpha = error_alpha, hatch = error_hatch)
                axs[i].axvline(x = np.log10(result["true_value_before_log"]), color = "black", linestyle=":", lw = 2.0, label="JET (Cottrell '93) value")
            else:
                axs[i].fill_between(x = [result["true_value_before_log"] - 0.05, result["true_value_before_log"] + 0.05], y1 = 0, y2 = 1, transform = axs[i].get_xaxis_transform(), color = error_color, alpha = error_alpha, hatch = error_hatch)
                axs[i].axvline(x = result["true_value_before_log"], color = "black", linestyle=":", lw = 2.0, label="JET (Cottrell '93) value")

        best = field_results[abs(field_results["mean_denormed_error"]) == abs(field_results["mean_denormed_error"]).min()]
        hyd = field_results[field_results["algorithm"] == "aeon.HydraRegressor"]
        print(f"Best algorithm for {field}: {best['algorithm'].values[0]}, Prediction: {best['mean_denormed_prediction'].values[0]}, S.D. {best['denormed_std'].values[0]}, Hydra Prediction: {hyd['mean_denormed_prediction'].values[0]}, Hydra S.D. {hyd['denormed_std'].values[0]}")
   
    axs[0].legend(loc='center', ncols = 2, bbox_to_anchor = (0.3, 2.3))
    fig.supxlabel("Prediction", fontsize = 24)
    fig.supylabel("Target Field", fontsize = 24)
    axs[0].set_xlim(1.0, 5.0) # B0
    axs[1].set_xlim(0.0, 1.0) # pitch
    axs[2].set_xlim(19.0, 20.0) # log(density)
    axs[3].set_xlim(-4, -2) # log(alpha conc)
    if len(axs) > 4:
        axs[4].set_xlim(10, 10000) # background temperature
        axs[4].set_xscale("log")
    # axs[2].xaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    # axs[2].xaxis.set_minor_formatter(ticker.FormatStrFormatter("%.1f"))
    # axs[3].xaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
    plt.tight_layout()
    for ax in axs:
        ax.grid(axis="x", which="both")
    if save_dir is not None:
        plt.savefig(save_dir / f"tser_{data_type}_vs_JET_{csvResultsPath.parent.name}.png")
    plt.show()
        
def plot_all_predictions_for_one_algorithm(
        csvResultsPath : Path,
        algorithm_name : str,
        saveFolder : Path,
        noTitle : bool = True,
        doLog : bool = False
    ):
    
    results = pd.read_csv(csvResultsPath)
    outputFields = results["outputQuantity"].unique()
    colours = ["red", "green", "blue", "orange", "purple"]
    markers = ["o", "^", "s", "D", "X"]

    if not os.path.exists(saveFolder):
        os.makedirs(saveFolder)

    plt.subplots(figsize=(8, 8))
    allPredictions : pd.DataFrame = results[results["algorithm"] == algorithm_name]
    truth = allPredictions["trueValue_normalised"].to_numpy()
    plt.plot([np.min(truth), np.max(truth)], [np.min(truth), np.max(truth)], color = "black", linestyle="dashed", markersize = 20, label="ideal predictions")
    for i in range(len(outputFields)):
        field = outputFields[i]
        predictions : pd.DataFrame = allPredictions[allPredictions["outputQuantity"] == field]
        plt.scatter(predictions["trueValue_normalised"].to_numpy(), predictions["predictedValue_normalised"].to_numpy(), marker = markers[i], s = 50, color = colours[i], alpha = 0.8, label = epoch_utils.fieldNameToSymbol(field))
    plt.grid()
    if not noTitle:
        plt.title(f"{algorithm_name}")
    if doLog:
        plt.xscale("log")
        plt.yscale("log")
        plt.grid(which="both")

    plt.xlabel("True value [norm.]")
    plt.ylabel("Prediction [norm.]")

    # Set legend
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys())
    plt.savefig(saveFolder / f"{algorithm_name}_grouped_predictions.png", bbox_inches="tight")

def matrix_plot_growth_rates_and_heating(
        stats_folder : Path
):
    """
    Produces 3 plots: 2 matrix plots of simulation parameters and angles with growth rates and with electron heating, 
    and 1 2D plot of two of the heating analogues to check their correlation.
    """
    
    plt.rcParams.update({'axes.titlesize': 26.0})
    plt.rcParams.update({'axes.labelsize': 28.0})
    plt.rcParams.update({'xtick.labelsize': 22.0})
    plt.rcParams.update({'ytick.labelsize': 22.0})
    plt.rcParams.update({'legend.fontsize': 14.0})

    data_dict = {
        "sim_id" : [],
        "angle" : [],
        "B0" : [],
        "pitch" : [],
        "density" : [],
        "alpha_conc" : [],
        "gamma" : [],
        "electron_dE" : [],
        "E_conservation" : []
    }

    angles = glob.glob(str(stats_folder / "9*"))

    # Get all data
    for angle in angles:
        # Get simulation stats files
        simFiles = glob.glob(str(Path(angle) / "data" / "*_stats.nc"))
        for s in simFiles:
            stats = xr.open_datatree(
                s,
                engine="netcdf4"
            )
            data_dict["sim_id"].append(Path(s).name.split("_")[1])
            data_dict["angle"].append(int(Path(s).parent.parent.name))
            data_dict["B0"].append(stats.attrs["B0strength"])
            data_dict["pitch"].append(stats.attrs["pitch"])
            data_dict["density"].append(stats.attrs["backgroundDensity"])
            data_dict["alpha_conc"].append(stats.attrs["beamFraction"])
            data_dict["gamma"].append(stats["/Energy"].attrs["fastIonEnergyGamma"])
            data_dict["electron_dE"].append(stats["/Energy"].attrs["electronEnergyDensity_delta"])
            data_dict["E_conservation"].append(stats["/Energy"].attrs["totalEnergyDensityConservation_pct"])
            stats.close()

    data_df : pd.DataFrame = pd.DataFrame(data_dict)
    data_df["gamma"] = data_df["gamma"].clip(lower=0.01)
    data_df = data_df.assign(log_density = lambda d: np.log10(d.density))
    data_df = data_df.assign(log_alphaConc = lambda d: np.log10(d.alpha_conc))
    data_df = data_df.assign(log_gamma = lambda d: np.log10(d.gamma))
    data_df = data_df.assign(log_Econs = lambda d: np.log10(d.E_conservation))
    data_df = data_df.assign(log_edE = lambda d: np.log10(d.electron_dE))
    print(data_df)

    # Energy conservation
    x_field = "alpha_conc"
    y_field = "gamma"
    fig, ax = plt.subplots()
    # sc = data_df.plot.scatter(x = x_field, y = y_field, c="log_gamma", alpha = 0.8)
    sc = plt.scatter(data_df[x_field], data_df[y_field], alpha = 0.8)
    names = [f"sim: {f},\nangle: {a},\nB0: {b:.3f},\npitch: {c:.3f},\ndensity: {d:.3e},\nA.C.: {e:g}\n" for f, a, b, c, d, e in zip(data_df["sim_id"], data_df["angle"], data_df["B0"], data_df["pitch"], data_df["density"], data_df["alpha_conc"])]
    annot = ax.annotate("", xy=(0,0), xytext=(20,20),textcoords="offset points",
                    bbox=dict(boxstyle="round", fc="w"),
                    arrowprops=dict(arrowstyle="-"))
    annot.set_visible(False)
    fig.canvas.mpl_connect("motion_notify_event", lambda event: hover(event, annot, fig, sc, ax, names))
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(x_field)
    plt.ylabel(y_field)
    fig.tight_layout()
    plt.show()

    # Plotting interesting combinations
    # Grouped by angle
    # field = "gamma"
    # lg_means = data_df.groupby("angle")[field].mean()
    # lg_stds = data_df.groupby("angle")[field].std()
    # plt.bar(x=[str(a) for a in lg_means.index], height=lg_means.values, label = "mean")
    # plt.errorbar(x=[str(a) for a in lg_means.index], y=lg_means.values, yerr = lg_stds.values, fmt = "o", color = "r", label = "S.D.")
    # plt.xlabel("angle")
    # plt.legend()
    # plt.ylabel(field)
    # plt.tight_layout()
    # plt.show()

    # to_matrix_plot = {
    #     "angle" : data_df["angle"].to_numpy(),
    #     "B0" : data_df["B0"].to_numpy(),
    #     "pitch" : data_df["pitch"].to_numpy(),
    #     "log_density" : data_df["log_density"].to_numpy(),
    #     "log_alphaConc" : data_df["log_alphaConc"].to_numpy(),
    #     "log_gamma" : np.nan_to_num(data_df["log_gamma"].to_numpy()),
    #     "log E cons." : data_df["log_Econs"].to_numpy(),
    #     "log e- dE" : data_df["log_edE"].to_numpy(),
    # }
    # matrix_plot([v for v in to_matrix_plot.values()], [k for k in to_matrix_plot.keys()], plot_style="hdi", show_ticks=True)

def plot_power_spectrum_range(dataFile : Path, max_freq_Hz = 120.5):

    ds = xr.open_datatree(dataFile, engine="netcdf4")

    print("Woh")

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser("parser")
    parser.add_argument(
        "--dataFile",
        action="store",
        help="Filepath of simulation output data to plot, e.g. /data/run_23_stats.nc",
        required = False,
        type=Path
    )
    parser.add_argument(
        "--powerSpectrum",
        action="store_true",
        help="Calculate single power spectrum from a netcdf data file.",
        required = False
    )
    parser.add_argument(
        "--compareSpectra",
        action="store_true",
        help="Compare two sets of combined spectra. Requires two simulation number, plus a folder containing their original uncombined data and combined spectra (in subfolders).",
        required = False
    )
    parser.add_argument(
        "--dispersion",
        action="store_true",
        help="Plot dispersion relations in paper-friendly way.",
        required = False
    )
    parser.add_argument(
        "--energy",
        action="store_true",
        help="Plot energy traces in paper-friendly way.",
        required = False
    )
    parser.add_argument(
        "--cottrell",
        action="store_true",
        help="Plot TSER of Cottrell 1993 experimental data.",
        required = False
    )
    parser.add_argument(
        "--lhd",
        action="store_true",
        help="Plot TSER of LHD experimental data.",
        required = False
    )
    parser.add_argument(
        "--epoch",
        action="store_true",
        help="Use data handling for EPOCH-style data.",
        required = False
    )
    parser.add_argument(
        "--linear",
        action="store_true",
        help="Use data handling for James' linear data.",
        required = False
    )
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="Matrix plot growth rate and heating investigation.",
        required = False
    )
    parser.add_argument(
        "--predictions",
        action="store_true",
        help="Plot all TSER predictions for one algorithm on one plot.",
        required = False
    )
    parser.add_argument(
        "--log",
        action="store_true",
        help="Plot on log scale.",
        required = False
    )
    parser.add_argument(
        "--dataFolder",
        action="store",
        help="Filepath of folder of simulation output data to plot, e.g. /data/",
        required = False,
        type=Path
    )
    parser.add_argument(
        "--outputFolder",
        action="store",
        help="Filepath of folder for plot output.",
        required = False,
        type=Path
    )
    parser.add_argument(
        "--fields",
        action="store",
        help="Field(s) to plot, e.g. /Magnetic_Field_Bz/power/powerByFrequency",
        required = True,
        type=str,
        nargs="*"
    )
    parser.add_argument(
        "--sims",
        action="store",
        help="Simulation numbers to compare",
        required = False,
        type=str,
        nargs="*"
    )
    parser.add_argument(
        "--algorithm",
        action="store",
        help="Algorithm to plot.",
        required = False,
        type=str
    )
    parser.add_argument(
        "--lhdTestSpectrumNames",
        action="store",
        help="Name of LHD spectrum to test against, if required.",
        required = False,
        type=str,
        nargs="*"
    )
    parser.add_argument(
        "--timeStart",
        action="store",
        help="Start time for the FFT window, in gyroperiods.",
        required = False,
        type=float
    )
    parser.add_argument(
        "--timeEnd",
        action="store",
        help="End time for the FFT window, in gyroperiods.",
        required = False,
        type=float
    )
    parser.add_argument(
        "--maxK",
        action="store",
        help="Maximum wavenumber for plotting.",
        required = False,
        type=float
    )
    parser.add_argument(
        "--maxW",
        action="store",
        help="Maximum frequency for plotting.",
        required = False,
        type=float
    )
    parser.add_argument(
        "--equateAxes",
        action="store",
        help="Equate y-axes for the specified fields, e.g. Bz, Ex",
        required = False,
        type=str,
        nargs="*"
    )

    args = parser.parse_args()

    plt.rcParams.update({'axes.titlesize': 26.0})
    plt.rcParams.update({'axes.labelsize': 26.0})
    plt.rcParams.update({'xtick.labelsize': 18.0})
    plt.rcParams.update({'ytick.labelsize': 18.0})
    plt.rcParams.update({'legend.fontsize': 16.0})

    if args.matrix:
        matrix_plot_growth_rates_and_heating(args.dataFolder)
    if args.powerSpectrum:
        if args.dataFile:
            for f in args.fields:
                power_spectrum(args.dataFile, f)
        if args.dataFolder:
            all_power_spectra(args.dataFolder, args.fields)
    if args.compareSpectra:
        compare_spectra(args.dataFolder, args.sims, 50, args.equateAxes, args.log)
    if args.dispersion:
        dispersion_relations_for_papers(
            args.dataFolder, 
            args.outputFolder, 
            args.sims[0], 
            field=args.fields[0], 
            startTimeWindow=args.timeStart, 
            endTimeWindow=args.timeEnd, 
            maxK=args.maxK, 
            maxW=args.maxW
        )
    if args.energy:
        energy_plots_for_papers(args.dataFolder, args.outputFolder)
    if args.cottrell:
        plot_cottrell_regression(args.dataFile, data_type = "linear" if args.linear else "epoch", save_dir = args.outputFolder)
    if args.lhd:
        for spec_name in args.lhdTestSpectrumNames:
            plot_lhd_regression(args.dataFile, spec_name, args.outputFolder)
    if args.predictions:
        plot_all_predictions_for_one_algorithm(args.dataFile, args.algorithm, args.outputFolder)

