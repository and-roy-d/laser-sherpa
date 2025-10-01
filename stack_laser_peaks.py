import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import norm, skew, kurtosis
from scipy import signal
import os
import matplotlib.gridspec as gridspec

# Define the laser photon energy as a global constant for clarity
E_GAMMA = 3.067  # eV


def gaussian(x, amplitude, center, sigma):
    """Standard Gaussian function"""
    return amplitude * np.exp(-(x - center) ** 2 / (2 * sigma ** 2))


def ph_to_energy_taylor(ph, energy_ref, mu_ref, m1, m2):
    """Convert pulse height to energy by inverting the Taylor expansion."""
    delta_mu = ph - mu_ref
    if np.abs(m2) < 1e-10:
        delta_E = delta_mu / m1
    else:
        discriminant = m1 ** 2 - 4 * m2 * (-delta_mu)
        linear_approx = delta_mu / m1
        sqrt_term = np.sqrt(np.clip(discriminant, a_min=0, a_max=None))
        quad_solution = (-m1 + sqrt_term) / (2 * m2)
        delta_E = np.where(discriminant < 0, linear_approx, quad_solution)
    return energy_ref + delta_E


def get_calibration_params(element):
    """Get calibration parameters for specified element"""
    calibrations = {
        'O': {
            'm1': 0.9672, 'm2': -9.1e-5, 'energy_ref': 171 * E_GAMMA,
            'n0': 171, 'mu_ref': 534.877
        },
        'Al': {
            'm1': 0.80083, 'm2': -7.87e-5, 'energy_ref': 485 * E_GAMMA,
            'n0': 485, 'mu_ref': 1383.203
        }
    }
    if element not in calibrations:
        raise ValueError(f"Element '{element}' not supported. Use 'O' or 'Al'")
    return calibrations[element]


def load_tes_data(filepath):
    """Load TES data from CSV file"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    print(f"Loading data from {filepath}")
    df = pd.read_csv(filepath)
    return df


def calculate_expected_peaks(element, n_range=(-40, 40)):
    """Calculate expected pulse heights and energies for photon numbers around n0"""
    calib = get_calibration_params(element)
    n0, energy_ref, mu_ref = calib['n0'], calib['energy_ref'], calib['mu_ref']
    expected_peaks = {}
    for delta_n in range(n_range[0], n_range[1] + 1):
        n = n0 + delta_n
        if n <= 0: continue
        expected_energy = energy_ref * (n / n0)
        expected_mu = mu_ref + calib['m1'] * (expected_energy - energy_ref) + calib['m2'] * (
                    expected_energy - energy_ref) ** 2
        expected_peaks[n] = {'expected_energy': expected_energy, 'expected_mu': expected_mu}
    print(f"Calculated expected positions for {len(expected_peaks)} peaks.")
    return expected_peaks


def group_data_by_midpoint_boundaries(pulse_heights, counts, expected_peaks, element):
    """Group data points by assigning them to the closest expected peak using midpoint boundaries."""
    peak_data = {}
    sorted_n = sorted(expected_peaks.keys())
    calib = get_calibration_params(element)
    for i, n in enumerate(sorted_n):
        if i == 0:
            left_boundary = -np.inf
        else:
            prev_n = sorted_n[i - 1]
            left_boundary = (expected_peaks[n]['expected_mu'] + expected_peaks[prev_n]['expected_mu']) / 2
        if i == len(sorted_n) - 1:
            right_boundary = np.inf
        else:
            next_n = sorted_n[i + 1]
            right_boundary = (expected_peaks[n]['expected_mu'] + expected_peaks[next_n]['expected_mu']) / 2

        mask = (pulse_heights >= left_boundary) & (pulse_heights < right_boundary)
        if np.sum(mask) > 0:
            peak_counts = counts[mask]
            peak_energies = ph_to_energy_taylor(pulse_heights[mask], calib['energy_ref'], calib['mu_ref'], calib['m1'],
                                                calib['m2'])
            total_counts = np.sum(peak_counts)
            center_energy = float(np.sum(peak_energies * peak_counts) / total_counts) if total_counts > 0 else float(
                expected_peaks[n]['expected_energy'])
            peak_data[n] = {'energies': peak_energies, 'counts': peak_counts, 'center_energy': center_energy}
    print(f"Found data for {len(peak_data)} peaks using midpoint boundaries.")
    return peak_data


def group_data_fixed_window(pulse_heights, counts, expected_peaks, element, window_halfwidth=1.5):
    """Group data by fixed energy window ±window_halfwidth eV around each expected peak center."""
    peak_data = {}
    calib = get_calibration_params(element)
    energies = ph_to_energy_taylor(pulse_heights, calib['energy_ref'], calib['mu_ref'], calib['m1'], calib['m2'])
    for n, peak_info in expected_peaks.items():
        center_energy = peak_info['expected_energy']
        left_bound = center_energy - window_halfwidth
        right_bound = center_energy + window_halfwidth
        mask = (energies >= left_bound) & (energies < right_bound)
        if np.sum(mask) > 0:
            peak_counts = counts[mask]
            peak_energies = energies[mask]
            total_counts = np.sum(peak_counts)
            center_energy_weighted = float(np.sum(peak_energies * peak_counts) / total_counts) if total_counts > 0 else center_energy
            peak_data[n] = {'energies': peak_energies, 'counts': peak_counts, 'center_energy': center_energy_weighted}
    print(f"Found data for {len(peak_data)} peaks using fixed ±{window_halfwidth} eV windows.")
    return peak_data


def stack_tes_peaks(peak_data, energy_bin_width=0.05):
    """Stack TES laser peaks after alignment in energy space."""
    if not peak_data: return np.array([]), np.array([])
    all_relative_energies, all_counts = [], []
    for n, data in peak_data.items():
        all_relative_energies.extend(data['energies'] - data['center_energy'])
        all_counts.extend(data['counts'])
    bins = np.arange(-15, 15 + energy_bin_width, energy_bin_width)
    stacked_counts, _ = np.histogram(all_relative_energies, bins=bins, weights=all_counts)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    return bin_centers, stacked_counts


def create_symmetric_profile(energy_scale, stacked_counts):
    """Create symmetric profile by averaging equivalent halves."""
    center_bin_index = np.argmin(np.abs(energy_scale))
    symmetric_counts = stacked_counts.copy()
    num_bins = min(center_bin_index, len(stacked_counts) - 1 - center_bin_index)
    for i in range(1, num_bins):
        avg_count = (stacked_counts[center_bin_index - i] + stacked_counts[center_bin_index + i]) / 2.0
        symmetric_counts[center_bin_index - i] = avg_count
        symmetric_counts[center_bin_index + i] = avg_count
    return symmetric_counts


def analyze_single_gaussian_fit(energy_scale, stacked_counts, detector_fwhm):
    """Fit a single Gaussian and calculate residuals and reduced chi-squared."""
    if len(energy_scale) == 0 or np.sum(stacked_counts) < 10: return None, None, None, None
    detector_sigma = detector_fwhm / 2.355
    amplitude_guess, center_guess = np.max(stacked_counts), energy_scale[np.argmax(stacked_counts)]
    initial_guess = [amplitude_guess, center_guess, detector_sigma]
    bounds = ([0, -np.inf, 0], [np.inf, np.inf, np.inf])
    try:
        popt, pcov = curve_fit(gaussian, energy_scale, stacked_counts, p0=initial_guess,
                               sigma=np.sqrt(np.maximum(stacked_counts, 1)), bounds=bounds)
        fitted_curve = gaussian(energy_scale, *popt)

        uncertainty = np.sqrt(np.maximum(stacked_counts, 1))
        uncertainty[uncertainty == 0] = 1
        residuals_sigma = (stacked_counts - fitted_curve) / uncertainty

        chi_squared = np.sum(residuals_sigma ** 2)
        dof = len(energy_scale) - len(popt)  # degrees of freedom
        reduced_chi_squared = chi_squared / dof if dof > 0 else 0

        return popt, fitted_curve, residuals_sigma, reduced_chi_squared
    except Exception as e:
        print(f"Single-Gaussian fitting failed: {e}")
        return None, None, None, None


def plot_real_data_results(results):
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    n_regions = len(results)
    if n_regions == 0: return

    main_fontsize = 12
    tick_fontsize = 10

    plt.close('all')
    fig = plt.figure(figsize=(9 * n_regions, 16), dpi=150)
    gs_main = gridspec.GridSpec(2, n_regions, height_ratios=[1, 3], hspace=0.3)

    for i, (region, data) in enumerate(results.items()):
        calib = data['calibration']
        raw_counts = data['full_spectrum']['counts']
        n0_label = f"$n_0$ = {calib['n0']}"
        counts_label = f"Raw counts = {np.sum(raw_counts)}"
        column_title = ("Oxygen K" if region == 'OK' else "Aluminum K") + f" ({n0_label}, {counts_label})"

        ax1 = fig.add_subplot(gs_main[0, i])
        energy_axis = ph_to_energy_taylor(data['full_spectrum']['ph'], calib['energy_ref'], calib['mu_ref'],
                                          calib['m1'], calib['m2'])

        data_color = 'C0'
        ax1.step(energy_axis, raw_counts, where='mid', label='Raw Data', color=data_color, lw=1.2)
        ax1.fill_between(energy_axis, raw_counts, step='mid', color=data_color, alpha=0.2)
        ax1.plot(energy_axis, data['full_spectrum']['baseline'], color='green', linestyle='-', lw=1.5,
                 label='Filtered Baseline')

        ax1.set_xlabel('Energy (eV)', fontsize=main_fontsize)
        ax1.set_ylabel('Counts', fontsize=main_fontsize)
        ax1.set_title(column_title, fontsize=main_fontsize, weight='bold')
        ax1.legend(fontsize=tick_fontsize)
        ax1.grid(True, alpha=0.4)
        ax1.tick_params(axis='both', which='major', labelsize=tick_fontsize)
        min_energy = min(p['expected_energy'] for p in data['expected_peaks'].values())
        max_energy = max(p['expected_energy'] for p in data['expected_peaks'].values())
        ax1.set_xlim(min_energy, max_energy)

        n0_energy = calib['energy_ref']
        y_pos_interp = np.interp(n0_energy, energy_axis, raw_counts)
        ax1.annotate('', xy=(n0_energy, y_pos_interp),
                     xytext=(n0_energy, y_pos_interp + 0.3 * ax1.get_ylim()[1]),
                     arrowprops=dict(facecolor='k', edgecolor='gray', alpha=1, shrink=0.05, width=0.5, headwidth=4))

        gs_bottom = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_main[1, i], height_ratios=[6, 1], hspace=0)

        ax_combined = fig.add_subplot(gs_bottom[0])
        ax_res = fig.add_subplot(gs_bottom[1], sharex=ax_combined)

        ax_combined.step(data['relative_energies'], data['stacked_counts'], 'b-', where='mid', label='Stacked Data', alpha=0.5, lw=1.2)
        ax_combined.step(data['relative_energies'], data['symmetric_counts'], where='mid', color='black', label='Symmetrized Data', alpha=0.8)
        if data['sg_fitted_curve'] is not None:
            ax_combined.plot(data['relative_energies'], data['sg_fitted_curve'], 'r-', linewidth=2, label='Single-Gaussian Fit')

        ax_combined.set_ylabel('Counts', fontsize=main_fontsize)
        ax_combined.legend(loc='upper right', fontsize=tick_fontsize)
        ax_combined.grid(True, alpha=0.4)
        ax_combined.tick_params(axis='x', which='major', labelsize=0)
        ax_combined.tick_params(axis='y', which='major', labelsize=tick_fontsize)
        total_stacked_counts = np.sum(data['stacked_counts'])
        text_str = f'Total Stacked Counts: {total_stacked_counts:,.0f}\n'
        # text_str += f'Total Symm. Counts: {np.sum(data["symmetric_counts"]):,.0f}\n'
        if data['sg_fwhm'] is not None:
            text_str += f'Fit FWHM: {data["sg_fwhm"]:.3f} eV\n'
        if data['sg_red_chi_sq'] is not None:
            text_str += f'Reduced $\\chi^2/\\nu$: {data["sg_red_chi_sq"]:.2f}\n'
        # if "skewness" in data and "kurtosis" in data:
        #     text_str += f'Skewness: {data["skewness"]:.3f}\nKurtosis: {data["kurtosis"]:.3f}'
        ax_combined.text(0.04, 0.95, text_str, transform=ax_combined.transAxes, fontsize=main_fontsize, va='top',
                         bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7))

        if data['sg_residuals'] is not None:
            ax_res.step(data['relative_energies'], data['sg_residuals'], where='mid', color='gray')
            ax_res.axhline(0, color='r', linestyle='--', linewidth=1)
            ax_res.set_xlabel(r'Relative energy to $n_0$ peak (eV)', fontsize=main_fontsize)
            ax_res.set_ylabel(r'Residual ($\sigma$)', fontsize=main_fontsize)
            ax_res.set_ylim(-6, 6)
            ax_res.set_yticks([-5, 0, 5])
            ax_res.grid(True, alpha=0.4)
            ax_res.tick_params(axis='both', which='major', labelsize=tick_fontsize)
            ax_res.set_xlim(-2, 2)

    # fig.tight_layout(pad=1.0)
    fig.subplots_adjust(top=0.95, bottom=0.05, left=0.05, right=0.95, wspace=0.15)
    return fig


def analyze_real_data(subtract_baseline=True, use_midpoint_boundaries=True):
    """Main analysis function to process TES data from CSV files."""
    print("=" * 60 + "\nTES LASER PEAK STACKING ANALYSIS\n" + "=" * 60)
    results = {}
    data_files = {
        'OK': {'filepath': 'TES21_Pulses_20240112_201431_fitRegionOK.csv', 'element': 'O', 'expected_fwhm': 1.46},
        'AlK': {'filepath': 'TES21_Pulses_20240112_201431_fitRegionAlK.csv', 'element': 'Al', 'expected_fwhm': 1.79}
    }

    for region, params in data_files.items():
        print(f"\n=== Processing {region} Region ===")
        try:
            df = load_tes_data(params['filepath'])
            pulse_heights = df['LaserBins'].dropna().values
            counts = df['LaserCounts'].dropna().values

            if subtract_baseline:
                window_length, polyorder = 251, 3
                sg_baseline = signal.savgol_filter(counts, window_length, polyorder)
                cleaned_counts = np.maximum(0, counts - sg_baseline)
            else:
                sg_baseline = np.zeros_like(counts)
                cleaned_counts = counts.copy()

            expected_peaks = calculate_expected_peaks(params['element'], n_range=(-40, 40))

            if use_midpoint_boundaries:
                peak_data = group_data_by_midpoint_boundaries(pulse_heights, cleaned_counts, expected_peaks,
                                                              params['element'])
            else:
                peak_data = group_data_fixed_window(pulse_heights, cleaned_counts, expected_peaks,
                                                    params['element'], window_halfwidth=1.5)

            if not peak_data: continue

            relative_energies, stacked_counts = stack_tes_peaks(peak_data)
            if len(stacked_counts) == 0: continue

            symmetric_counts = create_symmetric_profile(relative_energies, stacked_counts)

            sg_popt, sg_curve, sg_residuals, sg_red_chi_sq = analyze_single_gaussian_fit(relative_energies,
                                                                                         symmetric_counts,
                                                                                         params['expected_fwhm'])
            sg_fwhm = 2.355 * sg_popt[2] if sg_popt is not None else None

            # Compute skewness and kurtosis of symmetric profile
            skew_val = skew(symmetric_counts) if len(symmetric_counts) > 2 else None
            kurt_val = kurtosis(symmetric_counts) if len(symmetric_counts) > 2 else None

            results[region] = {
                'full_spectrum': {'ph': pulse_heights, 'counts': counts, 'baseline': sg_baseline},
                'calibration': get_calibration_params(params['element']),
                'expected_peaks': expected_peaks,
                'relative_energies': relative_energies, 'stacked_counts': stacked_counts,
                'symmetric_counts': symmetric_counts,
                'sg_fitted_curve': sg_curve,
                'sg_residuals': sg_residuals,
                'sg_red_chi_sq': sg_red_chi_sq,
                'sg_fwhm': sg_fwhm,
                'sg_fwhm_err': 0,  # Placeholder, could add error propagation later
                'skewness': skew_val,
                'kurtosis': kurt_val,
            }
        except Exception as e:
            print(f"Error processing {region}: {e}")

    return results


if __name__ == '__main__':
    # Example usage:
    results = analyze_real_data(subtract_baseline=False, use_midpoint_boundaries=True)
    fig = plot_real_data_results(results)
    plt.show()
