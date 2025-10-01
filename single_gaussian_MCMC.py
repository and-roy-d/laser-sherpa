import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from lmfit import Minimizer, Parameters, report_fit, conf_interval, report_ci
from scipy.special import gammaln
import os

# --- Helper and Model functions ---
E_GAMMA = 3.067


def gaussian(x, amplitude, center, sigma):
    if sigma <= 0: return np.full_like(x, np.inf)
    return amplitude * np.exp(-(x - center) ** 2 / (2 * sigma ** 2))


def get_calib_constants(element):
    if element == 'O':
        return {'n0': 171, 'E_gamma': E_GAMMA, 'fwhm_guess_ev': 1.46, 'mu_n0_guess': 534.877, 'm1_guess': 0.9672,
                'm2_guess': -9.1e-05}
    elif element == 'Al':
        return {'n0': 485, 'E_gamma': E_GAMMA, 'fwhm_guess_ev': 1.79, 'mu_n0_guess': 1383.203, 'm1_guess': 0.80083,
                'm2_guess': -7.87e-05}
    else:
        raise ValueError("Element must be 'O' or 'Al'")


def neg_log_likelihood(params, x, data, const, model_func):
    model = model_func(x, const, params)
    if np.any(np.isinf(model)) or np.any(np.isnan(model)): return np.inf
    model = np.maximum(model, 1e-9)
    stat = 2 * np.sum(model - data * np.log(model))
    return stat if np.isfinite(stat) else np.inf


def global_single_gaussian_model(x_phu, const, params):
    """Single Gaussian model where ngroup is a variable parameter."""
    mu_n0, m1, m2 = params['mu_n0'].value, params['m1'].value, params['m2'].value
    sigma = params['sigma'].value
    A0, sigma_group = params['A0'].value, params['sigma_group'].value
    ngroup = params['ngroup'].value  # ngroup is now a fit parameter

    n0, E_gamma = const['n0'], const['E_gamma']
    y_model = np.zeros_like(x_phu)
    energy_ref = n0 * E_gamma
    n_range = range(const['n0'] - 40, const['n0'] + 41)
    for n in n_range:
        A_n = A0 * np.exp(-(n - ngroup) ** 2 / (2 * sigma_group ** 2))
        delta_E = (energy_ref * (n / n0)) - energy_ref
        mu_n = mu_n0 + m1 * delta_E + m2 * delta_E ** 2
        y_model += gaussian(x_phu, A_n, mu_n, sigma)
    return y_model


def plot_final_results(results):
    fig, axes = plt.subplots(1, len(results), figsize=(12, 5), squeeze=False)
    fig.suptitle('Final Fit Results with Confidence Intervals', fontsize=16)
    for i, (element, res) in enumerate(results.items()):
        ax = axes[0, i]
        fit_result, const, x, y, red_chi_sq = res['result'], res['const'], res['x_data'], res['y_data'], res[
            'red_chi_sq']
        fit_curve = global_single_gaussian_model(x, const, fit_result.params)
        ax.step(x, y, where='mid', label='Data', color='k', alpha=0.7)
        ax.plot(x, fit_curve, 'r-', label=f'Fit ($\\chi^2_\\nu$={red_chi_sq:.3f})', lw=1.5)
        ax.set_title(f'{element} Data')
        ax.set_xlabel('Pulse Height (PHU)')
        ax.set_ylabel('Counts')
        ax.legend()
        ax.grid(True, linestyle=':')
    plt.tight_layout(rect=[0, 0, 1, 0.96])


def perform_final_fit(files):
    """
    Performs a stable fit and calculates robust confidence intervals
    using a hybrid fitting approach with 7 free parameters.
    """
    print("\n>>> RUNNING FINAL STABLE FIT with CONFIDENCE INTERVALS <<<")
    results = {}
    for element, filepath in files.items():
        if not os.path.exists(filepath): continue
        print(f"\n--- Fitting {element} Data ---")
        df = pd.read_csv(filepath)
        x_data, y_data = df['LaserBins'].dropna().values, df['LaserCounts'].dropna().values
        y_err = np.sqrt(np.maximum(y_data, 1))
        const = get_calib_constants(element)

        # Set up all 7 parameters
        params = Parameters()
        params.add('mu_n0', value=const['mu_n0_guess'])
        params.add('m1', value=const['m1_guess'])
        params.add('m2', value=const['m2_guess'], max=0)
        sigma_guess_phu = (const['fwhm_guess_ev'] * const['m1_guess']) / 2.355
        params.add('sigma', value=sigma_guess_phu, min=0.1)
        params.add('A0', value=np.max(y_data), min=0)
        sigma_group_guess = 40 if element == 'O' else 60
        params.add('sigma_group', value=sigma_group_guess, min=1)
        # --- KEY CHANGE: Add ngroup as a varying parameter with bounds ---
        params.add('ngroup', value=const['n0'], min=const['n0'] - 25, max=const['n0'] + 25)

        # --- Step 1: Find best-fit values using C-statistic ---
        print("Step 1: Finding best-fit with Nelder-Mead (using C-statistic)...")
        minimizer_cstat = Minimizer(neg_log_likelihood, params,
                                    fcn_args=(x_data, y_data, const, global_single_gaussian_model))
        result_cstat = minimizer_cstat.minimize(method='nelder')
        print("\n--- Best-Fit Parameters (from C-stat) ---")
        report_fit(result_cstat)

        # --- Step 2: Get initial uncertainties using least-squares ---
        print("\nStep 2: Estimating initial uncertainties with least-squares...")

        def residual(p):
            model = global_single_gaussian_model(x_data, const, p)
            return (y_data - model) / y_err

        minimizer_leastsq = Minimizer(residual, result_cstat.params)
        result_leastsq = minimizer_leastsq.minimize(method='leastsq')
        print("\n--- Least-Squares result (for error estimation) ---")
        report_fit(result_leastsq)

        # --- Step 3: Calculate confidence intervals ---
        print("\nStep 3: Calculating 1-sigma confidence intervals...")
        ci, _ = conf_interval(minimizer_leastsq, result_leastsq, sigmas=[1], trace=True)
        print("\n--- Confidence Intervals (1-sigma) ---")
        report_ci(ci)

        dof = len(x_data) - result_cstat.nvarys
        chi_sq = np.sum(((global_single_gaussian_model(x_data, const, result_cstat.params) - y_data) / y_err) ** 2)
        red_chi_sq = chi_sq / dof if dof > 0 else np.inf
        print(f"\nGoodness of Fit (from C-stat params): χ²/ν = {red_chi_sq:.3f} for {dof} dof")

        results[element] = {'result': result_cstat, 'const': const, 'x_data': x_data, 'y_data': y_data,
                            'red_chi_sq': red_chi_sq}

    plot_final_results(results)


# =============================================================================
# MAIN EXECUTION BLOCK
# =============================================================================
if __name__ == "__main__":
    import lmfit  # Ensure lmfit is imported to access conf_interval and report_ci

    files = {
        'O': 'TES21_Pulses_20240112_201431_fitRegionOK.csv',
        'Al': 'TES21_Pulses_20240112_201431_fitRegionAlK.csv'
    }

    perform_final_fit(files)

    print("\nAnalysis finished. Displaying plots.")
    plt.show()