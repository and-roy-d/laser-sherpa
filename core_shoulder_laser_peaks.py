import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from lmfit import Minimizer, Parameters, report_fit, conf_interval, report_ci
from scipy.special import gammaln, erfc
import matplotlib.gridspec as gridspec
import os
import io
from contextlib import redirect_stdout

# =============================================================================
# COMMON HELPER FUNCTIONS
# =============================================================================
E_GAMMA = 3.067


def gaussian(x, amplitude, center, sigma):
    """Standard Gaussian function."""
    x = np.asarray(x)
    if sigma <= 0:
        return np.full_like(x, np.inf)
    return amplitude * np.exp(-(x - center) ** 2 / (2 * sigma ** 2))


def get_calib_constants(element):
    """Returns constants and initial guesses for the model."""
    if element == 'O':
        return {'n0': 171, 'E_gamma': E_GAMMA, 'fwhm_guess_ev': 1.46, 'mu_n0_guess': 534.877, 'm1_guess': 0.9672,
                'm2_guess': -9.1e-05}
    elif element == 'Al':
        return {'n0': 485, 'E_gamma': E_GAMMA, 'fwhm_guess_ev': 1.79, 'mu_n0_guess': 1383.203, 'm1_guess': 0.80083,
                'm2_guess': -7.87e-05}
    else:
        raise ValueError("Element must be 'O' or 'Al'")


def neg_log_likelihood(params, x_data, y_data, const, model_func):
    x_data = np.asarray(x_data).flatten()
    model_vals = model_func(x_data, const, params)
    # Poisson likelihood:
    return 2 * np.sum(model_vals - y_data + y_data * np.log((y_data + 1e-12) / (model_vals + 1e-12))) #returns a scalar




import time


def save_fit_report(element, result_cstat, result_leastsq, ci_report_str, red_chi_sq, model_name):
    """Saves a comprehensive fit report to a text file."""
    filename = f"{model_name.replace(' ', '_')}_{element}_fit_report.txt"
    with open(filename, 'w') as f:
        # ... (header information is the same) ...
        f.write("=" * 60 + "\n")
        f.write(f"FIT REPORT for {model_name}\n")
        f.write(f"Element: {element}\n")
        f.write(f"Report generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")

        f.write("--- Goodness of Fit (from C-stat best-fit values) ---\n")
        f.write(f"Reduced Chi-Squared: {red_chi_sq:.4f}\n")
        f.write(f"Degrees of Freedom: {result_cstat.nfree}\n\n")

        f.write("--- Final Best-Fit Parameters and 1-Sigma Confidence Intervals ---\n")
        f.write(ci_report_str)
        f.write("\n\n")

        f.write("--- Least-Squares Estimation Details (for context) ---\n")
        f_buffer_fit = io.StringIO()
        with redirect_stdout(f_buffer_fit):
            report_fit(result_leastsq, show_correl=True, min_correl=0.1)
        ls_report_str = f_buffer_fit.getvalue()
        f.write(ls_report_str)
        # ----------------------------------------------------------

    print(f"Fit report for {element} saved to '{filename}'")


# =============================================================================
# MODEL 1: TWO-GAUSSIAN (CORE + SHOULDER)
# =============================================================================

def global_two_gaussian_model(x_phu, const, params):
    x_phu = np.asarray(x_phu)
    mu_n0, m1, m2 = params['mu_n0'].value, params['m1'].value, params['m2'].value
    sigma_core, f, w = params['sigma_core'].value, params['f'].value, params['w'].value
    A0, sigma_group, ngroup = params['A0'].value, params['sigma_group'].value, params['ngroup'].value
    n0, E_gamma = const['n0'], const['E_gamma']

    n_range = np.arange(n0 - 40, n0 + 41)
    A_n = A0 * np.exp(-((n_range - ngroup) ** 2) / (2 * sigma_group ** 2))
    delta_E = (n_range * E_gamma) - (n0 * E_gamma)
    mu_n = mu_n0 + m1 * delta_E + m2 * delta_E ** 2

    # Now create a 2D array of shape (len(n_range), len(x_phu)) with Gaussian values
    gauss_core = np.exp(-((x_phu[None, :] - mu_n[:, None]) ** 2) / (2 * sigma_core ** 2))
    gauss_shoulder = np.exp(-((x_phu[None, :] - mu_n[:, None]) ** 2) / (2 * (w * sigma_core) ** 2))

    y_model = np.sum(A_n[:, None] * gauss_core + f * A_n[:, None] * gauss_shoulder, axis=0)
    return y_model



def perform_two_gaussian_fit(files):
    # ... (function is mostly unchanged, but now calls the plotter) ...
    print("\n" + "=" * 60)
    print(">>> MODEL 1: TWO-GAUSSIAN FIT with CONFIDENCE INTERVALS <<<")
    print("=" * 60)
    results = {}
    for element, filepath in files.items():
        if not os.path.exists(filepath): continue
        print(f"\n--- Fitting {element} Data ---")
        df = pd.read_csv(filepath)
        x_data, y_data = df['LaserBins'].dropna().values, df['LaserCounts'].dropna().values
        y_err = np.sqrt(np.maximum(y_data, np.ones_like(y_data)))
        const = get_calib_constants(element)
        params = Parameters()
        params.add('mu_n0', value=const['mu_n0_guess'], min = const['mu_n0_guess']-1.5, max = const['mu_n0_guess']+1.5)
        params.add('m1', value=const['m1_guess'], min = const['m1_guess']*0.95, max = const['m1_guess']*1.05)
        params.add('m2', value=const['m2_guess'], min = const['m2_guess']*1.05, max = const['m2_guess']*0.95 )
        params.add('sigma_core', value=0.45, min=0.1, max=1)
        params.add('f', value=0.1, min=0, max=0.5)
        params.add('w', value=60 if element =='O' else 3, min=1)
        params.add('A0', value=np.max(y_data), min=0)
        params.add('sigma_group', value=40 if element == 'O' else 60, min=1)
        ngroup = 185 if element == 'O' else 455
        params.add('ngroup', value=ngroup, min=ngroup - 10, max=ngroup + 10)
        print("Step 1: Finding best-fit with Nelder-Mead (using C-statistic)...")
        # print("x_data shape BEFORE minimize:", x_data.shape)
        minimizer_cstat = Minimizer(neg_log_likelihood, params,
                                    fcn_args=(x_data, y_data, const, global_two_gaussian_model))
        result_cstat = minimizer_cstat.minimize(method='nelder')
        print("\n--- Best-Fit Parameters (from C-stat) ---");
        report_fit(result_cstat)
        print("\nStep 2: Estimating initial uncertainties with least-squares...")

        def residual_2g(p, x, y, const, y_err):
            model = global_two_gaussian_model(x, const, p)
            return (model - y) / y_err

        minimizer_leastsq = Minimizer(residual_2g, result_cstat.params, fcn_args=(x_data, y_data, const, y_err))
        result_leastsq = minimizer_leastsq.minimize(method='leastsq')

        # print("\nStep 3: Calculating 1-sigma confidence intervals...")
        # ci = conf_interval(minimizer_leastsq, result_leastsq, sigmas=[1], trace=True)
        #
        # # --- UNIVERSAL WORKAROUND for capturing report_ci text ---
        # f_buffer_ci = io.StringIO()
        # with redirect_stdout(f_buffer_ci):
        #     report_ci(ci)
        # ci_report_str = f_buffer_ci.getvalue()
        # # ----------------------------------------------------------
        #
        # print("\n--- Final Results ---")
        # print(ci_report_str)
        ci_report_str=''
        dof = len(x_data) - result_cstat.nvarys
        chi_sq = np.sum(((global_two_gaussian_model(x_data, const, result_cstat.params) - y_data) / y_err) ** 2)
        red_chi_sq = chi_sq / dof
        save_fit_report(element, result_cstat, result_leastsq, ci_report_str, red_chi_sq, "Two_Gaussian")
        print(f"\nGoodness of Fit (from C-stat params): χ²/ν = {red_chi_sq:.3f}")
        results[element] = {'result': result_cstat, 'const': const, 'x_data': x_data, 'y_data': y_data, 'y_err': y_err,
                            'red_chi_sq': red_chi_sq}

    plot_2g_fit_results(results, global_two_gaussian_model, "Two-Gaussian Model")
    return "Two-Gaussian model fit complete."

def plot_2g_fit_results(results, model_func, model_name):
    """
    Generates plots of the fit, residuals, and core+shoulder LSFs for each dataset.
    """
    num_elements = len(results)
    fig = plt.figure(figsize=(8 * num_elements, 10), dpi=100)
    gs_main = gridspec.GridSpec(1, num_elements, figure=fig, wspace=0.3)
    fig.suptitle(f'Fit Results for {model_name}', fontsize=16, weight='bold')

    for i, (element, res) in enumerate(results.items()):
        # Layout: Fit + Residuals + LSF
        gs_col = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_main[i], height_ratios=[4, 2.5], hspace=0.35)
        gs_fit_res = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_col[0], height_ratios=[3, 1], hspace=0)

        ax_fit = fig.add_subplot(gs_fit_res[0])
        ax_res = fig.add_subplot(gs_fit_res[1], sharex=ax_fit)
        ax_lsf = fig.add_subplot(gs_col[1])

        fit_result, const = res['result'], res['const']
        x, y, y_err, red_chi_sq = res['x_data'], res['y_data'], res['y_err'], res['red_chi_sq']
        p = fit_result.params

        # Plot Fit
        fit_curve = model_func(x, const, p)
        ax_fit.step(x, y, where='mid', label='Data', color='k', alpha=0.7)
        ax_fit.plot(x, fit_curve, 'r-', label=f'Fit ($\\chi^2_\\nu$={red_chi_sq:.3f})', lw=1.5)
        ax_fit.set_title(f'{element} Data', weight='bold')
        ax_fit.set_ylabel('Counts')
        ax_fit.legend()
        ax_fit.grid(True, linestyle=':')
        plt.setp(ax_fit.get_xticklabels(), visible=False)

        # Residuals
        residuals = (y - fit_curve) / y_err
        ax_res.step(x, residuals, where='mid', color='gray')
        ax_res.axhline(0, color='r', linestyle='--')
        ax_res.set_xlabel('Pulse Height (PHU)')
        ax_res.set_ylabel('Residuals (σ)')
        ax_res.set_ylim(-5, 5)
        ax_res.grid(True, linestyle=':')

        # Core LSF (energy-domain)
        ph_rel = np.linspace(-15, 15, 1000)
        en_rel = ph_rel / p['m1'].value
        f = p['f'].value
        f_err = getattr(p['f'], 'stderr', 0) or 0

        w = p['w'].value
        w_err = getattr(p['w'], 'stderr', 0) or 0

        sigma = p['sigma_core'].value
        sigma_err = getattr(p['sigma_core'], 'stderr', 0) or 0

        m1 = p['m1'].value

        fwhm_core_ev = 2.355 * sigma / m1
        fwhm_core_ev_err = (2.355 / m1) * sigma_err  # uncertainty from sigma only

        amp = 1.0
        core = amp * np.exp(-ph_rel ** 2 / (2 * sigma ** 2))
        shoulder = f * amp * np.exp(-ph_rel ** 2 / (2 * (w * sigma) ** 2))
        total = core + shoulder

        ax_lsf.plot(en_rel, total, 'r-', label='Total LSF', lw=2)
        ax_lsf.fill_between(en_rel, total, color='red', alpha=0.1)
        ax_lsf.plot(en_rel, core, 'g--', label=f'Core (FWHM = {fwhm_core_ev:.3f} eV)')
        ax_lsf.plot(en_rel, shoulder, 'b:', label=f'Shoulder (f = {f:.2f}, w = {w:.2f}')

        ax_lsf.set_title('Derived Line Shape Function')
        ax_lsf.set_xlabel('Relative Energy (eV)')
        ax_lsf.set_ylabel('Normalized Amplitude')
        ax_lsf.set_xlim(-5, 5)
        ax_lsf.legend()
        ax_lsf.grid(True, linestyle=':')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    filename = f"{model_name.replace(' ', '_')}_fit_plots.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Plot saved to '{filename}'")

# =============================================================================
# MODEL 2: ASYMMETRIC TAILS
# =============================================================================

def _tail_component(x, mu, sigma, lam, amp, side='left', truncate=False, del_ph=np.inf):
    """One-sided exponentially modified Gaussian (EMG) tail component."""
    if amp <= 1e-9 or lam <= 1e-9:
        return np.zeros_like(x)

    delta = x - mu if side == 'right' else mu - x
    arg_exp = lam / 2 * (lam * sigma ** 2 - 2 * delta)
    arg_erfc = (lam * sigma ** 2 - delta) / (np.sqrt(2) * sigma)

    arg_exp = np.clip(arg_exp, -700, 700)

    tail = amp * lam / 2 * np.exp(arg_exp) * erfc(arg_erfc)

    if truncate:
        if side == 'left':
            tail[x < mu - del_ph] = 0
        else:
            tail[x > mu + del_ph] = 0

    return tail


def asymmetric_lsf(x, mu, params):
    """LSF with a Gaussian core and two exponential tails, with optional truncation."""
    p = params
    core = p['amp_core'].value * gaussian(x, 1.0, mu, p['sigma_core'].value)

    truncate = 'delph_left' in p
    delph_left = p['delph_left'].value if truncate else np.inf
    delph_right = p['delph_right'].value if truncate else np.inf

    left_tail = _tail_component(x, mu, p['sigma_core'].value, p['lam_left'].value, p['amp_left'].value,
                                side='left', truncate=truncate, del_ph=delph_left)
    right_tail = _tail_component(x, mu, p['sigma_core'].value, p['lam_right'].value, p['amp_right'].value,
                                 side='right', truncate=truncate, del_ph=delph_right)
    return core + left_tail + right_tail


def global_asymmetric_model(x_phu, const, params):
    """Full model using the asymmetric LSF."""
    mu_n0, m1, m2 = params['mu_n0'].value, params['m1'].value, params['m2'].value
    A0, sigma_group, ngroup = params['A0'].value, params['sigma_group'].value, params['ngroup'].value

    n0, E_gamma = const['n0'], const['E_gamma']
    y_model = np.zeros_like(x_phu)
    energy_ref = n0 * E_gamma
    n_range = range(const['n0'] - 40, const['n0'] + 41)

    for n in n_range:
        A_n = A0 * np.exp(-(n - ngroup) ** 2 / (2 * sigma_group ** 2))
        delta_E = (energy_ref * (n / n0)) - energy_ref
        mu_n = mu_n0 + m1 * delta_E + m2 * delta_E ** 2
        y_model += A_n * asymmetric_lsf(x_phu, mu_n, params)
    return y_model


def plot_asymmetric_fit_results(results):
    """
    Generates plots of the fit, residuals, and LSF components for the asymmetric model,
    matching the style and spacing of the two-Gaussian plots.
    """
    num_elements = len(results)
    truncate_flag = results.get('O', results.get('Al', {})).get('truncate_tails', False)
    model_name = "Asymmetric Tails Model (Truncated)" if truncate_flag else "Asymmetric Tails Model (Full)"

    fig = plt.figure(figsize=(8 * num_elements, 10), dpi=100)
    gs_main = gridspec.GridSpec(1, num_elements, figure=fig, wspace=0.3)
    fig.suptitle(f'Fit Results for {model_name}', fontsize=16, weight='bold')

    for i, (element, res) in enumerate(results.items()):
        # Create a 2-row grid for this element's column, adding space between the top/bottom sections
        gs_col = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_main[i], height_ratios=[4, 2.5], hspace=0.35)

        # Create a nested grid in the top cell for fit + residuals with hspace=0
        gs_fit_res = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_col[0], height_ratios=[3, 1], hspace=0)

        # Add the subplots to the correct gridspec cells
        ax_fit = fig.add_subplot(gs_fit_res[0])
        ax_res = fig.add_subplot(gs_fit_res[1], sharex=ax_fit)
        ax_lsf = fig.add_subplot(gs_col[1])

        fit_result, const = res['result'], res['const']
        x, y, y_err, red_chi_sq = res['x_data'], res['y_data'], res['y_err'], res['red_chi_sq']

        # Panel 1: Data and Fit
        fit_curve = global_asymmetric_model(x, const, fit_result.params)
        ax_fit.step(x, y, where='mid', label='Data', color='k', alpha=0.7)
        ax_fit.plot(x, fit_curve, 'r-', label=f'Fit ($\\chi^2_\\nu$={red_chi_sq:.3f})', lw=1.5)
        ax_fit.set_title(f'{element} Data', weight='bold')
        ax_fit.set_ylabel('Counts')
        ax_fit.legend()
        ax_fit.grid(True, linestyle=':')
        plt.setp(ax_fit.get_xticklabels(), visible=False)

        # Panel 2: Standardized Residuals
        residuals = (y - fit_curve) / y_err
        ax_res.step(x, residuals, where='mid', color='gray')
        ax_res.axhline(0, color='r', linestyle='--')
        ax_res.set_xlabel('Pulse Height (PHU)')
        ax_res.set_ylabel('Residuals (σ)')
        ax_res.set_ylim(-5, 5)
        ax_res.grid(True, linestyle=':')

        # Panel 3: Derived Line Shape Function
        p = fit_result.params
        ph_rel = np.linspace(-15, 15, 1000)
        en_rel = ph_rel / p['m1'].value

        total_lsf = asymmetric_lsf(ph_rel, 0, p)
        core_comp = p['amp_core'].value * gaussian(ph_rel, 1.0, 0, p['sigma_core'].value)

        truncate = 'delph_left' in p
        delph_l = p['delph_left'].value if truncate else np.inf
        delph_r = p['delph_right'].value if truncate else np.inf

        left_comp = _tail_component(ph_rel, 0, p['sigma_core'].value, p['lam_left'].value, p['amp_left'].value, 'left',
                                    truncate, delph_l)
        right_comp = _tail_component(ph_rel, 0, p['sigma_core'].value, p['lam_right'].value, p['amp_right'].value,
                                     'right', truncate, delph_r)

        fwhm_ev = (p['sigma_core'].value / p['m1'].value) * 2.355

        ax_lsf.plot(en_rel, total_lsf, 'r-', label='Total LSF', lw=2)
        ax_lsf.fill_between(en_rel, total_lsf, color='red', alpha=0.1)
        ax_lsf.plot(en_rel, core_comp, 'g--', label=f'Core (FWHM={fwhm_ev:.3f} eV)')
        ax_lsf.plot(en_rel, left_comp, 'b:', label=f'Left Tail (λ={p["lam_left"].value:.2f})')
        ax_lsf.plot(en_rel, right_comp, 'c:', label=f'Right Tail (λ={p["lam_right"].value:.2f})')
        ax_lsf.set_title('Derived Line Shape Function')
        ax_lsf.set_xlabel('Relative Energy (eV)')
        ax_lsf.set_ylabel('Normalized Amplitude')
        ax_lsf.legend()
        ax_lsf.grid(True, linestyle=':')
        ax_lsf.set_xlim(-5, 5)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    filename = f"{model_name.replace(' ', '_')}_fit_plots.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Plot saved to '{filename}'")


def perform_asymmetric_fit(files, truncate_tails=True):
    """
    Performs a fit with the asymmetric model.
    If truncate_tails is True, adds delph_left and delph_right as fit parameters.
    """
    model_type = "Truncated Tails" if truncate_tails else "Full Exponential Tails"
    print("\n" + "=" * 60)
    print(f">>> ASYMMETRIC MODEL FIT ({model_type}) <<<")
    print("=" * 60)
    results = {}
    for element, filepath in files.items():
        if not os.path.exists(filepath):
            continue
        print(f"\n--- Fitting {element} Data ---")
        df = pd.read_csv(filepath)
        x_data, y_data = df['LaserBins'].dropna().values, df['LaserCounts'].dropna().values
        y_err = np.sqrt(np.maximum(y_data, 1))
        const = get_calib_constants(element)

        params = Parameters()
        # Add core parameters
        params.add('mu_n0', value=const['mu_n0_guess'])
        params.add('m1', value=const['m1_guess'])
        params.add('m2', value=const['m2_guess'], max=0)
        params.add('sigma_core', value=0.6, min=0.1, max=1)
        params.add('amp_left', value=0.1, min=0, max=0.5)
        params.add('amp_right', value=0.1, min=0, max=0.5)
        params.add('lam_left', value=1.0, min=0.2, max=50)
        params.add('lam_right', value=1.0, min=0.2, max=50)
        params.add('amp_core', value=0.8, min=0, max=1.0, expr='1 - amp_left - amp_right')
        params.add('A0', value=17 if element == 'O' else 43, min=10, max=60)
        params.add('sigma_group', value=40 if element == 'O' else 60, min=15)
        ngroup = 185 if element == 'O' else 455
        params.add('ngroup', value=ngroup, min=ngroup-10, max=ngroup+10)

        if truncate_tails:
            params.add('delph_left', value=10.0, min=0.1)
            params.add('delph_right', value=10.0, min=0.1)

        print("Step 1: Finding best-fit with Nelder-Mead (using C-statistic)...")
        minimizer_cstat = Minimizer(neg_log_likelihood, params,
                                    fcn_args=(x_data, y_data, const, global_asymmetric_model))
        result_cstat = minimizer_cstat.minimize(method='nelder')
        print("\n--- Best-Fit Parameters (from C-stat) ---");
        report_fit(result_cstat)


        print("\nStep 2: Estimating initial uncertainties...")
        def residual(p): return (y_data - global_asymmetric_model(x_data, const, p)) / y_err
        minimizer_leastsq = Minimizer(residual, result_cstat.params)
        result_leastsq = minimizer_leastsq.minimize(method='leastsq')
        # print("\nStep 3: Calculating 1-sigma confidence intervals...")
        # ci = conf_interval(minimizer_leastsq, result_leastsq, sigmas=[1], trace=False)
        #
        # # --- UNIVERSAL WORKAROUND for capturing report_ci text ---
        # f_buffer_ci = io.StringIO()
        # with redirect_stdout(f_buffer_ci):
        #     report_ci(ci)
        # ci_report_str = f_buffer_ci.getvalue()
        # # ----------------------------------------------------------
        #
        # print("\n--- Final Results ---")
        # print(ci_report_str)
        ci_report_str =''

        dof = len(x_data) - result_cstat.nvarys
        chi_sq = np.sum(((global_asymmetric_model(x_data, const, result_cstat.params) - y_data) / y_err) ** 2)
        red_chi_sq = chi_sq / dof
        save_fit_report(element, result_cstat, result_leastsq, ci_report_str, red_chi_sq, "Two_Tails")

        print(f"\nGoodness of Fit (from C-stat params): χ²/ν = {red_chi_sq:.3f}")

        results[element] = {'result': result_cstat, 'const': const, 'x_data': x_data, 'y_data': y_data,
                            'y_err': y_err, 'red_chi_sq': red_chi_sq, 'truncate_tails': truncate_tails}

    plot_asymmetric_fit_results(results)
    return f"Asymmetric ({model_type}) model fit complete."


# =============================================================================
# MAIN EXECUTION BLOCK
# =============================================================================
if __name__ == "__main__":
    files = {
        'O': 'TES21_Pulses_20240112_201431_fitRegionOK.csv',
        'Al': 'TES21_Pulses_20240112_201431_fitRegionAlK.csv'
    }

    # --- Choose which analysis to run ---
    perform_two_gaussian_fit(files)
    # perform_asymmetric_fit(files, truncate_tails=True)

    print("\nAnalysis finished.")
    plt.show()