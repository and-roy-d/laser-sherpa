import os
import numpy as np
import pandas as pd
import matplotlib

# matplotlib.use('Agg')  # headless backend
import matplotlib.pyplot as plt
plt.rcParams['font.size'] =12
from matplotlib import gridspec
from scipy.special import erfc
import time

from sherpa.data import Data1DInt
from sherpa.models.model import ArithmeticModel
from sherpa.models.parameter import Parameter
from sherpa.stats import Cash, CStat
from sherpa.fit import Fit
from sherpa.optmethods import LevMar, NelderMead

# ---------------------------------------------------------------------
# CONSTANTS AND UTILITIES
# ---------------------------------------------------------------------
E_GAMMA = 3.0672

from sherpa.stats import Stat


class CashWithPrior(Stat):
    """A custom statistic that adds a Gaussian prior penalty to Cash."""

    def __init__(self, name='cashwithprior', priors=None):
        self.priors = priors if priors is not None else {}
        super(CashWithPrior, self).__init__(name)

    def calc_stat(self, data, model, staterror=None, syserror=None, weight=None):
        # Calculate the base Cash statistic
        # Sherpa's internal cash function requires integers
        stat_val, _ = Cash.calc_stat(self, data, model)

        # Add penalty for each parameter with a prior
        for par_name, prior_info in self.priors.items():
            param = get_par_by_name(model, par_name)
            prior_mean = prior_info['mean']
            prior_std = prior_info['std']

            penalty = ((param.val - prior_mean) / prior_std) ** 2
            stat_val += penalty

        return stat_val, np.zeros_like(data.y)  # Second return value is for grouping, not used here



def gaussian(x, amp, mu, sigma):
    if sigma <= 0: return np.full_like(x, np.inf)
    return amp * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))


def _tail_component(x, mu, sigma, lam, amp, side, truncate=False, del_ph=np.inf):
    """One-sided EMG tail component with optional truncation."""
    if amp <= 1e-9 or lam <= 1e-9: return np.zeros_like(x)

    scaled_amp = amp / (2 * lam)
    if side == 'left':
        arg = (sigma ** 2 / (2 * lam ** 2)) - (x - mu) / lam
        erfc_arg = (sigma / lam) + (x - mu) / (np.sqrt(2) * sigma)
    else:
        arg = (sigma ** 2 / (2 * lam ** 2)) + (mu - x) / lam
        erfc_arg = (sigma / lam) + (mu - x) / (np.sqrt(2) * sigma)
    arg = np.clip(arg, -700, 700)
    tail = scaled_amp * np.exp(arg) * erfc(erfc_arg)

    if truncate:
        if side == 'left':
            tail[x < mu - del_ph] = 0
        else:
            tail[x > mu + del_ph] = 0
    return tail


def get_calib_constants(element):
    """Returns key constants and initial guesses."""
    if element == 'O':
        return {'n0': 171, 'E_gamma': E_GAMMA, 'mu_n0_guess': 534.877, 'm1_guess': 0.9672, 'm2_guess': -9.1e-05,
                'ngroup_guess': 179}
    elif element == 'Al':
        return {'n0': 485, 'E_gamma': E_GAMMA, 'mu_n0_guess': 1383.203, 'm1_guess': 0.80083, 'm2_guess': -7.87e-05,
                'ngroup_guess': 454}
    raise ValueError("Element must be 'O' or 'Al'")


# ---------------------------------------------------------------------
# MODEL CLASSES
# ---------------------------------------------------------------------
class SingleGaussianComb(ArithmeticModel):
    """A comb of peaks where each has a SINGLE Gaussian LSF."""
    def __init__(self, name='singlegauss', n0=171, E_gamma=E_GAMMA):
        pars = [
            Parameter(name, 'n0', n0, frozen=True), Parameter(name, 'E_gamma', E_gamma, frozen=True),
            Parameter(name, 'mu_n0', 534.9), Parameter(name, 'm1', 0.96),
            Parameter(name, 'm2', -9e-5), Parameter(name, 'sigma_core', 0.5, min=0.1),
            Parameter(name, 'A0', 20.0, min=0), Parameter(name, 'sigma_group', 40.0, min=1),
            Parameter(name, 'ngroup', 185.0),
        ]
        super().__init__(name, pars)
    def calc(self, pars, x, *args, **kwargs):
        (n0, E_gamma, mu_n0, m1, m2, sigma_core, A0, sigma_group, ngroup) = pars
        x = np.asarray(x); n = np.arange(n0 - 40, n0 + 41)
        A_n = A0 * np.exp(-((n - ngroup) ** 2) / (2 * sigma_group ** 2))
        delta_E = (n * E_gamma) - (n0 * E_gamma)
        mu_n = mu_n0 + m1 * delta_E + m2 * delta_E ** 2
        core = np.exp(-((x[None, :] - mu_n[:, None]) ** 2) / (2 * sigma_core ** 2))
        return np.sum(A_n[:, None] * core, axis=0)


class TwoGaussianComb(ArithmeticModel):
    def __init__(self, name='twogauss', n0=171, E_gamma=E_GAMMA, free_amps=False):
        self.free_amps = free_amps
        self.n0 = n0
        self.n_range = np.arange(n0 - 40, n0 + 41)  # define range of peaks

        pars = [
            Parameter(name, 'n0', n0, frozen=True),
            Parameter(name, 'E_gamma', E_gamma, frozen=True),
            Parameter(name, 'mu_n0', 534.9),
            Parameter(name, 'm1', 0.96),
            Parameter(name, 'm2', -9e-5),
            Parameter(name, 'sigma_core', 0.5, min=0.1),
            Parameter(name, 'f', 0.1),
            Parameter(name, 'w', 3, min=1),
        ]

        if free_amps:
            # individual amplitude parameters for each n
            for idx, n in enumerate(self.n_range):
                pars.append(Parameter(name, f"A_{n}", 1.0, min=0))
        else:
            # envelope parameters
            pars.extend([
                Parameter(name, 'A0', 20.0, min=0),
                Parameter(name, 'sigma_group', 40.0, min=1),
                Parameter(name, 'ngroup', 185.0),
            ])

        super().__init__(name, pars)

    def calc(self, pars, x, *args, **kwargs):
        (n0, E_gamma, mu_n0, m1, m2, sigma_core, f, w, *rest) = pars
        x = np.asarray(x)
        n = self.n_range

        delta_E = (n * E_gamma) - (n0 * E_gamma)
        mu_n = mu_n0 + m1 * delta_E + m2 * delta_E ** 2
        core = np.exp(-((x[None, :] - mu_n[:, None]) ** 2) / (2 * sigma_core ** 2))
        shoulder = np.exp(-((x[None, :] - mu_n[:, None]) ** 2) / (2 * (w * sigma_core) ** 2))

        if self.free_amps:
            A_n = np.array(rest)  # each amplitude corresponds to a line
        else:
            (A0, sigma_group, ngroup) = rest
            A_n = A0 * np.exp(-((n - ngroup) ** 2) / (2 * sigma_group ** 2))

        return np.sum(A_n[:, None] * (core + f * shoulder), axis=0)


class AsymmetricComb(ArithmeticModel):
    def __init__(self, name='asymm', n0=171, E_gamma=E_GAMMA, truncate_tails=False):  # CORRECTED ARGUMENT NAME
        self.truncate = truncate_tails  # Use the correct variable
        pars = [
            Parameter(name, 'n0', n0, frozen=True), Parameter(name, 'E_gamma', E_gamma, frozen=True),
            Parameter(name, 'mu_n0', 534.9), Parameter(name, 'm1', 0.96),
            Parameter(name, 'm2', -9e-5), Parameter(name, 'sigma_core', 0.5, min=0.1),
            Parameter(name, 'amp_left', 0.1, min=0.01, max=0.5), Parameter(name, 'amp_right', 0.1, min=0.01, max=0.5),
            Parameter(name, 'lam_left', 1.0, ), Parameter(name, 'lam_right', 1.0, ),
            Parameter(name, 'A0', 20.0, min=0), Parameter(name, 'sigma_group', 40.0, min=1),
            Parameter(name, 'ngroup', 185.0),
        ]
        if self.truncate:
            pars.append(Parameter(name, 'delph_left', 1, min=0.1))
            pars.append(Parameter(name, 'delph_right', 1, min=0.1))
        super().__init__(name, pars)

    def calc(self, pars, x, *args, **kwargs):
        if self.truncate:
            (n0, E_gamma, mu_n0, m1, m2, sigma_core, amp_l, amp_r, lam_l, lam_r, A0, sigma_group, ngroup, dph_l,
             dph_r) = pars
        else:
            (n0, E_gamma, mu_n0, m1, m2, sigma_core, amp_l, amp_r, lam_l, lam_r, A0, sigma_group, ngroup) = pars
            dph_l, dph_r = np.inf, np.inf

        amp_c = 1.0 - amp_l - amp_r
        x = np.asarray(x);
        n = np.arange(n0 - 40, n0 + 41)
        A_n = A0 * np.exp(-((n - ngroup) ** 2) / (2 * sigma_group ** 2))
        delta_E = (n * E_gamma) - (n0 * E_gamma)
        mu_arr = mu_n0 + m1 * delta_E + m2 * delta_E ** 2
        y = np.zeros_like(x)
        for i, mu in enumerate(mu_arr):
            c = amp_c * gaussian(x, 1.0, mu, sigma_core)
            l = _tail_component(x, mu, sigma_core, lam_l, amp_l, 'left', self.truncate, dph_l)
            r = _tail_component(x, mu, sigma_core, lam_r, amp_r, 'right', self.truncate, dph_r)
            y += A_n[i] * (c + l + r)
        return y


# ---------------------------------------------------------------------
# PARAMETER SETUP AND ANALYSIS FUNCTIONS
# ---------------------------------------------------------------------
def get_par_by_name(model, name):
    for par in model.pars:
        if par.name == name:
            return par
    raise KeyError(f"Parameter '{name}' not found in model")


def set_model_parameters(model, element, data_max):
    """Sets stable initial values and bounds for a given model and element."""
    consts = get_calib_constants(element)

    # --- Set shared parameters and bounds that apply to ALL models ---
    mu_n0 = get_par_by_name(model, 'mu_n0')
    mu_n0.val = consts['mu_n0_guess']
    mu_n0.min = consts['mu_n0_guess'] - 5
    mu_n0.max = consts['mu_n0_guess'] + 5

    m1 = get_par_by_name(model, 'm1')
    m1.val = consts['m1_guess']
    m1.min = consts['m1_guess'] * 0.95
    m1.max = consts['m1_guess'] * 1.05

    m2 = get_par_by_name(model, 'm2')
    m2.val = consts['m2_guess']
    m2.min = consts['m2_guess'] * 1.2  # Bounds are flipped for negative numbers
    m2.max = consts['m2_guess'] * 0.8

    # get_par_by_name(model, 'A0').val = data_max*0.75
    # get_par_by_name(model, 'A0').min = 1.0

    # ngroup = get_par_by_name(model, 'ngroup')
    # ngroup.val = consts['ngroup_guess']
    #
    # ngroup.min = consts['ngroup_guess'] - 10
    # ngroup.max = consts['ngroup_guess'] + 10
    # ngroup.freeze()

    # --- Set model-specific parameters ---
    if isinstance(model, SingleGaussianComb):
        get_par_by_name(model, 'sigma_core').val = 0.5
        get_par_by_name(model, 'sigma_group').val = 30 if element == 'O' else 70

    elif isinstance(model, TwoGaussianComb):
        get_par_by_name(model, 'sigma_core').val = 0.5
        f = get_par_by_name(model, 'f')
        f.val = 5e-2 if element == 'O' else 0.1
        f.min= 0 ; f.max=0.5
        w = get_par_by_name(model, 'w')
        w.val = 1.5 # if element == 'O' else 5.0
        w.min = 1.0; #w.max = 3
        # get_par_by_name(model, 'sigma_group').val = 30 if element == 'O' else 70

    elif isinstance(model, AsymmetricComb):
        get_par_by_name(model, 'sigma_core').val = 0.5
        get_par_by_name(model, 'amp_left').val = 0.1
        get_par_by_name(model, 'amp_right').val = 0.1
        get_par_by_name(model, 'lam_left').val = 1
        get_par_by_name(model, 'lam_right').val = 1
        get_par_by_name(model, 'sigma_group').val = 30 if element == 'O' else 70

def save_sherpa_report(element, result, red_chi_sq_model_var, model_name):
    """Saves the standard sherpa fit report to a text file."""
    filename = f"Sherpa_{model_name.replace(' ', '_')}_{element}_fit_report.txt"
    with open(filename, 'w') as f:
        f.write("="*60 + "\n")
        f.write(f"FIT REPORT for {model_name} Model\n")
        f.write(f"Element: {element}\n")
        f.write(f"Report generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*60 + "\n\n")

        f.write("--- Goodness of Fit ---\n")
        f.write(f"Reduced Fit Statistic (Cstat/dof): {result.rstat:.4f}\n")
        f.write(f"Reduced Chi-Squared (χ²/ν, model variance): {red_chi_sq_model_var:.4f}\n\n")

        f.write("--- Full Sherpa Fit Report ---\n")
        f.write(str(result))

    print(f"Fit report for {element} saved to '{filename}'")


def plot_and_fit(files, model_label, model_class, output_prefix, **kwargs):
    """Main function to drive the fitting and plotting for a given model."""
    nelems = len(files)

    # --- Use a nested GridSpec for custom vertical spacing ---
    fig = plt.figure(figsize=(8 * nelems, 10))
    # Main 2-row grid. hspace here creates the gap between residuals and LSF.
    gs_main = gridspec.GridSpec(2, nelems, height_ratios=[4, 3], hspace=0.4)

    for i, (element, path) in enumerate(files.items()):
        # Create the nested grid in the top row for fit + residuals with hspace=0
        gs_nested = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_main[0, i],
                                                     height_ratios=[3, 1], hspace=0)

        ax_fit = fig.add_subplot(gs_nested[0])
        ax_res = fig.add_subplot(gs_nested[1], sharex=ax_fit)
        ax_lsf = fig.add_subplot(gs_main[1, i])  # LSF plot uses the main grid's bottom row
        # ---------------------------------------------------------------------

        # --- Data Loading and Fitting ---
        df = pd.read_csv(path)
        x = df['LaserBins'].dropna().values
        y = df['LaserCounts'].dropna().values
        bin_width = np.mean(np.diff(x))
        stat_err = np.sqrt(np.maximum(y, 1))

        yerr = stat_err
        data = Data1DInt(element, x - bin_width / 2, x + bin_width / 2, y, staterror=yerr)

        consts = get_calib_constants(element)
        # Pass the kwargs to the model constructor for the truncate_tails flag
        model = model_class(f"{element}_{model_label}", n0=consts['n0'], E_gamma=consts['E_gamma'], **kwargs)

        set_model_parameters(model, element, np.max(y))
        # if model_label == 'Two-Gaussian':
        #     # priors = {'w': {'mean': 3.0, 'std': 2.0}}
        #     # stat = CashWithPrior(priors=priors)
        #     # print("Fitting with Cash statistic + Prior on 'w'")
        #
        # else:
        #     stat = CStat()
        #     print("Fitting with standard Cash statistic")

        fit = Fit(data, model, stat=CStat(), method=LevMar())
        result = fit.fit()

        print(f"\n=== {element} ({model_label}) Fit Results ===")
        print(result.format())

        if result.covar is not None:
            par_errors = np.sqrt(np.diag(result.covar))
            errors = dict(zip(result.parnames, par_errors))
        else:
            print(f"Warning: Could not estimate covariance for {element}. Errors will be zero.")
            errors = {pname: 0 for pname in result.parnames}

        model_y = model(data.x)

        # 1. Use the statistic from the fit result (Cstat/dof)
        reduced_fit_stat = result.rstat
        print(f"Reduced Fit Statistic (Cstat/dof): {reduced_fit_stat:.4f}")

        # 2. Calculate Chi-Squared using MODEL variance, not data variance
        resid = data.y - model_y
        chi2_model_var = np.sum(resid ** 2 / np.maximum(model_y, 1e-9))
        red_chi2_model_var = chi2_model_var / result.dof
        print(f"Goodness of Fit (χ²/ν, model variance): {red_chi2_model_var:.3f}")

        # --- Call the save function with the new values ---
        save_sherpa_report(element, result, red_chi2_model_var, model_label)

        # --- Plotting (This part is unchanged) ---
        ax_fit.step(data.x, data.y, where='mid', label='Data', color='black')
        ax_fit.plot(data.x, model_y, 'r-', lw=1.5, label=f'Fit (C-stat/ν={reduced_fit_stat:.3f})')
        ax_fit.set_title(f"{element} ({model_label})", weight='bold')
        ax_fit.set_ylabel("Counts")
        ax_fit.legend()
        ax_fit.grid(True, linestyle=':')
        ax_fit.tick_params(labelbottom=False)  # Hide x-axis labels on top plot

        ax_res.step(data.x, resid / yerr, where='mid', color='gray')
        ax_res.axhline(0, color='r', ls='--')
        ax_res.set_xlabel("Pulse Height (PHU)")
        ax_res.set_ylabel(r"Residuals ($\sigma$)")
        ax_res.grid(True, linestyle=':')
        ax_res.set_ylim(-5, 5)

        ph = np.linspace(-15, 15, 1000)
        m1_par = get_par_by_name(model, 'm1')
        sig_par = get_par_by_name(model, 'sigma_core')
        m1_val, m1_err = m1_par.val, errors.get(m1_par.fullname, 0)
        sig_val, sig_err = sig_par.val, errors.get(sig_par.fullname, 0)
        en = ph / m1_val
        fwhm_ev = 2.355 * sig_val / m1_val
        fwhm_ev_err = fwhm_ev * np.sqrt(
            (sig_err / sig_val) ** 2 + (m1_err / m1_val) ** 2) if sig_val > 0 and m1_val > 0 else 0

        if model_label == 'Single-Gaussian':
            core = gaussian(ph, 1.0, 0, sig_val)
            ax_lsf.plot(en, core, 'r-', label=f'Total LSF (FWHM={fwhm_ev:.3f} ± {fwhm_ev_err:.3f} eV)')
            ax_lsf.fill_between(en, core, color='red', alpha=0.1)
        elif model_label == 'Two-Gaussian':
            f_par = get_par_by_name(model, 'f');
            w_par = get_par_by_name(model, 'w')
            f_val, f_err = f_par.val, errors.get(f_par.fullname, 0);
            w_val, w_err = w_par.val, errors.get(w_par.fullname, 0)
            core = gaussian(ph, 1.0, 0, sig_val);
            shoulder = f_val * gaussian(ph, 1.0, 0, w_val * sig_val);
            total = core + shoulder
            ax_lsf.plot(en, total, 'r-', label='Total LSF');
            ax_lsf.plot(en, core, 'g--', label=f'Core (FWHM={fwhm_ev:.3f} ± {fwhm_ev_err:.3f} eV)');
            ax_lsf.plot(en, shoulder, 'b:',
                        label=f'Shoulder (f={f_val:.3f} ± {f_err:.4f}, w={w_val:.1f} ± {w_err:.1f})')
        else:  # Asymmetric
            amp_l_par = get_par_by_name(model, 'amp_left');
            amp_r_par = get_par_by_name(model, 'amp_right');
            lam_l_par = get_par_by_name(model, 'lam_left');
            lam_r_par = get_par_by_name(model, 'lam_right')
            amp_l_val, amp_l_err = amp_l_par.val, errors.get(amp_l_par.fullname, 0);
            amp_r_val, amp_r_err = amp_r_par.val, errors.get(amp_r_par.fullname, 0)
            lam_l_val, lam_l_err = lam_l_par.val, errors.get(lam_l_par.fullname, 0);
            lam_r_val, lam_r_err = lam_r_par.val, errors.get(lam_r_par.fullname, 0)
            amp_c = 1.0 - amp_l_val - amp_r_val
            truncate = kwargs.get('truncate_tails', False)
            delph_l = get_par_by_name(model, 'delph_left').val if truncate else np.inf
            delph_r = get_par_by_name(model, 'delph_right').val if truncate else np.inf
            core = amp_c * gaussian(ph, 1.0, 0, sig_val);
            l = _tail_component(ph, 0, sig_val, lam_l_val, amp_l_val, 'left', truncate, delph_l);
            r = _tail_component(ph, 0, sig_val, lam_r_val, amp_r_val, 'right', truncate, delph_r)
            total = core + l + r
            ax_lsf.plot(en, total, 'r-', label='Total LSF');
            ax_lsf.plot(en, core, 'g--', label=f'Core (FWHM={fwhm_ev:.3f} ± {fwhm_ev_err:.3f} eV)');
            ax_lsf.plot(en, l, 'b:',
                        label=rf'Left Tail ($\lambda_L$={lam_l_val:.2f}±{lam_l_err:.2f}, amp={amp_l_val:.2f}±{amp_l_err:.2f})');
            ax_lsf.plot(en, r, 'c:',
                        label=rf'Right Tail ($\lambda_R$={lam_r_val:.2f}±{lam_r_err:.2f}, amp={amp_r_val:.2f}±{amp_r_err:.2f})')

        ax_lsf.set_title("Derived Line Shape Function");
        ax_lsf.set_xlabel("Relative Energy (eV)");
        ax_lsf.set_ylabel("Normalized Amplitude");
        ax_lsf.legend();
        ax_lsf.grid(True, linestyle=':');
        ax_lsf.set_xlim(-5, 5)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    # plt.savefig(f"{output_prefix}_combined.png", dpi=300)




# ---------------------------------------------------------------------
# EXECUTION
# ---------------------------------------------------------------------
if __name__ == "__main__":
    files = {
        'O': 'TES21_Pulses_20240112_201431_fitRegionOK.csv',
        'Al': 'TES21_Pulses_20240112_201431_fitRegionAlK.csv'
    }
    # plot_and_fit(files, 'Single-Gaussian', SingleGaussianComb, 'Sherpa_Single_Gaussian')
    plot_and_fit(files, 'Two-Gaussian', TwoGaussianComb, 'Sherpa_Two-Gaussian', free_amps = True)
    # plot_and_fit(files, 'Asymmetric-Tails', AsymmetricComb, 'Sherpa_Asymmetric-Tails', truncate_tails=True)
    plt.show()
    print("Done.")