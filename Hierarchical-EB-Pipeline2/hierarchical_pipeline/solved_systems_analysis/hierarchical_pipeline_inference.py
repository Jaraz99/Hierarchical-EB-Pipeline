#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import time
import multiprocessing as mp

import phoebe
from phoebe import u

import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

import numpy as np
import pandas as pd
import scipy

from tqdm import tqdm

# import scienceplots
import matplotlib as mpl

import matplotlib.pyplot as plt
# plt.style.use('science')



# In[2]:


# max number of processes to use for computing prediction light curves
MP_NPROCS = max(os.cpu_count() - 2, 2)

logger = phoebe.logger(clevel='CRITICAL')
SAMPLES_DIR = ''

SPOT_PROBABILITY_THRESHOLD = 0.45
SPOT_COMPONENT_PROBABILITY_THRESHOLD = 0.35 # whether spot should be on primary or secondary

print(MP_NPROCS)


# In[3]:


df_nuisanceParams = pd.read_csv(os.path.join(SAMPLES_DIR, 'nuisance.dat'), sep=r'\s+', header=None)
df_nuisanceParams.columns = "model_id name porb t0 teff_primary".split()
df_nuisanceParams


# In[4]:


df_predictions = pd.read_csv(os.path.join('predictions', 'pred_table_mu.csv'))
df_predictions.rename(columns={'fill': 'fillout_factor', 'inc': 'incl', 'teff': 'teffratio', 
                                'spotlong': 'spot_long', 'spotrel': 'spot_relteff', 'spotrad': 'spot_radius', 'sc_flag': 'spot_component'}, inplace=True)
df_predictions.rename(columns={'id': 'model_id'}, inplace=True)
df_predictions


# In[5]:


df_predictedSigmas = pd.read_csv(os.path.join('predictions', 'pred_table_sigma.csv'))
df_predictedSigmas.rename(columns={'fill': 'fillout_factor', 'inc': 'incl', 'teff': 'teffratio', 'spotlong': 'spot_long', 'spotrel': 'spot_relteff', 'spotrad': 'spot_radius'}, inplace=True)
df_predictedSigmas.rename(columns={'id': 'model_id'}, inplace=True)
df_predictedSigmas


# In[6]:


def rsn(row: pd.Series, sigma_row: pd.Series, param: str) -> str: # row sigma notation
    return f"${row[param]:.4f} \\pm {sigma_row[param]:.4f}$"

for i in range(len(df_predictions)):
    row = df_predictions.iloc[i]
    nuisanceMatches = df_nuisanceParams[df_nuisanceParams['model_id'] == row['model_id']]
    if len(nuisanceMatches) == 0:
        continue
    nuisanceRow = nuisanceMatches.iloc[0]
    sigmaRow = df_predictedSigmas[df_predictedSigmas['model_id'] == row['model_id']].iloc[0]
    print(f"{nuisanceRow['name']} & {rsn(row, sigmaRow, 'q')} & {rsn(row, sigmaRow, 'fillout_factor')} & {rsn(row, sigmaRow, 'incl')} & {rsn(row, sigmaRow, 'teffratio')} \\\\")



for i in range(len(df_predictions)):
    row = df_predictions.iloc[i]
    if row['sv_prob'] < SPOT_PROBABILITY_THRESHOLD:
        continue
    nuisanceMatches = df_nuisanceParams[df_nuisanceParams['model_id'] == row['model_id']]
    if len(nuisanceMatches) == 0:
        continue
    nuisanceRow = nuisanceMatches.iloc[0]
    sigmaRow = df_predictedSigmas[df_predictedSigmas['model_id'] == row['model_id']].iloc[0]
    print(f"{nuisanceRow['name']} & ${row['spot_component']:.0f}({row['sc_prob']:.4f})$ & {rsn(row, sigmaRow, 'spot_long')} & {rsn(row, sigmaRow, 'spot_radius')} & {rsn(row, sigmaRow, 'spot_relteff')} \\\\")





# In[8]:


SAMPLES_PATH = os.path.join(SAMPLES_DIR, "full-samples-btjd.dat")
# SAMPLES_PATH = os.path.join("samples", "raw-full-samples-btjd.dat")

samples_lcs = {}  # {ID: array of shape (n_points, 3)}

with open(SAMPLES_PATH, "r") as f:
    current_id = None
    current_data = []

    for line in f:
        line = line.strip()
        if line.startswith("M"):
            # Save previous sample
            if current_id and current_data:
                samples_lcs[current_id] = np.array(current_data, dtype=np.float32)
            current_id = line
            current_data = []
        else:
            if line:
                parts = line.split()
                if len(parts) == 3:
                    btjd = float(parts[0])
                    norm_flux = float(parts[1])
                    norm_ferr = float(parts[2])
                    current_data.append([btjd, norm_flux, norm_ferr])

    # Save the last sample
    if current_id and current_data:
        samples_lcs[current_id] = np.array(current_data, dtype=np.float32)




# In[9]:


# L3_PROBABILITY_THRESHOLD = 1 # ignoring l3 completely
from typing import Optional
PLOT = False
RERUN_MODELS = True
HYBRID_EBAI_WEIGHT = 0.90

MASTER_BUNDLE = phoebe.default_contact_binary()
MASTER_BUNDLE.flip_constraint('pot', solve_for='requiv@primary')
MASTER_BUNDLE.flip_constraint('fillout_factor', solve_for='pot')
MASTER_BUNDLE.flip_constraint('teffratio', solve_for='teff@secondary')
MASTER_BUNDLE.set_value_all(qualifier='atm', value='phoenix')
MASTER_BUNDLE.set_value_all(qualifier='irrad_frac_refl_bol', value=0.5)
MASTER_BUNDLE.add_dataset('mesh', compute_phases=[0, 0.25, 0.5, 0.75], columns=['teffs'])

def interp_residuals(b:phoebe.Bundle, model: np.ndarray) -> np.ndarray:
    phases = b.to_phases(b.get_value(qualifier='times', context='dataset', dataset='lcTess'))
    dataFluxes = b.get_value(qualifier='fluxes', context='dataset', dataset='lcTess')

    interp_fluxes = np.interp(phases, model[:,0], model[:,1])
    # return interp_fluxes - dataFluxes
    return dataFluxes - interp_fluxes

def sigma_residuals(b: phoebe.Bundle, up_sigma: np.ndarray, down_sigma: np.ndarray) -> np.ndarray:
    phases = b.to_phases(b.get_value(qualifier='times', context='dataset', dataset='lcTess'))
    dataFluxes = b.get_value(qualifier='fluxes', context='dataset', dataset='lcTess')
    min_binnedFluxes = []
    max_binnedFluxes = []
    prevPhase = -1
    for p in np.linspace(-0.49,0.51,101):
    #for p in up_sigma[:,0]:
        phaseFluxes = dataFluxes[(phases <= np.round(p,4)) & (phases > prevPhase)]
        min_binnedFluxes.append(np.min(phaseFluxes))
        max_binnedFluxes.append(np.max(phaseFluxes))
    min_binnedFluxes = np.array(min_binnedFluxes)
    max_binnedFluxes = np.array(max_binnedFluxes)

    # np.max(np.concat([[b - a], [c - a]]).T, axis=1)
    return np.concatenate([
        [up_sigma[:,0]],
        [np.max(np.concatenate([[min_binnedFluxes - up_sigma[:,1]], [max_binnedFluxes - down_sigma[:,1]]]).T, axis=1)],
        [np.min(np.concatenate([[min_binnedFluxes - up_sigma[:,1]], [max_binnedFluxes - down_sigma[:,1]]]).T, axis=1)],
    ]).T

def plot_sigma_model_residuals_figsize(b: phoebe.Bundle, figsize: tuple[float, float], model_prefix: str, save_path: str, rc_context: dict[str, any]) -> None:
    color_map = {
        'predicted_std_model': ('tab:green', 'limegreen'),
        'predicted_l3_model': ('tab:olive', 'yellowgreen'),
        'predicted_spot_model': ('tab:red', 'lightcoral'),
        'predicted_spot_l3_model': ('tab:brown', 'rosybrown'),
        'predicted_hybrid_std_model': ('tab:purple', 'plum'),
        'predicted_hybrid_l3_model': ('tab:cyan', 'paleturquoise'),
        'predicted_hybrid_spot_model': ('tab:pink', 'pink'),
        'predicted_hybrid_spot_l3_model': ('tab:gray', 'lightgray'),
    }
    meanColor, spreadColor = color_map.get(model_prefix, ('tab:green', 'limegreen'))

    with mpl.rc_context(rc_context):
        fig, axs = plt.subplots(2, 1,figsize=figsize)

        # dataset
        phases = b.to_phases(b.get_value(qualifier='times', context='dataset', dataset='lcTess'))
        fluxes = b.get_value(qualifier='fluxes', context='dataset', dataset='lcTess')

        # sampled model
        modelPhases = b.to_phases(b.get_value(qualifier='times', model=f"{model_prefix}_0", dataset='lcTess')) # only need 1, model 0 is guaranteed to exist

        # manually sampled
        rawPhaseFluxes = np.concatenate([[p.get_value()] for p in b.filter(model=f'{model_prefix}_*', qualifier='fluxes').to_list()]).T
        phaseFluxSigmas = []
        for pf in rawPhaseFluxes:
            median = np.median(pf)
            upSigma = np.std(pf[pf >= median])
            downSigma = np.std(pf[pf <= median])
            phaseFluxSigmas.append([median - downSigma, np.median(pf), median + upSigma])
        sampledFluxes = np.array(phaseFluxSigmas)
        # print(len(sampledFluxes), sampledFluxes)
        # print(len(modelPhases), modelPhases)

        # sampledFluxes = b.get_value(qualifier='fluxes', model=model_prefix, dataset='lcTess')

        upSigma = np.array([modelPhases, sampledFluxes[:,2]]).T
        median = np.array([modelPhases, sampledFluxes[:,1]]).T
        downSigma = np.array([modelPhases, sampledFluxes[:,0]]).T

        upSigma = upSigma[upSigma[:,0].argsort()]
        median = median[median[:,0].argsort()]
        downSigma = downSigma[downSigma[:,0].argsort()]
        sigmaResiduals = sigma_residuals(b, upSigma, downSigma)

        axs[0].fill_between(np.sort(modelPhases), upSigma[:,1], downSigma[:,1], color=spreadColor)
        axs[0].errorbar(phases, fluxes, b.get_value(qualifier='sigmas', context='dataset', dataset='lcTess'), 
                        c='k', linestyle='none', marker='.', markersize=2)
        axs[0].plot(median[:,0], median[:,1], lw=3, marker='none', color=meanColor, zorder=1000)

        # medianResiduals = b.calculate_residuals(model=model_prefix, dataset='lcTess').value
        medianResiduals = interp_residuals(b, median)

        # sigmaResiduals = np.array([phases, interp_residuals(b, upSigma), interp_residuals(b, downSigma)]).T
        # orderedSigmaResiduals = sigmaResiduals[sigmaResiduals[:,0].argsort()]
        # axs[1].fill_between(orderedSigmaResiduals[:,0], orderedSigmaResiduals[:,1] - medianResiduals, medianResiduals - orderedSigmaResiduals[:,2], color=spreadColor)
        axs[1].fill_between(sigmaResiduals[:,0], sigmaResiduals[:,1], sigmaResiduals[:,2], color=spreadColor)
        axs[1].errorbar(phases, medianResiduals, b.get_value(qualifier='sigmas', context='dataset', dataset='lcTess'), marker='.', markersize=2, linestyle='none', c=meanColor)

        axs[0].tick_params(labelleft=False)
        axs[1].tick_params(labelleft=False)

        axs[0].tick_params(labelbottom=False)
        axs[1].set_xlabel(r"$\phi$")

        plt.tight_layout()

        if save_path: 
            fig.savefig(save_path)

        if not PLOT:
            plt.close(fig)

def plot_model_residuals_figsize(b: phoebe.Bundle, figsize: tuple[float, float], model: str, save_path: str, ylabel: bool, rc_context: dict[str, any]) -> None:
    color_map = {
        'ebai_model': 'tab:orange',
        'mean_std_model': 'tab:green',
        'mean_l3_model': 'tab:olive',
        'mean_spot_model': 'tab:red',
        'mean_spot_l3_model': 'tab:brown',
        'mean_hybrid_std_model': 'tab:purple',
        'mean_hybrid_l3_model': 'tab:cyan',
        'mean_hybrid_spot_model': 'tab:pink',
        'mean_hybrid_spot_l3_model': 'tab:gray',
        'true_model': 'tab:blue',
    }
    color = color_map.get(model, 'tab:orange')

    with mpl.rc_context(rc_context):
        fig, axs = plt.subplots(2, 1,figsize=figsize)

        # dataset
        phases = b.to_phases(b.get_value(qualifier='times', context='dataset', dataset='lcTess'))
        fluxes = b.get_value(qualifier='fluxes', context='dataset', dataset='lcTess')
        axs[0].errorbar(phases, fluxes, b.get_value(qualifier='sigmas', context='dataset', dataset='lcTess'), 
                        c='k', linestyle='none', marker='.', markersize=2)

        # sampled model
        forwardModel = np.array([b.to_phases(b.get_value(qualifier='times', model=model, dataset='lcTess')), b.get_value(qualifier='fluxes', model=model, dataset='lcTess')]).T
        forwardModel = forwardModel[forwardModel[:,0].argsort()]

        axs[0].plot(forwardModel[:,0], forwardModel[:,1], lw=4, marker='none', color=color, zorder=10)

        modelResiduals = b.calculate_residuals(model=model, dataset='lcTess').value
        axs[1].errorbar(phases, modelResiduals, b.get_value(qualifier='sigmas', context='dataset', dataset='lcTess'), marker='.', markersize=2, linestyle='none', c=color)

        if ylabel:
            axs[0].set_ylabel("Flux (Normalized)")
            axs[1].set_ylabel("Residuals")
        else:
            axs[0].tick_params(labelleft=False)
            axs[1].tick_params(labelleft=False)

        axs[0].tick_params(labelbottom=False)
        axs[1].set_xlabel(r"$\phi$")

        plt.tight_layout()

        if save_path: 
            fig.savefig(save_path)
            plt.close(fig)

def configure_bundle(b: phoebe.Bundle, params: pd.DataFrame, include_spot: bool, include_l3: bool, sigmas: Optional[pd.DataFrame] = None):
    addDist = sigmas is not None

    b.remove_distribution('compute_dist')
    b.set_value(qualifier='q', value=float(params['q']))
    b.set_value(qualifier='fillout_factor', value=float(params['fillout_factor']))
    b.set_value(qualifier='incl', component='binary', value=float(params['incl'])*u.degree)
    b.set_value(qualifier='teffratio', value=float(params['teffratio']))

    if include_spot:
        component = 'primary' if int(params['spot_component']) else 'secondary'
        b.add_spot(feature='model_spot', component=component, 
                                            relteff=float(params['spot_relteff']),
                                            colat=90*u.degree,
                                            long=float(params['spot_long']),
                                            radius=float(params['spot_radius']), overwrite=True)

    else:
        b.remove_features_all()

    # TODO: need to apply abs to get rid of negative values, but probably shouldn't happen
    b.set_value(qualifier='l3_frac', value=abs(float(params['l3'])) if include_l3 else 0)

    if addDist:
        distData = {
            'q': phoebe.gaussian(float(params['q']), float(sigmas['q'])),
            'fillout_factor': phoebe.gaussian(float(params['fillout_factor']), float(sigmas['fillout_factor'])),
            'incl@binary': phoebe.gaussian(float(params['incl']), float(sigmas['incl'])),
            'teffratio': phoebe.gaussian(float(params['teffratio']), float(sigmas['teffratio'])),
        }

        if include_spot:
            distData['relteff@model_spot'] = phoebe.gaussian(float(params['spot_relteff']), float(sigmas['spot_relteff']))
            distData['long@model_spot'] = phoebe.gaussian(float(params['spot_long']), float(sigmas['spot_long']))
            distData['radius@model_spot'] = phoebe.gaussian(float(params['spot_radius']), float(sigmas['spot_radius']))

        if include_l3:
            distData['l3_frac'] = phoebe.gaussian(float(params['l3']), float(sigmas['l3']))

        b.add_distribution(distData, distribution='compute_dist', overwrite_all=True)

def __set_bundle_params(b: phoebe.Bundle, param_sample: list[float]):
    b.set_value('q', context='component', value=param_sample[0])
    b.set_value('fillout_factor', context='component', value=param_sample[1])
    b.set_value('incl@binary', context='component', value=param_sample[2])
    b.set_value('teffratio', context='component', value=param_sample[3])
    if len(param_sample) > 5: # includes spot parameters
        b.set_value('relteff@model_spot', context='feature', value=param_sample[4])
        b.set_value('long@model_spot', context='feature', value=param_sample[5])
        b.set_value('radius@model_spot', context='feature', value=param_sample[6])
    if len(param_sample) == 5 or len(param_sample) == 8:
        b.set_value('l3_frac', dataset='lcTess', context='dataset', value=np.abs(param_sample[-1])) # last sample should be third light fraction

def _bundle_value(b: phoebe.Bundle, param: str, component: str = 'binary') -> float:
    # sliders to avoid ambiguity in bundle reference paths
    candidates = []
    try:
        candidates.append(b.get_value(param, component=component, context='orbit'))
    except Exception:
        pass
    try:
        candidates.append(b.get_value(param, component=component, context='compute_dist'))
    except Exception:
        pass
    try:
        candidates.append(b.get_value(param, component=component))
    except Exception:
        pass
    try:
        candidates.append(b.get_value(param))
    except Exception:
        pass
    try:
        candidates.append(b.get_value(param, qualifier=param))
    except Exception:
        pass

    for cand in candidates:
        if cand is None:
            continue
        if hasattr(cand, 'to'):
            try:
                return float(cand.to(u.degree).value)
            except Exception:
                pass
        try:
            return float(cand)
        except Exception:
            pass

    explicit_paths = [
        ('binary', 'orbit'),
        ('binary', 'compute_dist'),
        ('binary', 'component'),
        ('binary', 'dataset'),
    ]
    for comp, ctx in explicit_paths:
        try:
            cand = b.get_value(param, component=comp, context=ctx)
            if cand is None:
                continue
            if hasattr(cand, 'to'):
                return float(cand.to(u.degree).value)
            return float(cand)
        except Exception:
            pass

    # as a final fallback, inspect b.filter output for parameter candidates
    try:
        fld = b.filter(qualifier=param)
        if hasattr(fld, 'to_list'):
            for entry in fld.to_list():
                try:
                    val = entry.get_value()
                    if val is not None:
                        return float(val)
                except Exception:
                    pass
    except Exception:
        pass

    raise ValueError(f"No usable value found for parameter '{param}'")


def get_ebai_params_from_bundle(b: phoebe.Bundle) -> pd.Series:
    incl_val = _bundle_value(b, 'incl')

    return pd.Series({
        'q': _bundle_value(b, 'q'),
        'fillout_factor': _bundle_value(b, 'fillout_factor'),
        'incl': float(incl_val),
        'teffratio': _bundle_value(b, 'teffratio'),
    })

def build_hybrid_params(predicted_params, ebai_params: pd.Series, ebai_weight: float = HYBRID_EBAI_WEIGHT):
    hybrid = predicted_params.copy()
    shared_keys = ['q', 'fillout_factor', 'incl', 'teffratio']

    for key in shared_keys:
        hybrid[key] = ebai_weight * float(ebai_params[key]) + (1.0 - ebai_weight) * float(predicted_params[key])

    return hybrid

def run_hybrid_variant(
    b: phoebe.Bundle,
    predicted_params,
    sigmas_params,
    ebai_params: pd.Series,
    model_tag: str,
    include_spot: bool,
    include_l3: bool,
    sample_num: int = 100,
    ebai_weight: float = HYBRID_EBAI_WEIGHT
):
    hybrid_params = build_hybrid_params(
        predicted_params=predicted_params,
        ebai_params=ebai_params,
        ebai_weight=ebai_weight
    )

    configure_bundle(
        b,
        params=hybrid_params,
        include_spot=include_spot,
        include_l3=include_l3,
        sigmas=sigmas_params
    )

    run_sample_compute(
        b,
        model_prefix=f'predicted_hybrid_{model_tag}_model',
        sample_num=sample_num,
        sample_strategy='bayes'
    )

    b.run_compute(model=f'mean_hybrid_{model_tag}_model', overwrite=True)

# def __run_sample_compute(param_queue: mp.Queue, param_lock: mp.Lock, best_chi2: mp.Value, best_params: mp.Array, done_queue: mp.Queue):
#     queuePop = param_queue.get()
#     b: phoebe.Bundle = queuePop[0]
#     paramSample = queuePop[1:]
#     try:
#         __set_bundle_params(b, paramSample)
#         b.run_compute(model='sample_compute', overwrite=True)
#     except:
#         return

#     modelChi2 = b.calculate_chi2(model='sample_compute', dataset='lcTess')
#     with param_lock:
#         if modelChi2 < best_chi2.value:
#             best_chi2.value = modelChi2
#             for i in range(len(best_params)):
#                 best_params[i] = paramSample[i] if i < len(paramSample) else None

#     done_queue.put(True)

from skopt import Optimizer
from skopt.space import Real


def _build_bayes_space(predicted_params: pd.Series, sigmas_params: pd.Series, include_spot: bool, include_l3: bool):
    # Define continuous search ranges using predicted values +/- 4 sigma safety guard
    bounds = []
    q0 = float(predicted_params['q'])
    qsig = max(1e-3, float(sigmas_params['q']))
    bounds.append(Real(max(0.01, q0 - 4 * qsig), q0 + 4 * qsig, name='q'))

    fof0 = float(predicted_params['fillout_factor'])
    fof_sig = max(1e-3, float(sigmas_params['fillout_factor']))
    bounds.append(Real(max(0.0, fof0 - 4 * fof_sig), min(1.0, fof0 + 4 * fof_sig), name='fillout_factor'))

    incl0 = float(predicted_params['incl'])
    inc_sig = max(0.1, float(sigmas_params['incl']))
    bounds.append(Real(0.0, 90.0, name='incl'))

    teff0 = float(predicted_params['teffratio'])
    teff_sig = max(1e-3, float(sigmas_params['teffratio']))
    bounds.append(Real(max(0.01, teff0 - 4 * teff_sig), min(5.0, teff0 + 4 * teff_sig), name='teffratio'))

    if include_spot:
        # spot parameter bounds are usually limited
        bounds.extend([
            Real(0.5, 1.2, name='spot_relteff'),
            Real(0.0, 360.0, name='spot_long'),
            Real(0.5, 45.0, name='spot_radius'),
        ])

    if include_l3:
        driver = max(0.0, float(predicted_params.get('l3', 0.0)))
        bounds.append(Real(0.0, 1.0, name='l3'))

    return bounds


def _vector_to_param_sample(vector: list[float], include_spot: bool, include_l3: bool):
    params = [vector[0], vector[1], vector[2], vector[3]]
    idx = 4
    if include_spot:
        params.extend([vector[idx], vector[idx + 1], vector[idx + 2]])
        idx += 3
    if include_l3:
        # l3 is always last in this function
        params.append(vector[idx])
    return params


def run_sample_compute(b: phoebe.Bundle, model_prefix: str, sample_num=100, run=True, sample_strategy='bayes', random_state=42, max_attempts=200):
    if not run:
        return

    computeDist, _ = b.get_distribution_collection(distribution='compute_dist')
    bestParams: list[float] = []
    bestChi2: float = 1e15
    bestIdx: int = 0

    # infer whether we are using spot/l3 distributions by inspecting b or computeDist
    include_spot = 'relteff@model_spot' in computeDist.keys() if hasattr(computeDist, 'keys') else False
    include_l3 = 'l3_frac' in computeDist.keys() if hasattr(computeDist, 'keys') else False

    if sample_strategy == 'bayes':
        # Keep parameters from the base bundle in case needed to create ranges
        if not hasattr(b, 'params'):  # this is not always present
            predicted_params = {
                'q': _bundle_value(b, 'q'),
                'fillout_factor': _bundle_value(b, 'fillout_factor'),
                'incl': _bundle_value(b, 'incl'),
                'teffratio': _bundle_value(b, 'teffratio'),
                'spot_relteff': _bundle_value(b, 'relteff@model_spot') if include_spot else 1.0,
                'spot_long': _bundle_value(b, 'long@model_spot') if include_spot else 0.0,
                'spot_radius': _bundle_value(b, 'radius@model_spot') if include_spot else 1.0,
                'l3': _bundle_value(b, 'l3_frac') if include_l3 else 0.0,
            }
            predicted_params = pd.Series(predicted_params)
        else:
            predicted_params = b.params

        sigmas_params = pd.Series({
            'q': max(1e-3, _bundle_value(b, 'q') * 0.05),
            'fillout_factor': max(1e-3, _bundle_value(b, 'fillout_factor') * 0.1),
            'incl': max(0.1, _bundle_value(b, 'incl') * 0.05),
            'teffratio': max(1e-3, _bundle_value(b, 'teffratio') * 0.1),
            'spot_relteff': 0.05,
            'spot_long': 20.0,
            'spot_radius': 5.0,
            'l3': 0.05,
        })

        space = _build_bayes_space(predicted_params, sigmas_params, include_spot, include_l3)
        optimizer = Optimizer(space, random_state=random_state, base_estimator='GP', acq_func='EI')
        # Warm-up points
        n_warmup = min(10, max(2, sample_num // 10))
        for _ in range(n_warmup):
            opt_point = optimizer.ask()
            paramSample = _vector_to_param_sample(opt_point, include_spot, include_l3)
            try:
                __set_bundle_params(b, paramSample)
                b.run_compute(model=f"{model_prefix}_warmup", overwrite=True)
                modelChi2 = b.calculate_chi2(model=f"{model_prefix}_warmup", dataset='lcTess')
            except Exception as err:
                modelChi2 = 1e12
            optimizer.tell(opt_point, modelChi2)

    for i in tqdm(range(sample_num)):
        attempt = 0
        while True:
            try:
                if sample_strategy == 'bayes':
                    cpoint = optimizer.ask()
                    paramSample = _vector_to_param_sample(cpoint, include_spot, include_l3)
                else:
                    paramSample = computeDist.sample()

                __set_bundle_params(b, paramSample)
                b.run_compute(model=f"{model_prefix}_{i}", overwrite=True)
                modelChi2 = b.calculate_chi2(model=f"{model_prefix}_{i}", dataset='lcTess')

                if sample_strategy == 'bayes':
                    optimizer.tell(cpoint, modelChi2)

                if modelChi2 < bestChi2:
                    bestChi2 = modelChi2
                    bestParams = paramSample
                    bestIdx = i

                break

            except Exception as err:
                attempt += 1
                if sample_strategy == 'bayes' and 'cpoint' in locals():
                    optimizer.tell(cpoint, 1e12)
                if attempt >= max_attempts:
                    print(f"WARNING: [{model_prefix}] sample {i} failed {attempt} times ({type(err).__name__}: {err}); skipping this slot.")
                    break
                continue

    if bestParams:
        b.set_value(qualifier='comments', model=f'{model_prefix}_{bestIdx}', value='best')
        __set_bundle_params(b, bestParams)
    else:
        print(f"WARNING: [{model_prefix}] no valid samples found; keeping last bundle state.")

    # with mp.Pool(MP_NPROCS) as pool:
    #     computeDist, _ = b.get_distribution_collection(distribution='compute_dist')
        # paramSamples = [computeDist.sample() for _ in range(sample_num)]
        # pool.starmap()

    # ==========================================================
    # prev implementation
    # ==========================================================
    # os.makedirs("temp-compute", exist_ok=True)
    # model_fname = os.path.join("temp-compute", "result.model")
    # script_fname = os.path.join("temp-compute", "comp.py")

    # DIST_COMPUTE_KWARGS = dict(sample_num=100, sample_from='compute_dist')
    # b.export_compute(script_fname=script_fname, out_fname=model_fname, model=model, **DIST_COMPUTE_KWARGS)
    # !python temp-compute/comp.py
    # # !mpirun -np 14 python temp-compute/comp.py
    # b.import_model(model_fname)

    # os.remove(model_fname)
    # os.remove(script_fname)
    # os.removedirs("temp-compute")

def test_phoebe(mid: str, lc: np.ndarray, model_suffix: str, sample_num: int = 100):
    try:
        # figsize = (24, 27)
        # figsize = (27, 27)
        figsize = (12, 12)

        modelDirPath = os.path.join("predictions", f"Model_{model_suffix}")
        figsDirPath = os.path.join(modelDirPath, "figs")
        bundlesDirPath = os.path.join(modelDirPath, "bundles")
        bundlePath = os.path.join(bundlesDirPath, f"{mid}.json")

        os.makedirs(figsDirPath, exist_ok=True)
        os.makedirs(bundlesDirPath, exist_ok=True)

        predictedParams = df_predictions[df_predictions['model_id'] == mid].iloc[0]
        # l3Prob = float(predictedParams['l3_prob'])
        # spotProb = float(predictedParams['spot_prob'])
        model = 'mean_std_model' # third light should be automatically included

        # model = 'mean_std_model'
        # if spotProb > SPOT_PROBABILITY_THRESHOLD and l3Prob > L3_PROBABILITY_THRESHOLD:
        #     model = 'mean_spot_l3_model'
        # elif l3Prob > L3_PROBABILITY_THRESHOLD:
        #     model = 'mean_l3_model'
        # elif spotProb > SPOT_PROBABILITY_THRESHOLD:
        #     model = 'mean_spot_model'

        sigmasParams = df_predictedSigmas[df_predictedSigmas['model_id'] == mid].iloc[0]
        trueNuisance = df_nuisanceParams[df_nuisanceParams['model_id'] == mid].iloc[0]
        #trueParams = df_trueParams[df_trueParams['model_id'] == mid]

        b: phoebe.Bundle
        if os.path.exists(bundlePath) and not RERUN_MODELS:
            b = phoebe.load(bundlePath)
        else:
            # assemble base bundle
            b = MASTER_BUNDLE.copy()
            b.set_value(qualifier='period', component='binary', value=float(trueNuisance['porb']))
            b.set_value(qualifier='t0_supconj', value=float(trueNuisance['t0']))
            b.set_value(qualifier='teff', component='primary', value=float(trueNuisance['teff_primary']))
            b.add_dataset('lc', times=lc[:, 0], fluxes=lc[:, 1], sigmas=lc[:, 2], dataset='lcTess', 
                        pblum_mode='dataset-scaled', compute_phases=phoebe.linspace(0, 1, 101), l3_mode='fraction', passband='TESS:T')

            # true params
            phoebeModels = []

            #if not np.isnan(trueParams['q']).any():
            #    configure_bundle(b, trueParams, include_spot=not any(np.isnan(trueParams['spot_component'])), include_l3=not any(np.isnan(trueParams['l3'])))
            #    b.run_compute(model='true_model')
            #    phoebeModels.append('true_model')

            # ebai
            b.remove_features_all()
            b.set_value(qualifier='l3_frac', value=0)
            b.add_solver('estimator.ebai', ebai_method='knn', phase_bin=False, solver='est')

            # timing 
            start = time.time()
            b.run_solver(solver='est', solution='est_solution')
            end = time.time()
            with open(os.path.join(modelDirPath, 'ebai-times-seconds.dat'), 'a') as f:
                f.write(f"{mid}\t{(end - start)}\n")

            b.adopt_solution(solution='est_solution', adopt_parameters=['q', 'incl@binary', 'fillout_factor', 'teffratio'])
            b.run_compute(model='ebai_model')
            phoebeModels.append('ebai_model')

            ebaiParams = get_ebai_params_from_bundle(b)

            #este es in mancha
            configure_bundle(b, params=predictedParams, include_spot=False, include_l3=False, sigmas=sigmasParams)
            run_sample_compute(b, model_prefix='predicted_std_model', sample_num=sample_num, sample_strategy='bayes')
            b.run_compute(model='mean_std_model')

          # estas se pueden ir l3
          #  configure_bundle(b, params=predictedParams, include_spot=True, include_l3=True, sigmas=sigmasParams)
          #  run_sample_compute(b, model_prefix='predicted_spot_l3_model', sample_num=sample_num, sample_strategy='bayes')
          #  b.run_compute(model='mean_spot_l3_model')

            #estas se pueden ir l3
          #  configure_bundle(b, params=predictedParams, include_spot=False, include_l3=True, sigmas=sigmasParams)
          #  run_sample_compute(b, model_prefix='predicted_l3_model', sample_num=sample_num, sample_strategy='bayes')
          #  b.run_compute(model='mean_l3_model')

          #  configure_bundle(b, params=predictedParams, include_spot=True, include_l3=False, sigmas=sigmasParams)
          #  run_sample_compute(b, model_prefix='predicted_spot_model', sample_num=sample_num, sample_strategy='bayes')
          #  b.run_compute(model='mean_spot_model')

           # rn_hybrid_variant(
           #    b,
           #    predicted_params=predictedParams,
           #    sigmas_params=sigmasParams,
           #    ebai_params=ebaiParams,
           #    model_tag='std',
           #    include_spot=False,
           #    include_l3=False,
           #    sample_num=sample_num
           #)

            #run_hybrid_variant(
                #b,
                #predicted_params=predictedParams,
                #sigmas_params=sigmasParams,
               # ebai_params=ebaiParams,
              #  model_tag='spot_l3',
             #   include_spot=True,
            #    sample_num=sample_num
           # )

            #run_hybrid_variant(
           #     b,
           #     predicted_params=predictedParams,
           #     sigmas_params=sigmasParams,
           #     ebai_params=ebaiParams,
             #   model_tag='l3',
            #    include_spot=False,
            #    include_l3=True,
              #  sample_num=sample_num
            #)

          # run_hybrid_variant(
          #     b,
          #     predicted_params=predictedParams,
          #     sigmas_params=sigmasParams,
          #     ebai_params=ebaiParams,
          #     model_tag='spot',
          #     include_spot=True,
          #     include_l3=False,
          #     sample_num=sample_num
          # )

            # match model:
            #     case 'mean_spot_l3_model':
            #         configure_bundle(b, predictedParams, True, True, sigmasParams)
            #         run_sample_compute(b, model='predicted_spot_l3_model')
            #     case 'mean_l3_model':
            #         configure_bundle(b, predictedParams, False, True, sigmasParams)
            #         run_sample_compute(b, model='predicted_l3_model')
            #     case 'mean_spot_model':
            #         configure_bundle(b, predictedParams, True, False, sigmasParams)
            #         run_sample_compute(b, model='predicted_spot_model')
            # b.run_compute(model=model)

            b.save(bundlePath)

        mesh_rcParams = {
            'xtick.labelsize': 17,
            'ytick.labelsize': 17,
            'axes.labelsize': 20
        }
        for phase in [0, 0.25, 0.5, 0.75]:
            with mpl.rc_context(mesh_rcParams):
                b.plot(save=os.path.join(figsDirPath, f"{mid} - {model} - phase={phase}.pdf"), kind='mesh', fc='teffs', ec='face', model=model, phase=phase, fclim=(4500, 8000))

        lc_rcContext = {
            'axes.labelsize': 40,
            'xtick.labelsize': 32,
            'ytick.labelsize': 32,
        }

        plot_model_residuals_figsize(b, figsize=figsize, model='ebai_model', save_path=os.path.join(figsDirPath, f"{mid} - EBAI.pdf"), ylabel='true_model' not in b.models, rc_context=lc_rcContext)
        if 'true_model' in b.models:
            plot_model_residuals_figsize(b, figsize=figsize, model='true_model', save_path=os.path.join(figsDirPath, f"{mid} - True.pdf"), ylabel=True, rc_context=lc_rcContext)

        # for m in [m for m in b.models if m not in ['ebai_model', 'true_model', model] and 'mean' not in m]:
        #quitar los que ya no estan
        for m in [m for m in [
            'predicted_std_model',
          #  'predicted_spot_l3_model',
          #  'predicted_l3_model',
          #  'predicted_spot_model',
          # 'predicted_hybrid_std_model',
            #'predicted_hybrid_spot_l3_model',
            #'predicted_hybrid_l3_model',
          # 'predicted_hybrid_spot_model'
        ]]:
            plot_sigma_model_residuals_figsize(b, figsize=figsize, model_prefix=m, save_path=os.path.join(figsDirPath, f"{mid} - {m}.pdf"), rc_context=lc_rcContext)

        with open(os.path.join(modelDirPath, "model-scores.csv"), 'a') as f:
            for m in b.models:
                chi2 = b.calculate_chi2(model=m, dataset=b.filter(kind='lc').datasets)
                lambdaScore = chi2 / len(b.get_value(qualifier='times', dataset='lcTess', context='dataset'))
                f.write(f"{mid},{m},{chi2},{lambdaScore}\n")

        b.remove_models_all()

    except Exception as err:
        print(f"ERROR: [{mid}] {type(err).__name__}: {err}; skipping this model.")


# In[10]:


phoebe.progressbars_off()

# Use ALL samples (no splitting)
all_mids = list(samples_lcs.keys())
total_samples = len(all_mids)

print(f"Total samples: {total_samples}")
print()

mids_to_process = all_mids

# Detect existing bundles and continue from the next sample
model_suffix = 'Test'
bundlesDirPath = os.path.join("predictions", f"Model_{model_suffix}", "bundles")

if os.path.exists(bundlesDirPath):
    existing_bundles = {
        f[:-5] for f in os.listdir(bundlesDirPath) if f.endswith(".json")
    }
    print(f"Existing bundles detected: {len(existing_bundles)}")
else:
    existing_bundles = set()
    print("No existing bundles found. Starting from the beginning.")

# Find last processed sample
last_done_idx = -1
last_done_mid = None

for i, mid in enumerate(mids_to_process):
    if mid in existing_bundles:
        last_done_idx = i
        last_done_mid = mid

start_idx = last_done_idx + 1

if last_done_mid is not None:
    print(f"Last detected bundle: {last_done_mid} (index {last_done_idx})")
    if start_idx < len(mids_to_process):
        print(f"Resuming from sample: {mids_to_process[start_idx]} (index {start_idx})")
    else:
        print("All samples have already been processed.")
else:
    print("No bundles detected. Starting from the first sample.")

print()

if start_idx >= len(mids_to_process):
    print("No pending samples.")
else:
    for i, mid in enumerate(mids_to_process[start_idx:], start=start_idx):
        print(f"[{i+1}/{len(mids_to_process)}] Processing {mid}")
        test_phoebe(mid, samples_lcs[mid], model_suffix=model_suffix, sample_num=100)

