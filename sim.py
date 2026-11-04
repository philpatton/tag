
from copy import deepcopy
import argparse
import pickle
import os

from jax import devices
from jax import random
from numpyro.handlers import substitute
from numpyro.infer import NUTS, init_to_median, Predictive
from scipy.special import expit
import arviz as az
import numpy as np
import yaml

from tagfail.data_prep import numpyro_data
from tagfail.sim_data import load_config, simulate
from tagfail.models import tag_hmm
from tagfail.mcmc import run_stage, MCMC_SETTINGS
from tagfail.utils import first_nonzero

RANDOM_SEED = 1871
MONTHS_PER_YEAR = 12

MCMC_SETTINGS = {
    'num_warmup': 500,
    'num_samples': 1000,
    'batch_size': 1000,
}

def main(scenario, stage, start=None, reps=None):

    print('=' * 60)
    print('Simulation study:')
    lab = 'Simulation based calibration'
    print(f'\t{lab}')
    print('=' * 60)

    print(f'Stage: {stage}')
    for device in devices():
        print(f"Device: {device.device_kind}")
        
    # create the kernel 
    nuts_kernel = NUTS(tag_hmm, init_strategy=init_to_median)

    # load the scenario directory
    scenario_dir = f'out_sim/scenario-{scenario}'

    # load the prior configuration
    config_path = f'configs/sbc.yml'
    with open(config_path, "r") as f:
        prior_config = yaml.load(f, Loader=yaml.FullLoader)

    # number of chains
    chain_dict = {'0': 4, '1': 2, '2': 2, '3': 3}
    MCMC_SETTINGS['num_chains'] = chain_dict[stage]

    if start is None:
        start = 0
        reps = 2

    print(f'\nStarting first of {reps} replicates...\n')

    upper_bound = start + reps * 2
    rep = 0

    # iterate over the replicates
    for trial in range(start, upper_bound):

        print(f'\nTrial: {trial}\n')
 
        # simulate data 
        data = sim_numpyro(prior_config, trial)

        # run mcmc and save
        trace = run_stage(stage, nuts_kernel, data, prior_config, debug=False, 
                          **MCMC_SETTINGS)

        divergence_count = trace.sample_stats.diverging.values.sum()
        print(f"\nTotal divergent transitions: {divergence_count}")

        if divergence_count > 0:
            print(f'Trial had divergences, discarding.')
            continue

        else:
            # rep
            trial_dir =f'{scenario_dir}/rep-{str(trial).zfill(4)}/'
            os.makedirs(trial_dir, exist_ok=True)

            # save 
            data_path = f'{trial_dir}/data.pkl'
            with open(data_path, 'wb') as f:
                pickle.dump(data, f)

            trace_path = f'{trial_dir}/trace.nc'
            trace.to_netcdf(trace_path)    

            rep += 1

        if rep == reps:
            break

        print('Sampling complete.')

    print(f'\nSimulation complete.\n')

def load_config(scenario):

    defaults = default_dict()
    config = deepcopy(defaults)

    # high_capture_prob = 0.4
    # low_capture_prob = 0.1

    # # default to a high capture prob
    # config['p'] = high_capture_prob

    # # low p
    # if scenario == 2:
    #     config['p'] = low_capture_prob

    return config

def default_dict():

    d = { 

        # probabilities and parameters 
        'logit_gamma': 3.4,     # monthly tag survival rate
        'logit_rho': 2.8,       # probability of hearing an alive signal
        'logit_r': -0.58,       # probability of recovering a tag 
        'mu_s': 4.6,            # average monthly survival 
        'sigma_s': 0.48,        # year-to-year variation in monthly survival
        # 'logit_theta':  2.0,  # probability of hearing a dead signal
        # 'stay_prob': 0.9,     # annual probability of staying 
        'p': 0.4                # probability of recapture 
    }

    return d

def load_config_sbc(prior_cfg: dict, replicate: int = 0) -> dict:

    rng = np.random.default_rng(RANDOM_SEED + replicate)

    mu_logit_gamma = prior_cfg['mu_logit_gamma']
    sigma_logit_gamma = prior_cfg['sigma_logit_gamma']

    mu_logit_rho = prior_cfg['mu_logit_rho']
    sigma_logit_rho = prior_cfg['sigma_logit_rho']

    mu_logit_theta = prior_cfg['mu_logit_theta']
    sigma_logit_theta = prior_cfg['sigma_logit_theta']

    mu_logit_r = prior_cfg['mu_logit_r']
    sigma_logit_r = prior_cfg['sigma_logit_r']

    mu_logit_s = prior_cfg['mu_logit_s']
    sigma_logit_s = prior_cfg['sigma_logit_s']

    config = dict(
        logit_gamma = rng.normal(mu_logit_gamma, sigma_logit_gamma),
        logit_rho = rng.normal(mu_logit_rho, sigma_logit_rho),
        logit_theta = rng.normal(mu_logit_theta, sigma_logit_theta),
        logit_r = rng.normal(mu_logit_r, sigma_logit_r),
        logit_s = rng.normal(mu_logit_s, sigma_logit_s),
        p = prior_cfg['p'],
        tags_replaced = prior_cfg['tags_replaced']
    )

    return config

def sim_numpyro(prior_config, replicate=0):

    # fix the parameters in the model to the true values
    config = load_config_sbc(prior_config, replicate)

    fixed_model = substitute(tag_hmm, data=config)

    # simulate the fixed data for Predictive based on the config
    fixed_data = simulate_fixed_data(config, replicate)

    # simulate the observed data and true states
    key = random.PRNGKey(RANDOM_SEED + replicate)
    predictions = Predictive(
        model=fixed_model, num_samples=1
    )(key, fixed_data, prior_config, predict=True)
    
    # extract the predicted states
    y = predictions["y"][0]
    x = predictions["x"][0]

    # replace the data and update with true values
    sim_data = deepcopy(fixed_data)
    sim_data['y'] = y
    sim_data['x'] = x
    sim_data.update(config)

    return sim_data

def simulate_fixed_data(config, rep):
    """Simulated the fixed data for the tag model.
    
    The tag model includes several "fixed" pieces of data: the number of 
    occasions (T), the number animals tagged (N), and the occasions of tag 
    replacement or addition (addition). It makes sense to simulate both N and
    addition, for realism. As such, we need to simulate a capture process and
    a birth/death process for the animals.

    Parameters
    ----------
    config : dict
        Dictionary containing simulation settings, e.g., the average annual
        survival (mu_s), and inter-annual variation in survival (sigma_s).
    rep : int
        Integer indicating which replicate this is

    Returns
    -------
    dict 
        Dictionary of arrays and ints containing the fixed data. 
    
    """

    # shouldn't alter the config within sim_numpyro
    # TODO: find a better way to do this
    config = deepcopy(config)

    # set the settings for the fixed data simulation
    config['year_count'] = 16 
    config['super_size'] = 500
    config['T'] = config['year_count'] * MONTHS_PER_YEAR
    config['initial_pi'] = (1 / (config['T'] - 1)) * 10
    gamma = expit(config['logit_gamma'])
    config['effort_prob'] = 0.9
    config['year'] = np.repeat(range(config['year_count']), MONTHS_PER_YEAR)

    # simulate additions
    captures = sim_captures(config, rep)
    adds = infer_adds(captures)

    # zero-ing out captures has the effect that there are no replaced tags
    if not config['tags_replaced']:
        captures = np.zeros_like(captures)

    # simulate replacements
    replace = np.zeros_like(adds)
    tag_state = sim_tag_state(adds, captures, gamma, rep)
    replace_idx = infer_replacements(tag_state)
    replace[replace_idx] = 1

    # full matrix
    addition = adds + replace
    addition = addition.T

    # simulate effort 
    effort = sim_effort(config, rep)

    data = dict(
        y=addition,
        effort=effort,
        addition=addition,
        age=np.zeros_like(addition),
        year=config['year'],
        year_count=config['year_count'],
        fox_count=addition.shape[1]
    )

    return data

def sim_captures(cfg, rep):
    """Simulate captures according to a Jolly-Seber model."""

    # simulate JS alive/dead states
    z = sim_js(cfg, rep)

    # animals can only be captured during the trapping month (once a year)
    p = np.insert(np.zeros(MONTHS_PER_YEAR - 1), 0, cfg['p'])
    p = np.tile(p, cfg['year_count'])

    # simulate potential captures, i.e., a bunch of coin flips
    rng = np.random.default_rng(RANDOM_SEED + rep)
    potential_captures = rng.binomial(1, p, size=(cfg['super_size'], cfg['T']))

    # only alive animals can actually be captured
    captures = potential_captures * z

    # filter to animals who weren't captured
    was_captured = captures.sum(axis=1) > 0
    z = z[was_captured]
    captures = captures[was_captured]

    return captures

def sim_js(cfg, rep=0):
    """Simulation code ported from Kery and Schaub (2012), Chapter 10"""

    # unpack the simulation settings
    seed = RANDOM_SEED + rep
    T = cfg['T']
    N = cfg['super_size']
    # mu_s = cfg['mu_s']
    # sigma_s = cfg['sigma_s']
    initial_pi = cfg['initial_pi']
    year_count = cfg['year_count']

    logit_s = cfg['logit_s']
    phi = expit(logit_s)

    # set up the random number generator
    rng = np.random.default_rng(seed)

    # simulate entry into the population
    pi_rest = (1 - initial_pi) / (T - 1)
    pi = np.concatenate([[initial_pi], np.full(T - 1, pi_rest)])

    # which occasion did the animal enter in?
    entry_matrix = rng.multinomial(n=1, pvals=pi, size=N)

    # simulate monthly survival probability for each year
    # raw_s = rng.normal(size=year_count)
    # s_month = expit(mu_s + sigma_s*raw_s)

    # # allocated to each year's estimate to the month 
    # interval_idx = np.repeat(range(year_count), MONTHS_PER_YEAR)
    # phi = s_month[interval_idx]

    possible_states = ['yet to enter', 'alive', 'dead']
    state_count = len(possible_states)

    # start everyone in not yet entered
    z = np.zeros((N, T + 1), int)

    for i in range(N):
        for t in range(T):

            tpm = np.array([
                [1 - entry_matrix[i, t], entry_matrix[i, t],          0],
                [                     0,                phi,    1 - phi],
                [                     0,                  0,          1]
            ])

            tp = tpm[z[i, t]]
            z[i, t + 1] = rng.choice(range(state_count), p=tp)

    # drop the dummy occasion
    z = z[:, 1:]

    # convert to binary
    z = np.where(z == 1, 1, 0)

    return z

def sim_tag_state(adds, captures, gamma, rep):
    """Simulate tag additions, failures, and replacements."""

    rng = np.random.default_rng(RANDOM_SEED + rep)

    # include a dummy occasion
    N, T = captures.shape
    tag_state = np.zeros((N, T + 1), int)

    # markov chain for the tags w/ 3 states: pre-tag, tag working, tag broken 
    for i in range(N):
        for t in range(T):

            # transition probability matrix for the tags
            tpm = np.array([
                [1 - adds[i, t],     adds[i, t],                  0], # pre-tag
                [             0,          gamma,          1 - gamma], # tag working
                [             0, captures[i, t], 1 - captures[i, t]], # tag broken
            ])

            # mini check
            row_sums = tpm.sum(axis=1)
            assert np.all(np.isclose(row_sums, 1))

            # transition to the next state 
            tag_state[i, t + 1] = rng.choice(range(3), p=tpm[tag_state[i, t]]) 

    # drop the dummy occasion
    return tag_state[:, 1:]

def infer_replacements(x):
    """Infer replacements by seeing when the tag state switched from 2 to 1."""

    mask = (x[:, :-1] == 2) & (x[:, 1:] == 1)
    rows, cols = np.nonzero(mask)
    cols = cols + 1  # index of the first 1 in each switch

    return rows, cols

def infer_adds(captures):
    """Infer additions by getting each animal's first capture occasion."""
    
    N, T = captures.shape
    first_tag = first_nonzero(captures, axis=1)

    # convert to a sparse matrix where 1 indicates the animals add occasion
    add = np.zeros((N, T), int)
    for i in range(N):
        add[i, first_tag[i]] = 1

    return add

def sim_effort(cfg, rep):
    """Simulate coin flips indicating whether there was effort."""

    rng = np.random.default_rng(RANDOM_SEED + rep)
    return rng.binomial(1, cfg['effort_prob'], size=cfg['T'])

if __name__ == '__main__':
    
    # grab the stage from the command line
    parser = argparse.ArgumentParser(description='Run MCMC for simulated data')
    parser.add_argument('scenario',
                        help='Which scenario are we running?') 
    parser.add_argument("--stage", '-s', type=str, required=True, choices=['w', '1', '2', '3', '0'], 
                        help='Stage w runs just the warmup.')    
    parser.add_argument('--start', type=int)
    parser.add_argument('--reps', type=int)
    args = parser.parse_args()

    main(args.scenario, args.stage, args.start, args.reps)