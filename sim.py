
# multiple processes on the same GPU
import os
os.environ["NCCL_MULTI_RANK_GPU_ENABLE"] = "1"

from copy import deepcopy
import argparse
import pickle

from jax import devices
from jax import random
from numpyro.handlers import substitute
from numpyro.infer import NUTS, init_to_median, Predictive
from scipy.special import expit
import arviz as az
import numpy as np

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

def sim_numpyro(scenario, replicate=0):


    # load in the data
    # fox_data = numpyro_data('SRI')

    # even though it's not used, need to include y
    config = load_config(scenario)
    fixed_data = simulate_fixed_data(config, replicate)

    # load in the true parameter values
    # config = load_config(scenario)

    # # # simulate annual monthly survival probabilities 
    # rng = np.random.default_rng(RANDOM_SEED + replicate)
    # # config['raw_s'] = rng.normal(size=data['year_count'])

    # if scenario == 'sbc':
    #     p = rng.beta(2, 2)
    # else:
    #     p = config['p']

    # # recapture probabilities 
    # p = np.insert(np.zeros(MONTHS_PER_YEAR - 1), 0, p)
    # p = np.tile(p, data['year_count'])

    # # replace the additions with probabilities 
    # T = len(data['year'])
    # N = data['fox_count']
    # addition = np.broadcast_to(p, (N, T))
    # data['addition'] = addition.T

    # under SBC, simulate data from the prior
    if scenario == 'sbc':
        model = tag_hmm

    # otherwise, use fixed values from the config
    else:
        model = substitute(tag_hmm, data=config)

    # simulate the observed data and true states
    key = random.PRNGKey(RANDOM_SEED + replicate)
    predictions = Predictive(
        model=model, num_samples=1
    )(key, fixed_data, predict=True)
    
    # extract the data and predicted states
    y = predictions["y"][0]
    x = predictions["x"][0]

    # replace the addition matrix
    # addition = get_additions(x, fox_count=N, time_count=T)

    # if scenario == 'sbc':
    #     predictions['x'] = x
    #     predictions['y'] = y
    #     predictions['addition'] = data['addition']
    #     predictions['effort'] = data['effort']
    #     predictions['age'] = data['age']
    #     predictions['year'] = data['year']
    #     predictions['year_count'] = data['year_count']
    #     predictions['fox_count'] = data['fox_count']
    #     return predictions

    # replace the data and update with true values
    sim_data = deepcopy(fixed_data)
    sim_data['y'] = y
    sim_data['x'] = x
    # sim_data['addition'] = data[]
    # sim_data.update(config)

    return sim_data

def simulate_fixed_data(config, rep):
    
    config = deepcopy(config)

    config['p'] = 0.4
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
    config['fox_count'] = captures.shape[0]

    # simulate replacements
    replace = np.zeros_like(adds)
    tag_state = sim_tag_state(adds, captures, gamma, rep)
    replace_idx = infer_replacements(tag_state)
    replace[replace_idx] = 1

    # full matrix
    addition = adds + replace
    addition = addition.T

    #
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

    z = sim_js(cfg, rep)

    p = np.insert(np.zeros(MONTHS_PER_YEAR - 1), 0, cfg['p'])
    p = np.tile(p, cfg['year_count'])

    rng = np.random.default_rng(RANDOM_SEED + rep)
    potential_captures = rng.binomial(1, p, size=(cfg['super_size'], cfg['T']))

    captures = potential_captures * z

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
    mu_s = cfg['mu_s']
    sigma_s = cfg['sigma_s']
    initial_pi = cfg['initial_pi']
    year_count = cfg['year_count']

    # increment T to get a dummy occasion
    # T = T + 1
    interval_count = T - 1

    # set up the random number generator
    rng = np.random.default_rng(seed)

    # simulate entry into the population
    pi_rest = (1 - initial_pi) / interval_count
    pi = np.concatenate([[initial_pi], np.full(interval_count, pi_rest)])

    # which occasion did the animal enter in?
    entry_matrix = rng.multinomial(n=1, pvals=pi, size=N)
    entry_occasion = entry_matrix.nonzero()[1]

    # zero if the animal has not yet entered and one after it enters
    entry_trajectory = np.maximum.accumulate(entry_matrix, axis=1)

    # simulate monthly survival probability
    raw_s = rng.normal(size=year_count)
    s_month = expit(mu_s + sigma_s*raw_s)

    # align it with the interval 
    interval_idx = np.repeat(range(year_count), MONTHS_PER_YEAR)[1:]
    phi = s_month[interval_idx]

    # flip coins for survival between occasions
    survival_draws = rng.binomial(
        1, phi, (N, interval_count)
    )

    # add column such that survival between t and t+1 implies alive at t+1
    survival_draws = np.column_stack([np.ones(N), survival_draws])

    # ensure that the animal survives until it enters
    is_yet_to_enter = np.arange(T) <= entry_occasion[:, None]
    survival_draws[is_yet_to_enter] = 1

    # once the survival_draws flips to zero the remaining row stays 0
    survival_trajectory = np.cumprod(survival_draws, axis=1)

    # animal has entered AND is still alive
    z = entry_trajectory * survival_trajectory

    # save the raw_s
    # cfg['raw_s'] = raw_s

    return z.astype(int)#, cfg

def sim_tag_state(adds, captures, gamma, rep):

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

    mask = (x[:, :-1] == 2) & (x[:, 1:] == 1)
    rows, cols = np.nonzero(mask)
    cols = cols + 1  # index of the first 1 in each switch

    return rows, cols

def infer_adds(captures):

    N, T = captures.shape

    first_tag = first_nonzero(captures, axis=1)

    add = np.zeros((N, T), int)
    for i in range(N):
        add[i, first_tag[i]] = 1

    return add

def sim_effort(cfg, rep):
    rng = np.random.default_rng(RANDOM_SEED + rep)
    return rng.binomial(1, cfg['effort_prob'], size=cfg['T'])

# def get_additions(x, fox_count, time_count):

#     # flipping from zero to one represents an add
#     first_addition = first_nonzero(x, axis=0)

#     # put a one at every occasion with an add
#     addition = np.zeros((fox_count, time_count), int)
#     for i in range(fox_count):
#         addition[i, first_addition[i]] = 1

#     # get the indices for those who had their collar replaced
#     replacement_idx = infer_replacements(x.T)

#     addition[replacement_idx] = 1
#     return addition.T

def infer_replacements(x):

    mask = (x[:, :-1] == 2) & (x[:, 1:] == 1)
    rows, cols = np.nonzero(mask)
    cols = cols + 1  # index of the first 1 in each switch

    return rows, cols

def main(scenario, stage, start=None, end=None):

    print('=' * 60)
    # lab_dict = {'sri': 'Santa Rosa', 'smi': 'San Miguel', 'sci': 'Santa Cruz'}
    print('Simulation study:')
    lab = 'Simulation based calibration' if scenario == 'sbc' else f'Scenario: {scenario}'
    print(f'\t{lab}')
    print('=' * 60)

    print(f'Stage: {stage}')
    for device in devices():
        print(f"Device: {device.device_kind}")
        
    # create the kernel 
    nuts_kernel = NUTS(tag_hmm, init_strategy=init_to_median)

    # load the scenario directory
    scenario_dir = f'out_sim/scenario-{scenario}'

    # number of chains
    chain_dict = {'0': 4, '1': 2, '2': 2}
    MCMC_SETTINGS['num_chains'] = chain_dict[stage]

    if start is None:
        start = 0
        end = 100

    # cfg = load_config(scenario)
    # cfg['year_count'] = 16
    # cfg['effort_prob'] = 1
    # cfg['N'] = 256
    # cfg['T'] = 16 * MONTHS_PER_YEAR
    # cfg['stay_prob_month'] = 1

    print(f'\nStarting first of {end - start} replicates...\n')

    # iterate over the replicates
    for replicate in range(start, end):

        print(f'\nReplicate: {replicate}\n')

        # make the directory for the replicate
        rep_dir =f'{scenario_dir}/rep-{str(replicate).zfill(3)}/'
        os.makedirs(rep_dir, exist_ok=True)

        # simulate data 
        data = sim_numpyro(scenario, replicate)
        # data = simulate(cfg, seed=RANDOM_SEED + replicate)

        # save 
        data_path = f'{rep_dir}/data.pkl'
        with open(data_path, 'wb') as f:
            pickle.dump(data, f)

        # run mcmc and save
        samples = run_stage(stage, nuts_kernel, data, rep_dir, debug=False, 
                            **MCMC_SETTINGS)

        def print_par(par):
            low, est, high = np.quantile(samples[par], [0.05, 0.5, 0.95])
            true = data[par]
            print(f'\t{par.ljust(11)}: {est:>5.2f} ({low:>5.2f}, {high:>5.2f}) [{true:>5.2f}]')

        print('Sampling complete.')
        print('\tparameter  :  est. (low  ,  high)  [truth]')
        for p in ['mu_s', 'sigma_s', 'logit_rho', 'logit_gamma', 'logit_r']:
            print_par(p)

    print(f'\nSimulation complete.\n')

if __name__ == '__main__':
    
    # grab the stage from the command line
    parser = argparse.ArgumentParser(description='Run MCMC for simulated data')
    parser.add_argument('scenario',
                        help='Which scenario are we running?') 
    parser.add_argument("--stage", '-s', type=str, required=True, choices=['w', '1', '2', '0'], 
                        help='Stage w runs just the warmup.')    
    parser.add_argument('--start', type=int)
    parser.add_argument('--end', type=int)
    args = parser.parse_args()

    main(args.scenario, args.stage, args.start, args.end)