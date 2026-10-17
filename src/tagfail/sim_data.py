
from copy import deepcopy
import os
import multiprocessing
import pickle

from scipy.special import expit
from tqdm import trange
import numpy as np


MONTHS_PER_YEAR = 12

def default_dict():

    d = { # sample stats
        # 'N': 256,                          # total number of tagged animals 
        # 'months_per_year': 12,
        # 'year_count': 16,

        # probabilities and parameters 
        # 'effort_prob': 0.9,    # percent of months they went out 
        'logit_gamma': 3.4,         # monthly tag survival rate
        'logit_rho': 2.8,           # probability of hearing an alive signal
        'logit_theta': 2.0,         # probability of hearing a dead signal
        'logit_r': -0.58,             # probability of recovering a tag 
        # 'p': 0.4,              # annual probability of recapture
        # 'stay_prob': 0.9,      # annual probability of staying 
        # 'avg_add_count': 0.43, # average number of additional tags 
        'mu_s': 4.6,           # average monthly survival 
        'sigma_s': 0.48,        # year-to-year variation in monthly survival
    }

    # d['T'] = d['year_count'] * MONTHS_PER_YEAR # total number of occasions
    # d['stay_prob_month'] = d['stay_prob'] ** (1 / MONTHS_PER_YEAR)

    return d

def simulate(cfg, seed=0):

    rng = np.random.default_rng(seed)

    mu_logit_s_month = cfg['mu_logit_s_month']
    sigma_logit_s_month = cfg['sigma_logit_s_month']
    year_count = cfg['year_count']
    effort_prob = cfg['effort_prob']
    N = cfg['N']
    T = cfg['T']
    stay_prob_month = cfg['stay_prob_month']
    rho = cfg['rho']
    p = cfg['p']
    r = cfg['r']
    g = cfg['g']

    # simulate monthly survival probability
    s_month = expit(rng.normal(mu_logit_s_month, sigma_logit_s_month, size=year_count))

    # align it with the year 
    year_idx = np.repeat(range(year_count), MONTHS_PER_YEAR)
    phi = s_month[year_idx]

    # simulate effort
    effort = rng.choice([0, 1], size=T, replace=True, p=[1 - effort_prob, effort_prob])

    # simulate year that each individual was given a tag
    # TODO: assumes can't be tagged on the last year. is that fine? 
    first_tag_year = rng.choice(range(year_count), N)
    first_tag_month = first_tag_year * MONTHS_PER_YEAR

    # # simulate emigration potential 
    # emigrated = rng.uniform(size=(N, T)) > stay_prob_month

    # simulate potential additions
    pa = rng.binomial(1, p, size=(N, T))

    # ones up until  
    a = np.zeros((N, T), int)
    for i in range(N):
        a[i, first_tag_month[i]] = 1

    # storage for state and obs -- add a dummy for first pre-occasion
    x = np.zeros((N, T + 1), int)
    y = np.zeros_like(x)

    # emmission probability matrix
    epm = np.array([
        [      1,   0,   0],
        [1 - rho, rho,   0],
        [      1,   0,   0],
        [1 - rho,   0, rho],
        [      1,   0,   0],
    ])
    _, emission_count = epm.shape

    # slow, but easy
    for i in range(N):
        for t in range(T):

            # build the tpm for this guy
            tpm = np.array([
                [1 - a[i, t],          a[i, t],                       0,              0,                    0], # pre-tag
                [          0,         phi[t]*g,          phi[t]*(1 - g), (1 - phi[t])*g, (1 - phi[t])*(1 - g)], # alive working
                [          0,  pa[i, t]*phi[t],   (1 - pa[i, t])*phi[t],              0,           1 - phi[t]], # alive broken
                [          0,                0,                       0,          1 - r,                    r], # dead working
                [          0,                0,                       0,              0,                    1], # dead silent
            ])

            # ensure that we're good
            row_sums = tpm.sum(axis=1)
            assert np.all(np.isclose(row_sums, 1))

            # # simulate permanent emigration 
            # alive = x[i, t] == 2 or x[i, t] == 3
            # if alive and emigrated[i, t]:
            #     y[i, t:] = 0
            #     x[i, t:] = 5
            #     break

            # simulate observations for this state
            emission_probs = epm[x[i, t]]
            y[i, t] = rng.choice(range(emission_count),  p=emission_probs)

            # correct for effort
            y[i, t] = y[i, t] * effort[t]

            # simulate transition to next state 
            state_count, _ = tpm.shape
            transition_probs = tpm[x[i, t]]
            x[i, t + 1] = rng.choice(range(state_count), p=transition_probs)

    # remove dummy occasion
    x = x[:, 1:]
    y = y[:, 1:]

    # correct additions 
    alive_and_broken = x == 2
    adds = alive_and_broken * pa
    for i in range(N):
        adds[i, first_tag_month[i]] = 1

    age = np.zeros((T, N))

    return dict(x=x, y=y.T, effort=effort, addition=adds.T, age=age, 
                year=year_idx, year_count=year_count, fox_count=N)

def load_config(scenario):

    defaults = default_dict()
    config = deepcopy(defaults)

    no_emigration = 1
    low_recapture = 0.1

    # no emigration, low recapture
    if scenario == 1:
        config['stay_prob'] = no_emigration
        config['stay_prob_month'] = no_emigration
        config['p'] = low_recapture

    # low emigration, medium recapture
    if scenario == 2:
        config['p'] = low_recapture

    # no emigration, low recapture
    if scenario == 3:
        config['stay_prob'] = no_emigration
        config['stay_prob_month'] = no_emigration

    # low emigration, medium recapture
    if scenario == 4:
        pass

    return config

def simulate_scenario(scenario):

    print('\nSimulating data for scenario', scenario, '='*40)

    config = load_config(scenario)

    scenario_dir = f'out_sim/scenario-{scenario}/'
    os.makedirs(scenario_dir, exist_ok=True)

    replicate_count = 100
    for replicate in range(replicate_count):
        out = simulate(config, seed=1865 + replicate)

        rep_dir = f'{scenario_dir}/rep-{str(replicate).zfill(3)}/'
        os.makedirs(rep_dir, exist_ok=True)

        out_path = f'{rep_dir}/data.pkl'
        with open(out_path, 'wb') as f:
            pickle.dump(out, f)

    return None

def simulate_all():

    scenarios = list('1234')
    with multiprocessing.Pool(processes=6) as pool:
        _ = pool.map(simulate_scenario, scenarios)

    print('Done!')
    return None

if __name__ == '__main__':
    simulate_all()