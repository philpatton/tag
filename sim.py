
import argparse
import os
import pickle

from numpyro.infer import NUTS, init_to_median
import arviz as az

from tagfail.models import tag_hmm
from tagfail.mcmc import run_stage, MCMC_SETTINGS

REPLICATE_COUNT = 100

MCMC_SETTINGS = {
    'num_warmup': 500,
    'num_samples': 1000,
    'batch_size': 1000,
}

def main(scenario, stage):

    nuts_kernel = NUTS(tag_hmm, init_strategy=init_to_median)

    scenario_dir = f'out_sim/scenario-{scenario}'

    chain_dict = {'0': 4, '1': 2, '2': 2}
    MCMC_SETTINGS['num_chains'] = chain_dict[stage]

    for replicate in range(REPLICATE_COUNT):

        replicate = 0
        rep_dir =f'{scenario_dir}/rep-{str(replicate).zfill(3)}/'

        data_path = f'{rep_dir}/data.pkl'
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        
        run_stage(stage, nuts_kernel, data, rep_dir, debug=False, **MCMC_SETTINGS)

if __name__ == '__main__':
    
    # grab the stage from the command line
    parser = argparse.ArgumentParser(description='Run MCMC for simulated data')
    parser.add_argument('scenario', type=int, choices=[1, 2, 3, 4],
                        help='Which scenario are we running?') 
    parser.add_argument("--stage", '-s', type=str, required=True, choices=['w', '1', '2', '0'], 
                        help='Stage w runs just the warmup.')    
    args = parser.parse_args()

    main(args.scenario, args.stage)