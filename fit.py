
# import numpyro
# numpyro.set_host_device_count(4)

import argparse
import os
import pickle

from numpyro.infer import NUTS, init_to_median
from jax import devices
import yaml

from tagfail.data_prep import numpyro_data
from tagfail.mcmc import run_stage, run_warmup
from tagfail.models import tag_hmm, tag_binomial

RUN_NAME = 'FINAL'

MCMC_SETTINGS = {
    'num_warmup': 500,
    'num_samples': 1000,
    'batch_size': 1000,
}

WARMUP_STAGE_SAMPLES = 120

def get_model(binomial):
    if binomial:
        return tag_binomial
    else:
        return tag_hmm

def main(island, stage, debug, binomial):

    print('=' * 60)
    lab_dict = {'sri': 'Santa Rosa', 'smi': 'San Miguel', 'sci': 'Santa Cruz'}
    print(f'Estimating parameters for {lab_dict[island]}')
    print('=' * 60)

    # name this run 
    d_flag = '_d_' if debug else ''
    b_flag = '_bin' if binomial else ''
    run = f'{d_flag}{island.upper()}_{RUN_NAME}{b_flag}'

    print(f'Run: {run}')
    print(f'Stage: {stage}')

    for device in devices():
        print(f"Device: {device.device_kind}")
    
    # create the output dir
    output_dir = f'out_mcmc/{run}'
    os.makedirs(output_dir, exist_ok=True)

    # load the prior configuration
    config_path = f'configs/{island}{b_flag}.yml'
    with open(config_path, "r") as f:
        prior_config = yaml.load(f, Loader=yaml.FullLoader)

    # load in the data 
    data = numpyro_data(island=island.upper(), binomial=binomial)

    # save the data dictionary
    data_path = f'{output_dir}/data.pkl'
    with open(data_path, 'wb') as f:
        pickle.dump(data, f)

    # init_to_median seems to be the most effective and sensible
    current_model = get_model(binomial=binomial)
    nuts_kernel = NUTS(current_model, init_strategy=init_to_median)

    # just run a few warmup samples and save. helpful for adjusting hyper params 
    if stage == 'w':
        run_warmup(nuts_kernel, data, output_dir, 
                   num_warmup=WARMUP_STAGE_SAMPLES)
        return None

    # set the number of chains depending on the stage
    chain_dict = {'0': 4, '1': 2, '2': 2, '3': 3}
    MCMC_SETTINGS['num_chains'] = chain_dict[stage]
         
    # split RNG key so the two runs are independent
    print('\nSampling the posterior...\n')

    # run mcmc and save
    trace = run_stage(stage, nuts_kernel, data, prior_config, debug=False, 
                      **MCMC_SETTINGS)

    trace.to_netcdf(f'{output_dir}/trace.nc')

    print('Done!')

    return None

if __name__ == '__main__':

    # grab the stage from the command line
    parser = argparse.ArgumentParser(description='Run MCMC')
    parser.add_argument('island', type=str, choices=['smi', 'sri', 'sci'],
                        help='Which island are we running?')
    parser.add_argument("--stage", '-s', type=str, required=True, choices=['w', '1', '2', '0'], 
                        help='Stage w runs just the warmup.')    
    parser.add_argument("--debug", '-d', default=False, action="store_true",
                        help="Run just a few iterations") 
    parser.add_argument("--binomial", '-b', default=False, action="store_true",
                        help="Fit the binomial model") 
    args = parser.parse_args()

    main(args.island, args.stage, args.debug, args.binomial)
