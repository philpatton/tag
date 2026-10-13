import numpyro
numpyro.set_host_device_count(4)


## Imports


import argparse
import os
import pickle

from jax import random
from numpyro.infer import NUTS, MCMC, Predictive, init_to_median

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from tagfail.data_prep import numpyro_data
from tagfail.models import state_space

## Constants

RUN_NAME = 'TEST'

RANDOM_SEED = 1792
WARMUP_STAGE_SAMPLES = 120
MCMC_SETTINGS = {
    'num_warmup': 500,
    'num_samples': 500,
    'batch_size': 8,
}

# create a partial function with the structure parameters
def current_model(data, predict=False):
    return state_space(data, predict)

# create a partial function with the structure parameters
def current_model_pred(data, predict=True):
    return state_space(data, predict)

def main(island, stage, debug):

    print('=' * 60)
    lab_dict = {'sri': 'Santa Rosa', 'smi': 'San Miguel', 'sci': 'Santa Cruz'}
    print(f'Estimating parameters for {lab_dict[island]}')
    print('=' * 60)

    # load in the settings for the run
    config_path = f'configs/{island}.yml'
    with open(config_path, "r") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    # name this run 
    d_flag = '_d_' if debug else ''
    run = f'{d_flag}{island.upper()}_{RUN_NAME}'

    print(f'Run: {run}')
    print(f'Stage: {stage}')

    for device in jax.devices():
        print(f"Device: {device.device_kind}")
    
    # create the output dir
    output_dir = f'out_mcmc/{run}'
    os.makedirs(output_dir, exist_ok=True)

    # load in the data 
    data_dict = numpyro_data(island=cfg['island'])

    # save the data dictionary
    data_dict_path = f'{output_dir}/data.pkl'
    with open(data_dict_path, 'wb') as f:
        pickle.dump(data_dict, f)

    # init_to_median seems to be the most effective and sensible
    nuts_kernel = NUTS(current_model, init_strategy=init_to_median, target_accept_prob=0.95)

    # just run a few warmup samples and save. helpful for adjusting hyper params 
    if stage == 'w':
        run_warmup(nuts_kernel, data_dict, output_dir, num_warmup=WARMUP_STAGE_SAMPLES)
        return None

    # set the number of chains depending on the stage
    chain_dict = {'0': 4, '1': 2, '2': 2}
    MCMC_SETTINGS['num_chains'] = chain_dict[stage]
         
    # split RNG key so the two runs are independent
    print('\nSampling the posterior...\n')

    run_stage(stage=stage, kernel=nuts_kernel, data=data_dict, outdir=output_dir, 
              debug=debug, **MCMC_SETTINGS)

    print('Done!')

    return None

def run_stage(stage, kernel, data, outdir, debug, **kwargs):

    if debug:
        kwargs['num_warmup'] = 4
        kwargs['num_samples'] = 3

    stage0_path = f'{outdir}/trace.nc'
    stage1_path = f'{outdir}/chains_01.nc'
    stage2_path = f'{outdir}/chains_23.nc'

    path_dict = {'0': stage0_path, '1': stage1_path, '2': stage2_path}
    path = path_dict[stage]

    if os.path.exists(path):
        raise FileExistsError(f"{path} already exists; delete it to rerun.")

    mcmc = MCMC(kernel, num_warmup=kwargs['num_warmup'], 
                num_samples=kwargs['num_samples'], num_chains=kwargs['num_chains'])

    key = random.PRNGKey(RANDOM_SEED + int(stage))
    mcmc.run(key, data)

    # immediately save in case of memory failure later
    trace = az.from_numpyro(mcmc, log_likelihood=False)
    trace.to_netcdf(path)    

    # total number of divergences across all chains
    divergence_count = trace.sample_stats.diverging.values.sum()

    print(f"\nTotal divergent transitions: {divergence_count}")

    # try to derive quantities 
    samples = mcmc.get_samples()
    quantities = derive_quantities(current_model_pred, samples, data, kwargs['batch_size'],)

    # save the output
    trace = az.from_numpyro(mcmc, posterior_predictive=quantities, log_likelihood=False)
    trace.to_netcdf(path)

    # # report ppc for the log
    # _ = ppc(data, quantities)

    other_path = stage2_path if stage == '1' else stage1_path
    if os.path.exists(other_path):
        merge(outdir)

    return None

def run_warmup(kernel, data, outdir, num_warmup):

    key = random.PRNGKey(RANDOM_SEED + 1789)
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=1, num_chains=1)
    mcmc.warmup(key, data, collect_warmup=True)

    samples = mcmc.get_samples()
    quantities = derive_quantities(current_model_pred, samples, data, WARMUP_STAGE_SAMPLES,)

    trace = az.from_numpyro(mcmc, posterior_predictive=quantities, log_likelihood=False)
    trace.to_netcdf(f'{outdir}/out_warmup.nc')
    
    return None

def derive_quantities(model, samples, data, batch_size):

    occasion_count, _ = data['y'].shape

    # unpack values
    # need to batch sampling for memory constraints
    total_samples = len(samples['logit_r'])
    batch_count = (total_samples + batch_size - 1) // batch_size

    # stash each batch in a list
    stat_pred = np.zeros((total_samples, occasion_count))

    for i in range(batch_count):

        start = i * batch_size
        end = min((i + 1) * batch_size, total_samples)

        posterior_batch = {k: v[start:end] for k, v in samples.items()}

        # predict the observed data
        key = random.PRNGKey(RANDOM_SEED + i)
        predictions = Predictive(
            model,
            posterior_samples=posterior_batch,
            return_sites=["tag_data"],
        )(key, data, predict=True,)

        pred_data = predictions['tag_data']
        total_mortalities = np.sum(pred_data == 2, axis=-1)
        stat_pred[start:end] = total_mortalities

    out_dict = {
        'stat_pred': stat_pred,
    }

    return out_dict

def merge(outdir):

    print('Merging the two sets of chains...')

    # load in the traces
    trace1 = az.from_netcdf(f'{outdir}/chains_01.nc')
    trace2 = az.from_netcdf(f'{outdir}/chains_23.nc')

    # concatenate along the chain dimension
    trace_complete = xr.DataTree()
    for group, node in trace1.children.items():
        ds = node.dataset
        if "chain" in ds.dims:
            merged = xr.concat([ds, trace2[group].dataset], dim="chain")
            merged = merged.assign_coords(chain=range(merged.sizes["chain"]))
            trace_complete[group] = merged
        else:
            trace_complete[group] = ds

    # save the next go
    outpath = f'{outdir}/trace.nc'
    trace_complete.to_netcdf(outpath)
    print(f'Saved output to {outpath}')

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
    args = parser.parse_args()

    main(args.island, args.stage, args.debug)