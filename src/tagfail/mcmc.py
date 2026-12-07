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
from tagfail.models import tag_hmm

## Constants

RUN_NAME = "TEST"

RANDOM_SEED = 1792
WARMUP_STAGE_SAMPLES = 120
MCMC_SETTINGS = {
    "num_warmup": 500,
    "num_samples": 1000,
    "batch_size": 1000,
}


# create a partial function with the structure parameters
def current_model(data, predict=False):
    return tag_hmm(data, predict)


# create a partial function with the structure parameters
def current_model_pred(data, predict=True):
    return tag_hmm(data, predict)


def run_stage(stage, kernel, data, prior_cfg, debug, **kwargs):

    if debug:
        kwargs["num_warmup"] = 4
        kwargs["num_samples"] = 3

    # stage0_path = f'{outdir}/trace.nc'
    # stage1_path = f'{outdir}/chains_01.nc'
    # stage2_path = f'{outdir}/chains_23.nc'

    # path_dict = {'0': stage0_path, '1': stage1_path, '2': stage2_path, '3': stage0_path}
    # path = path_dict[stage]

    mcmc = MCMC(
        kernel,
        num_warmup=kwargs["num_warmup"],
        num_samples=kwargs["num_samples"],
        num_chains=kwargs["num_chains"],
    )

    key = random.PRNGKey(RANDOM_SEED + int(stage))
    mcmc.run(key, data, prior_cfg)

    # immediately save in case of memory failure later
    trace = az.from_numpyro(mcmc, log_likelihood=False)
    # trace.to_netcdf(path)

    # total number of divergences across all chains
    # divergence_count = trace.sample_stats.diverging.values.sum()

    # print(f"\nTotal divergent transitions: {divergence_count}")

    # try to derive quantities
    # samples = mcmc.get_samples()
    # quantities = derive_quantities(current_model_pred, samples, data, kwargs['batch_size'],)
    # quantities = None

    # # save the output
    # trace = az.from_numpyro(mcmc, posterior_predictive=quantities, log_likelihood=False)
    # trace.to_netcdf(path)

    # # report ppc for the log
    # _ = ppc(data, quantities)

    # other_path = stage2_path if stage == '1' else stage1_path
    # if os.path.exists(other_path):
    #     merge(outdir)

    return trace


def run_warmup(kernel, data, prior_cfg, outdir, num_warmup):

    key = random.PRNGKey(RANDOM_SEED + 1789)
    mcmc = MCMC(kernel, num_warmup=num_warmup, num_samples=1, num_chains=1)
    mcmc.warmup(key, data, prior_cfg, collect_warmup=True)

    samples = mcmc.get_samples()
    quantities = derive_quantities(
        current_model_pred,
        samples,
        data,
        WARMUP_STAGE_SAMPLES,
    )

    trace = az.from_numpyro(mcmc, posterior_predictive=quantities, log_likelihood=False)
    trace.to_netcdf(f"{outdir}/out_warmup.nc")

    return None


def derive_quantities(model, samples, data, batch_size):

    occasion_count, _ = data["y"].shape

    # unpack values
    # need to batch sampling for memory constraints
    total_samples = len(samples["logit_r"])
    batch_count = (total_samples + batch_size - 1) // batch_size

    # stash each batch in a list
    stat_pred = np.zeros(total_samples, dtype=int)

    for i in range(batch_count):

        start = i * batch_size
        end = min((i + 1) * batch_size, total_samples)

        posterior_batch = {k: v[start:end] for k, v in samples.items()}

        # predict the observed data
        key = random.PRNGKey(RANDOM_SEED + i)
        predictions = Predictive(
            model,
            posterior_samples=posterior_batch,
            return_sites=["y"],
        )(
            key,
            data,
            predict=True,
        )

        pred_data = predictions["y"]
        total_mortalities = np.any(pred_data == 2, axis=-2).sum(axis=-1)
        stat_pred[start:end] = total_mortalities

    out_dict = {
        "stat_pred": stat_pred,
    }

    return out_dict


def merge(outdir):

    print("Merging the two sets of chains...")

    # load in the traces
    trace1 = az.from_netcdf(f"{outdir}/chains_01.nc")
    trace2 = az.from_netcdf(f"{outdir}/chains_23.nc")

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
    outpath = f"{outdir}/trace.nc"
    trace_complete.to_netcdf(outpath)
    print(f"Saved output to {outpath}")

    return None
