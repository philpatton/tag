# A Hidden Markov Model for estimating survival and tag failure 

This repository contains functionality for reproducing the analysis in "A Hidden Markov Model for estimating survival and tag failure from radio-telemetry data". The two main modules are `sim.py`, which runs the prior simulation-based calibration checking (Prior SBC), and `fit.py`, which fits the model to the island fox data. 

## Installation

The package is distributed through [pixi](https://pixi.prefix.dev/latest/). After cloning the repo, run `pixi install` in the project root. 

## Prior SBC

To run Prior SBC, run the `sim.py` module,

```pixi run python sim.py sbc --stage 3 --start 0 --reps 1000```

which takes four arguments. The first position argument names the run for saving output; in this case, output would be found in `out_sim/sbc/`. The primary function of `stage` is to set the number of chains. Since chains run in parallel across GPUs, this will depend on the number of GPUs available to the user. This assumes that you will have 2 (`--stage 1` or `--stage 2`), 3 (`--stage 3`), or 4 (`--stage 0`) GPUs available. Stages 1 and 2 are meant to be complementary, in that the final trace will be built and saved after the other stage completes. `start` simply refers to the of the index of the starting simulation replicate, and `reps` is the total number of replicates. Note that the final index might not be `start` + `reps`, because replicates with divergences are discarded. Note that the user can run several jobs in parallel if they have access to many GPUs through their institution, e.g., --start 0 --reps 200, --start 300 --reps 200, etc.

Of course, Prior SBC depends on the values used in the prior distributions. Users can adjust these values via `configs/sbc.yml`. 

## Santa Rosa Island Fox

The Santa Rosa Island Fox data are stored in `data/telemetry/nps`. To run the analysis, run the `fit.py` module:

```pixi run python fit.py sri --stage 3```

The first positional argument is the island: only `sri` will work. `--stage` is as above. This also has an optional `--binomial` boolean argument which then runs the binomial model. Output will save to `'out_mcmc/{RUN_NAME}'`, where the `RUN_NAME` can be adjusted at the top of the `fit.py` module. 
