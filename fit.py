
import numpyro
numpyro.set_host_device_count(4)

import argparse

from tagfail.mcmc import fit

def main(island, stage, debug):
    fit(island, stage, debug)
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
