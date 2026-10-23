#!/bin/bash

#SBATCH --job-name=sbc-fixed2
#SBATCH --partition=gpu
#SBATCH --time=48:00:00

#SBATCH --cpus-per-task=4
#SBATCH --mem=64G

#SBATCH --gres=gpu:NV-RTX-A4000:4
##SBATCH --gres=gpu:4

#SBATCH --error=logs/sbc-fixed2-%A.err
#SBATCH --output=logs/sbc-fixed2-%A.log

## Useful for remote notification
#SBATCH --mail-type=BEGIN,END,FAIL,REQUEUE,TIME_LIMIT_80
#SBATCH --mail-user=pattonp@hawaii.edu

echo This is job $SLURM_JOB_ID running on $HOSTNAME

source activate tag

python sim.py sbc_fixed -s 0 --start 500 --end 1000