#!/bin/bash

#SBATCH --job-name=sbc-fixed
#SBATCH --partition=gpu
#SBATCH --time=48:00:00

#SBATCH --cpus-per-task=4
#SBATCH --mem=64G

#SBATCH --gres=gpu:NV-V100-SXM2:4
##SBATCH --gres=gpu:4

#SBATCH --error=logs/sbc-fixed-%A.err
#SBATCH --output=logs/sbc-fixed-%A.log

## Useful for remote notification
#SBATCH --mail-type=BEGIN,END,FAIL,REQUEUE,TIME_LIMIT_80
#SBATCH --mail-user=pattonp@hawaii.edu

echo This is job $SLURM_JOB_ID running on $HOSTNAME

source activate tag

python sim.py sbc_fixed -s 0 --start 0 --end 400