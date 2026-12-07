#!/bin/bash
#SBATCH --job-name=episae_ll_b1
#SBATCH --account=bhatshriram-ic
#SBATCH --partition=IllinoisComputes-GPU
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/native_ll_b1_%j.log
#SBATCH --error=logs/native_ll_b1_%j.err

# Cluster-specific paths: change these for your own setup
PROJECT_DIR=/taiga/illinois/las/sib/c-cheng/work/epiSAE
SCRATCH_DIR=/scratch/sb65
EVO2_VENV=/taiga/illinois/las/sib/c-cheng/work/evo2_env

module load cuda/12.8

source $EVO2_VENV/bin/activate
export LD_LIBRARY_PATH=$EVO2_VENV/lib/python3.12/site-packages/nvidia/cublas/lib:$EVO2_VENV/lib/python3.12/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
export HF_HOME=$SCRATCH_DIR/huggingface_cache
export PYTHONUNBUFFERED=1

cd $PROJECT_DIR
mkdir -p $SCRATCH_DIR/epiSAE/native_ll

python -u scripts/02_native_ll.py data/unique_sequences.tsv $SCRATCH_DIR/epiSAE/native_ll 1 bare
