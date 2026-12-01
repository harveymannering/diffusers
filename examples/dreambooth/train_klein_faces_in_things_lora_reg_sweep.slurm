#!/bin/bash -l
#SBATCH --account=ecs
#SBATCH --partition=a100,swarm_a100,swarm_h100,l40,dual_h200,quad_h200
#SBATCH --job-name=klein_fit_lora_reg
#SBATCH --array=0-3
#SBATCH --output=%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --ntasks-per-node=1

# Submit from this directory (diffusers/examples/dreambooth):  sbatch train_klein_faces_in_things_lora_reg_sweep.slurm
# Sweeps --outside_mask_reg_weight over W_VALUES as a 4-task job array (one GPU each), otherwise identical to the
# rank-64 baseline. Each value gets its own output dir ($OUT) and log (klein_fit_lora_reg_<jobid>_<task>.out).
#
# One-time setup on the login node (compute nodes run offline):
#   export HF_HOME=/scratch/hgm1g14/cache_dir   # same cache as below, so the job finds the downloads
#   conda activate gemma && pip install -e ../.. && pip install -r requirements_flux3_klein.txt
#   hf auth login        # the dataset is private
#   hf download harveymannering/faces-in-things-v4 --repo-type dataset
# FLUX.2-klein-base-9B is already in the cache.

echo Script starting
nvidia-smi

export HF_HOME=/scratch/hgm1g14/cache_dir
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

conda activate gemma

W_VALUES=(0.1 1 10 100)
W=${W_VALUES[$SLURM_ARRAY_TASK_ID]}
echo "outside_mask_reg_weight: $W"

OUT=/scratch/hgm1g14/FluxLoRAOutputs/flux2-klein-faces-in-things-reg-w$W  # LoRA, checkpoints and validation grids
mkdir -p "$OUT"

# The model snapshot lives either directly in the cache dir or under hub/; use whichever exists.
MODEL=$(ls -d "$HF_HOME"/models--black-forest-labs--FLUX.2-klein-base-9B/snapshots/*/ \
              "$HF_HOME"/hub/models--black-forest-labs--FLUX.2-klein-base-9B/snapshots/*/ 2>/dev/null | head -n 1)
# load_dataset can't resolve a Hub name offline, so point it at the downloaded snapshot directly
DATASET=$(ls -d "$HF_HOME"/datasets--harveymannering--faces-in-things-v4/snapshots/*/ \
                "$HF_HOME"/hub/datasets--harveymannering--faces-in-things-v4/snapshots/*/ 2>/dev/null | head -n 1)
echo "Model: $MODEL"
echo "Dataset: $DATASET"

# The condition image is the target with the mask region greyed out, and the loss is only computed inside the mask.
# --outside_mask_reg_weight also pulls the prediction outside the mask towards the base model's (one extra forward per step).
# Every --validation_epochs epochs the first 4 validation-split faces are inpainted and saved as
# $OUT/validation_epoch_<epoch>.png (masked input | inpainted | ground truth); the final LoRA's grid is $OUT/test_epoch_<epoch>.png.
accelerate launch --num_processes=1 --num_machines=1 --mixed_precision=bf16 --dynamo_backend=no \
  train_dreambooth_lora_flux2_klein_faces_in_things.py \
  --pretrained_model_name_or_path="$MODEL" \
  --output_dir="$OUT" \
  --dataset_name="$DATASET" \
  --image_column="image" --cond_image_column="mask" --caption_column="caption" \
  --mixed_precision="bf16" \
  --gradient_checkpointing \
  --cache_latents --max_sequence_length=128 \
  --resolution=512 \
  --train_batch_size=1 \
  --guidance_scale=1 \
  --gradient_accumulation_steps=4 \
  --optimizer="adamw" \
  --use_8bit_adam \
  --learning_rate=1e-4 \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps=100 \
  --max_train_steps=3000 \
  --checkpointing_steps=500 \
  --rank=64 \
  --outside_mask_reg_weight="$W" \
  --validation_split="validation" \
  --num_validation_images=4 \
  --validation_epochs=2 \
  --seed="0"

nvidia-smi
echo Script completed =3
