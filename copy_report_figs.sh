#!/bin/bash
# Copy every report figure into report_figs/ with the filenames the LaTeX expects.
PROJ=${PROJ:-/ix1/jmendoza-arenas/jop204/CMU_Diffusion_Project}
OUT=$PROJ/report_figs
mkdir -p "$OUT"
ok=0; missing=0

# cp_fig <source relative to experiments/> <name used in the LaTeX>
cp_fig() {
  if [ -f "$PROJ/experiments/$1" ]; then
    cp "$PROJ/experiments/$1" "$OUT/$2" && ok=$((ok+1))
  else
    echo "MISSING: experiments/$1  (-> $2)"; missing=$((missing+1))
  fi
}

# Fig. ddim: midterm pixel samples (epoch 44)
cp_fig exp-1-ddpm_baseline/samples/checkpoint_epoch_44_ddpm_200steps.png checkpoint_epoch_44_ddpm_200steps.png
cp_fig exp-1-ddpm_baseline/samples/checkpoint_epoch_44_ddim_100steps.png checkpoint_epoch_44_ddim_100steps.png

# Fig. latent: unconditional, pixel vs latent
cp_fig exp-1-ddpm_baseline/samples/checkpoint_epoch_49_ddim_50steps.png pixel_e50_ddim_50steps.png
cp_fig exp-5-latent_uncond_e50/samples/checkpoint_epoch_49_ddim_50steps.png latent_uncond_e50_ddim_50steps.png
cp_fig exp-10-latent_uncond_cosine_e50/samples/checkpoint_epoch_49_ddim_50steps.png latent_cosine_e50_ddim_50steps.png
cp_fig exp-6-latent_uncond_e200/samples/checkpoint_epoch_199_ddim_50steps.png latent_uncond_e200_ddim_50steps.png

# Fig. cfg: one sample per class at four guidance scales
for w in 1.0 3.0 4.0 5.0; do
  cp_fig exp-9-latent_cfg_e200/samples/checkpoint_epoch_199_ddim_50steps_w${w}_perclass.png cfg_e200_w${w}_perclass.png
done

echo "copied $ok, missing $missing -> $OUT"
ls "$OUT"
