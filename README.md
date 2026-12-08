# Diffusion Models on ImageNet-100

**DDPM · DDIM · Latent Diffusion · Classifier-Free Guidance · Cosine Noise Schedule**

Joaquín Peñuela Parra · Sostene Munezero Bagira
Carnegie Mellon University, 11-685 Introduction to Deep Learning, Fall 2026

[![Video](https://img.shields.io/badge/YouTube-Project%20video-red?logo=youtube)](https://youtu.be/-f_cYSqlTSk)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

▶️ **Project video:** https://youtu.be/-f_cYSqlTSk

<p align="center">
  <img src="figs/cfg_e200_w3.0_perclass.png" width="600" alt="One sample per class from the class-conditional latent model">
</p>
<p align="center"><em>One sample for each of the 100 ImageNet-100 classes from our best model: latent DDPM + classifier-free guidance (200 epochs, w = 3, DDIM 50 steps, FID 27.17).</em></p>

---

## Overview

Diffusion models generate images by learning to reverse a gradual noising process. They produce high-quality samples, but they are expensive: sampling needs hundreds of sequential U-Net calls, training runs on full-resolution pixels, and an unconditional model cannot be steered toward a class. Prior work proposes a fix for each of these costs. This project re-implements those fixes from scratch and measures what each one buys **on a single GPU, under one fixed evaluation protocol**.

| Problem | Fix (prior work) | What we test |
|---|---|---|
| Slow sampling (~1,000 U-Net calls per image) | DDIM (Song et al., 2021) | DDPM vs DDIM at equal step counts |
| Costly training (3×128×128 pixels) | Latent diffusion (Rombach et al., 2022) | Pixels vs VAE latents at matched compute |
| No control over the class | Classifier-free guidance (Ho & Salimans, 2021) | Guidance sweep, w = 1 to 5 |
| Linear β wastes late steps on near-pure noise | Cosine schedule (Nichol & Dhariwal, 2021) | Cosine vs linear, with and without clipping |

This is a re-implementation and controlled comparison, not a new method.

## Key results

All rows use DDIM (η = 0) with 50 steps, 5,000 generated images (50 per class for conditional models), FID against the 5,000 ImageNet-100 validation images, and IS over 10 splits. Times are on one NVIDIA A40.

| Model | Conditioning | Epochs | FID ↓ | IS ↑ | Sampling time / 5k imgs |
|---|---|---|---|---|---|
| Pixel DDPM | none | 45 | 69.60 | 8.25 ± 0.48 | 2,227 s |
| Pixel DDPM | none | 50 | 67.03 | 7.80 | ≈2,200 s |
| Latent DDPM | none | 50 | 96.51 | 8.16 ± 0.29 | 204 s |
| Latent DDPM | none | 200 | 75.97 | 9.73 ± 0.40 | 216 s |
| Latent DDPM, cosine schedule | none | 50 | 89.40 | 8.42 ± 0.33 | 204 s |
| Latent DDPM + CFG (w = 3) | class | 50 | 34.44 | 28.36 ± 1.19 | 415 s |
| **Latent DDPM + CFG (w = 3)** | class | 200 | **27.17** | **41.11 ± 1.12** | 419 s |

Class-conditional rows use labels and are not directly comparable with unconditional rows.

**Main findings**

- **DDIM beats DDPM at equal steps** in both spaces: FID 69.60 vs 71.73 in pixels and 75.97 vs 80.55 in latents, at the same 50-step cost. 50-step DDIM is 4× faster than 200-step DDPM for only +1.9 FID.
- **Latent diffusion is much cheaper but trails in FID** at our budget: about 3.7× faster training per epoch and 10× faster sampling, yet 200 latent epochs (≈37 GPU-h) reach FID 75.97 against 67.03 for 50 pixel epochs (≈35 GPU-h). Latent FID was still falling fast (96.51 → 75.97 from 50 to 200 epochs).
- **Classifier-free guidance gives the best result.** Labels alone help (FID 61.96 at w = 1 vs 75.97 unconditional), and guidance then cuts FID to 27.17 at w = 3. Beyond that FID rises while IS keeps climbing (46.33 at w = 5), trading diversity for class confidence.
- **The cosine schedule beats linear by about 7 FID points** (89.40 vs 96.51). Clipping the predicted clean latent to ±5 moves neither schedule by more than 0.5 FID, so the gap is not a clipping artefact.
- **Lessons:** the training loss is not a quality signal (it plateaus in epoch 1 and is not comparable across pixel/latent or linear/cosine), and training-time previews can mislead (the cosine model's 1000-step previews came out black, yet its DDIM-50 FID was the better one).

### Pixel-space sampler comparison (epoch-44 checkpoint)

| Sampler | Steps | FID ↓ | IS ↑ | Time / 5k imgs |
|---|---|---|---|---|
| DDPM (ancestral) | 200 | 67.72 | 7.87 ± 0.33 | 8,898 s |
| DDIM (η = 0) | 100 | 68.97 | 8.19 ± 0.38 | 4,441 s |
| DDIM (η = 0) | 50 | 69.60 | 8.25 ± 0.48 | 2,227 s |
| DDPM (ancestral) | 50 | 71.73 | 8.08 ± 0.36 | 2,223 s |
| DDIM (η = 0) | 10 | 84.18 | 8.12 ± 0.34 | 446 s |

Sampling time grows linearly with the number of steps (about 44.5 s per step for 5,000 images). The full 1000-step DDPM chain was not evaluated, as it would take about 12 hours.

| DDPM, 200 steps | DDIM, 100 steps |
|---|---|
| <img src="figs/checkpoint_epoch_44_ddpm_200steps.png" width="380"> | <img src="figs/checkpoint_epoch_44_ddim_100steps.png" width="380"> |

*Pixel-space samples from the epoch-44 checkpoint: natural textures, but objects are often distorted.*

### Classifier-free guidance sweep (latent, DDIM-50)

| w | FID ↓ (50 ep) | IS ↑ (50 ep) | FID ↓ (200 ep) | IS ↑ (200 ep) |
|---|---|---|---|---|
| 1.0 | 83.44 | 10.35 ± 0.64 | 61.96 | 13.46 ± 0.69 |
| 1.5 | 60.64 | 15.35 ± 0.55 | 38.57 | 22.46 ± 0.95 |
| 2.0 | 45.41 | 20.82 ± 0.92 | 27.85 | 30.83 ± 0.86 |
| 3.0 | 34.44 | 28.36 ± 1.19 | **27.17** | 41.11 ± 1.12 |
| 4.0 | – | – | 32.30 | 44.99 ± 1.73 |
| 5.0 | 37.21 | 34.58 ± 1.13 | 36.78 | 46.33 ± 1.38 |

w = 1 is conditional sampling without guidance mixing. Guidance doubles the U-Net calls per step, so sampling takes about 1.7× longer.

| w = 1 | w = 3 | w = 5 |
|---|---|---|
| <img src="figs/cfg_e200_w1.0_perclass.png" width="260"> | <img src="figs/cfg_e200_w3.0_perclass.png" width="260"> | <img src="figs/cfg_e200_w5.0_perclass.png" width="260"> |

*One sample per class (classes 0–99, row-major), 200-epoch model, same seed. Stronger guidance makes classes more recognizable but less diverse.*

### Latent ablations

| Factor | Setting | FID ↓ | IS ↑ |
|---|---|---|---|
| Sampler (200 ep) | DDIM, 50 steps | 75.97 | 9.73 ± 0.40 |
| | DDPM, 50 steps | 80.55 | 9.58 ± 0.26 |
| Schedule (50 ep) | linear | 96.51 | 8.16 ± 0.29 |
| | cosine | 89.40 | 8.42 ± 0.33 |
| Schedule, clip ±5 (50 ep) | linear | 96.99 | 8.17 ± 0.30 |
| | cosine | 89.68 | 8.40 ± 0.34 |

### Pixel vs latent samples (unconditional, DDIM-50, same seed)

| Pixel, 50 ep | Latent linear, 50 ep | Latent cosine, 50 ep | Latent linear, 200 ep |
|---|---|---|---|
| <img src="figs/pixel_e50_ddim_50steps.png" width="190"> | <img src="figs/latent_uncond_e50_ddim_50steps.png" width="190"> | <img src="figs/latent_cosine_e50_ddim_50steps.png" width="190"> | <img src="figs/latent_uncond_e200_ddim_50steps.png" width="190"> |

### Training cost (one A40, batch size 64, bf16)

| Model | Parameters | Time / epoch | Epochs |
|---|---|---|---|
| Pixel DDPM | 74.0M | ≈2,509 s | 50 |
| Latent DDPM | 70.1M | 672 s | 50 / 200 |
| Latent DDPM + CFG | 72.8M | 702 s | 50 / 200 |

**Limitations.** All numbers come from a single seed and 5,000 generated images, so FID differences of about two points or less should not be over-interpreted. The guidance scale was chosen on the same validation set used for FID. A repeated evaluation with the same seed reproduced FID and IS exactly.

## Method

**Pixel baseline.** A 74.0M-parameter U-Net predicts the noise ε added to a 3×128×128 image, trained with the standard DDPM objective:

- Forward process: `x_t = sqrt(ᾱ_t) · x_0 + sqrt(1 − ᾱ_t) · ε`
- Loss: `L = || ε − ε_θ(x_t, t, c) ||²`

**Latent diffusion.** A frozen, pretrained VAE encodes each image to a 3×32×32 latent (16× fewer values), scaled by 0.1845 to roughly unit variance (measured latent std 1.08, VAE reconstruction MSE 0.0075). A 70.1M-parameter U-Net with attention at 16×16 and 8×8 denoises the latents, and the VAE decoder maps them back to pixels. The predicted clean sample is not clipped in latent space.

**Classifier-free guidance.** A learned class embedding enters the U-Net through cross-attention (72.8M parameters total). During training, the label is replaced by a null token (index 100) with probability 0.1, so one network learns both conditional and unconditional predictions. At sampling:

`ε̂ = ε_θ(z_t, ∅) + w · [ ε_θ(z_t, c) − ε_θ(z_t, ∅) ]`

**Samplers.** Ancestral DDPM (fixed-small variance) and deterministic DDIM (η = 0), both using the same trained network; DDIM simply changes the update rule so it can skip timesteps.

**Noise schedules.** Linear β from 1e-4 to 0.02 over 1,000 steps (default) and the cosine schedule of Nichol & Dhariwal.

## Dataset

ImageNet-100 at 128×128: 130,000 training images (1,300 per class) across 100 ImageNet classes, and 5,000 validation images (50 per class) used as the FID reference set. Preprocessing: resize, center-crop, random horizontal flip, and scaling to [−1, 1].

## Repository structure

```
CMU_Diffusion_Project/
├── configs/                 # YAML configs (ddpm.yaml + experiment variants)
├── models/                  # U-Net, VAE, class embedder
├── pipelines/               # DDPMPipeline: sampling loop, latent decoding, CFG
├── schedulers/              # DDPMScheduler and DDIMScheduler
├── utils/                   # checkpointing, seeding, distributed helpers, metrics
├── tests/                   # CPU unit tests for the provided components and entry points
├── figs/                    # sample grids and figures used in the report
├── References/              # papers used as references
├── train.py                 # training entry point
├── inference.py             # sampling + FID/IS evaluation entry point
├── verify_latent.py         # sanity check of the VAE latent scaling / reconstruction
├── CRC_setup.sh             # SLURM: create the Python environment on the cluster
├── CRC_train.sh             # SLURM: training job
├── CRC_eval.sh              # SLURM: evaluation job (sampler, steps, extra args)
├── CRC_test.sh              # SLURM: run the unit tests on the cluster
├── CRC_collect_results.sh   # gather FID/IS lines from the evaluation logs
├── requirements.txt
└── LICENSE
```

## Installation

Use Python 3.12 and an isolated environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use small synthetic inputs on CPU and need no dataset, pretrained weights, GPU, or W&B login. On a CUDA machine, install the matching PyTorch build first (we used `torch==2.7.0` and `torchvision==0.22.0` with CUDA 12.6, see `CRC_setup.sh`).

### 1. Download the data

Download ImageNet-100 (128×128) from [this Google Drive folder](https://drive.google.com/drive/u/0/folders/1Hr8LU7HHPEad8ALmMo5cvisazsm6zE8Z), then extract it:

```bash
mkdir -p data
tar -xvf imagenet100_128x128.tar.gz -C data
```

### 2. Download the pretrained VAE (latent models only)

[Download the pretrained VAE checkpoint](https://drive.google.com/file/d/1KSdtgHVOADazaZE2XflA61zw97iTKiRe/view) and save it as `pretrained/model.ckpt` (create the `pretrained` directory if needed). If the download is named `Model.ckpt`, rename it to lowercase `model.ckpt`. The checkpoint is not included in this repository.

## Usage

CUDA is selected when available; use `--device cpu` for small debugging runs. Set `WANDB_MODE=disabled` to run without a Weights & Biases account. Any config value can be overridden on the command line.

**Train the pixel baseline**

```bash
python train.py --config configs/ddpm.yaml
```

**Train variants** (overrides on top of the base config)

```bash
# latent diffusion on 3x32x32 VAE latents, no clipping of the predicted clean sample
python train.py --config configs/ddpm.yaml --latent_ddpm true --unet_in_size 32 --clip_sample false

# latent diffusion + classifier-free guidance
python train.py --config configs/ddpm.yaml --latent_ddpm true --unet_in_size 32 --clip_sample false --use_cfg true

# cosine noise schedule
python train.py --config configs/ddpm.yaml --latent_ddpm true --unet_in_size 32 --clip_sample false --beta_schedule cosine
```

**Sample and evaluate (FID + IS)**

```bash
# DDIM, 50 steps (the setting used for all main results)
python inference.py --config configs/ddpm.yaml --ckpt /path/to/checkpoint.pth \
    --use_ddim true --num_inference_steps 50 --batch_size 100

# CFG model at guidance scale w = 3 (generates 50 images for each of the 100 classes)
python inference.py --config configs/ddpm.yaml --ckpt /path/to/checkpoint.pth \
    --latent_ddpm true --unet_in_size 32 --clip_sample false --use_cfg true \
    --use_ddim true --num_inference_steps 50 --cfg_guidance_scale 3.0
```

Evaluation generates 5,000 images, saves an 8×8 sample grid (plus a one-per-class grid for CFG) in a `samples/` folder next to the checkpoint, and reports FID against the validation set and IS using `torchmetrics`. Use `--val_dir` to point to a custom validation folder.

**Sanity check of the metrics:** `--eval_real true` skips sampling and scores real training images against the validation set (FID should be low and IS high).

**On a SLURM cluster**

```bash
mkdir -p logs
sbatch CRC_train.sh                                   # extra args are passed to train.py
sbatch CRC_eval.sh keep/checkpoint_epoch_49.pth ddim 50
```

## Future work

- Train the latent models longer, since FID was still falling quickly at 200 epochs.
- Measure the VAE's reconstruction FID to see how much it limits latent-model quality.
- Diagnose why the cosine model's 1000-step ancestral previews are black while its DDIM-50 samples are fine (our hypothesis: at t = 999 the cosine schedule's ᾱ ≈ 2.4×10⁻⁹ amplifies prediction errors, and only the full chain visits that step).

## References

1. J. Ho, A. Jain, and P. Abbeel, "Denoising diffusion probabilistic models," NeurIPS 2020.
2. J. Song, C. Meng, and S. Ermon, "Denoising diffusion implicit models," ICLR 2021.
3. R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, "High-resolution image synthesis with latent diffusion models," CVPR 2022.
4. J. Ho and T. Salimans, "Classifier-free diffusion guidance," NeurIPS Workshop on Deep Generative Models and Downstream Applications, 2021.
5. A. Q. Nichol and P. Dhariwal, "Improved denoising diffusion probabilistic models," ICML 2021.
6. J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," CVPR 2009.
7. M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, and S. Hochreiter, "GANs trained by a two time-scale update rule converge to a local Nash equilibrium," NeurIPS 2017.
8. T. Salimans, I. Goodfellow, W. Zaremba, V. Cheung, A. Radford, and X. Chen, "Improved techniques for training GANs," NeurIPS 2016.
9. T. Salimans and J. Ho, "Progressive distillation for fast sampling of diffusion models," ICLR 2022.

## Acknowledgements

The starter code (U-Net, VAE modules, and project scaffold) was provided by the 11-685 course staff at Carnegie Mellon University. Experiments were run on the University of Pittsburgh CRC cluster.

## License

Released under the Apache License 2.0. See [LICENSE](LICENSE).