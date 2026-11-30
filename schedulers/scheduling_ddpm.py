from typing import List, Optional, Tuple, Union
from numbers import Integral

import torch 
import torch.nn as nn 
import numpy as np

from utils import randn_tensor


class DDPMScheduler(nn.Module):
    
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        num_inference_steps: Optional[int] = None,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = 'linear',
        variance_type: str = "fixed_small",
        prediction_type: str = 'epsilon',
        clip_sample: bool = True,
        clip_sample_range: float = 1.0,
    ):
        """
        Args:
            num_train_timesteps (`int`): 
            
        """
        super(DDPMScheduler, self).__init__()
        
        self.num_train_timesteps = num_train_timesteps
        self.num_inference_steps = num_inference_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_schedule = beta_schedule
        self.variance_type = variance_type
        self.prediction_type = prediction_type
        self.beta = beta_start
        self.clip_sample = clip_sample
        self.clip_sample_range = clip_sample_range
        
    
        # TODO (SOLVED): calculate betas
        if self.beta_schedule == 'linear':
            # This is the DDPM implementation
            betas = torch.linspace(self.beta_start, self.beta_end, self.num_train_timesteps) #Like np.linspace but returns torch objects. This is a tensor with shape (T,)
        elif self.beta_schedule == 'cosine':
            # TODO (SOLVED): cosine schedule from Nichol & Dhariwal (2021), Eq. 17
            cosine_s = 0.008  # small offset so beta_0 is not too tiny
            # t/T for t = 0..T (float64 to keep the ratios accurate)
            ts = torch.arange(self.num_train_timesteps + 1, dtype=torch.float64) / self.num_train_timesteps
            # f(t) = cos^2(((t/T + s) / (1 + s)) * pi/2)
            f = torch.cos((ts + cosine_s) / (1 + cosine_s) * torch.pi / 2) ** 2
            # abar_t = f(t) / f(0)
            abar = f / f[0]
            # beta_t = 1 - abar_t / abar_{t-1}, clipped at 0.999 to avoid singularities near t = T
            betas = (1 - abar[1:] / abar[:-1]).clamp(max=0.999).float()
        else: #For other type of scheduler.
            raise NotImplementedError
        
        self.register_buffer("betas", betas)
         
        # TODO (SOLVED): calculate alphas
        alphas = 1 - betas 
        self.register_buffer("alphas", alphas)
        # TODO (SOLVED): calculate alpha cumulative product
        # alphas_cumprod = [np.prod(alphas[0:i+1]) for i in range(len(alphas))]
        alphas_cumprod = torch.cumprod(alphas, dim=0) #Same calculation but cheaper. Remember that python indexing starts at 0.
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        
        # TODO (SOLVED): timesteps
        timesteps = torch.arange(self.num_train_timesteps).flip(0)  # int64: T-1, ..., 0
        # Inference step selection is rebuilt for each run, not restored from training.
        self.register_buffer("timesteps", timesteps, persistent=False)
        

    def set_timesteps(
        self,
        num_inference_steps: int = 250,
        device: Union[str, torch.device] = None,
    ):
        """
        Sets the discrete timesteps used for the diffusion chain (to be run before inference).

        Args:
            num_inference_steps (`int`):
                The number of diffusion steps used when generating samples with a pre-trained model. If used,
                `timesteps` must be `None`.
            device (`str` or `torch.device`, *optional*):
                The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        """
        if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, Integral) or num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be a positive integer.")
        if num_inference_steps > self.num_train_timesteps:
            raise ValueError(
                f"`num_inference_steps`: {num_inference_steps} cannot be larger than `self.config.train_timesteps`:"
                f" {self.num_train_timesteps} as the unet model trained with this scheduler can only handle"
                f" maximal {self.num_train_timesteps} timesteps."
            )
            
        self.num_inference_steps = int(num_inference_steps)
        # TODO (SOLVED): set timesteps
        stride = self.num_train_timesteps // self.num_inference_steps
        timesteps = torch.arange(0, self.num_inference_steps, dtype=torch.long) * stride
        self.timesteps = timesteps.flip(0).to(device)   # int64, descending


    def __len__(self):
        return self.num_train_timesteps


    def previous_timestep(self, timestep):
        """
        Get the previous timestep for a given timestep.
        
        Args:
            timestep (`int`): The current timestep.
        
        Return: 
            prev_t (`int`): The previous timestep.
        """
        num_inference_steps = (
            self.num_inference_steps if self.num_inference_steps else self.num_train_timesteps
        )
        # TODO (SOLVED): calculate previous timestep
        prev_t = timestep - self.num_train_timesteps // num_inference_steps
        return prev_t

    
    def _get_variance(self, t):
        """
        This is one of the most important functions in the DDPM. It calculates the variance $sigma_t$ for a given timestep.
        
        Args:
            t (`int`): The current timestep.
        
        Return:
            variance (`torch.Tensor`): The variance $sigma_t$ for the given timestep.
        """
        
        # TODO (SOLVED): calculate $beta_t$ for the current timestep using the cumulative product of alphas
        prev_t = self.previous_timestep(t)
        alpha_prod_t = self.alphas_cumprod[t]
        alpha_prod_t_prev = self.alphas_cumprod[prev_t] if prev_t >= 0 else torch.tensor(1.0, device=self.alphas_cumprod.device, dtype=self.alphas_cumprod.dtype)
        current_beta_t = 1 - alpha_prod_t / alpha_prod_t_prev
            
        # TODO (SOLVED): For t > 0, compute predicted variance $\beta_t$ (see formula (6) and (7) from https://arxiv.org/pdf/2006.11239.pdf)
        # and sample from it to get previous sample
        # x_{t-1} ~ N(pred_prev_sample, variance) == add variance to pred_sample
        variance = (1 - alpha_prod_t_prev) / (1 - alpha_prod_t) * current_beta_t # β̃_t
        # we always take the log of variance, so clamp it to ensure it's not 0
        variance = torch.clamp(variance, min=1e-20)
        posterior_variance = variance 

        # TODO (SOLVED): we start with two types of variance as mentioned in Section 3.2 of https://arxiv.org/pdf/2006.11239.pdf
        # 1. fixed_small: $\sigma_t = \beta_t$, this one is optimal for $x_0$ being deterministic
        # 2. fixed_large: $\sigma_t^2 = \beta$, this one is optimal for $x_0 \sim mathcal{N}(0, 1)$
        if self.variance_type == "fixed_small":
            # TODO (SOLVED): fixed small variance
            variance = posterior_variance # β̃_t, already clamped above
        elif self.variance_type == "fixed_large":
            # TODO (SOLVED): fixed large variance
            variance = current_beta_t # σ² = β_t
            # TODO (SOLVED): small hack: set the initial (log-)variance like so to get a better decoder log likelihood.
            if t == 0:
                variance = posterior_variance
        else:
            raise NotImplementedError(f"Variance type {self.variance_type} not implemented.")

        return variance
    
    
    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.IntTensor,
    ) -> torch.Tensor: 
        """
        Add noise to the original samples. This function is used to add noise to the original samples at the beginning of each training iteration.
        
        Args:
            original_samples (`torch.Tensor`): 
                The original samples.
            noise (`torch.Tensor`): 
                The noise tensor.
            timesteps (`torch.IntTensor`): 
                The timesteps.
        
        Return:
            noisy_samples (`torch.Tensor`): 
                The noisy samples.
        """
        
        # make sure alphas the on the same device as samples
        alphas_cumprod = self.alphas_cumprod.to(dtype=original_samples.dtype)
        timesteps = timesteps.to(original_samples.device)
        
        # TODO (SOLVED): get sqrt alphas
        sqrt_alpha_prod = torch.sqrt(alphas_cumprod[timesteps]) #1 image.
        sqrt_alpha_prod = sqrt_alpha_prod.flatten() # forces the result to shape (B,)
        while len(sqrt_alpha_prod.shape) < len(original_samples.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
            
        # TODO (SOLVED): get sqrt one miucs alphas
        sqrt_one_minus_alpha_prod = torch.sqrt(1 - alphas_cumprod[timesteps])
        sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.flatten()
        while len(sqrt_one_minus_alpha_prod.shape) < len(original_samples.shape):
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
        
        # TODO (SOLVED): add noise to the original samples using the formula (14) from https://arxiv.org/pdf/2006.11239.pdf
        # x_t = sqrt(abar_t) * x_0 + sqrt(1 - abar_t) * eps, i.e. a sample from Eq. 3
        noisy_samples = sqrt_alpha_prod * original_samples + sqrt_one_minus_alpha_prod * noise
        return noisy_samples
    
    
    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        generator=None,
    ) -> torch.Tensor:
        """
        Predict the sample from the previous timestep by reversing the SDE. This function propagates the diffusion
        process from the learned model outputs (most often the predicted noise).

        Args:
            model_output (`torch.Tensor`):
                The direct output from learned diffusion model.
            timestep (`float`):
                The current discrete timestep in the diffusion chain.
            sample (`torch.Tensor`):
                A current instance of a sample created by the diffusion process.
            generator (`torch.Generator`, *optional*):
                A random number generator.

        Returns:
            pred_prev_sample (`torch.Tensor`):
                The predicted previous sample.
        """
        
        
        t = timestep
        prev_t = self.previous_timestep(t)
        
        # TODO (SOLVED): 1. compute alphas, betas

        alpha_prod_t = self.alphas_cumprod[t]
        alpha_prod_t_prev = self.alphas_cumprod[prev_t] if prev_t >= 0 else torch.tensor(1.0, device=self.alphas_cumprod.device, dtype=self.alphas_cumprod.dtype)
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev =  1 - alpha_prod_t_prev
        current_beta_t = 1 - alpha_prod_t / alpha_prod_t_prev
        current_alpha_t = 1 - current_beta_t 
        
        # TODO (SOLVED): 2. compute predicted original sample from predicted noise also called
        # "predicted x_0" of formula (15) from https://arxiv.org/pdf/2006.11239.pdf
        if self.prediction_type == 'epsilon':
            pred_original_sample = (sample - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5
        else:
            raise NotImplementedError(f"Prediction type {self.prediction_type} not implemented.")

        # TODO (SOLVED): 3. Clip or threshold "predicted x_0" (for better sampling quality)
        if self.clip_sample:
            pred_original_sample = pred_original_sample.clamp(-self.clip_sample_range, self.clip_sample_range)

        # TODO (SOLVED): 4. Compute coefficients for pred_original_sample x_0 and current sample x_t
        # See formula (7) from https://arxiv.org/pdf/2006.11239.pdf
        pred_original_sample_coeff = (current_beta_t*alpha_prod_t_prev**0.5)/(1 - alpha_prod_t)
        current_sample_coeff = (current_alpha_t**0.5)*(1 - alpha_prod_t_prev)/(1 - alpha_prod_t)

        # 5. Compute predicted previous sample µ_t
        # See formula (7) from https://arxiv.org/pdf/2006.11239.pdf
        pred_prev_sample = pred_original_sample_coeff * pred_original_sample + current_sample_coeff * sample

        # 6. Add noise
        variance = 0
        if t > 0:
            device = model_output.device
            variance_noise = randn_tensor(
                model_output.shape, generator=generator, device=device, dtype=model_output.dtype
            )
            # TODO (SOLVED): use self.get_variance and variance_noise
            variance = (self._get_variance(t) ** 0.5) * variance_noise   # σ_t * z with z ~ N(0, I)

        
        # TODO (SOLVED): add variance to prev_sample
        pred_prev_sample = pred_prev_sample + variance #x_{t-1} = μ_θ + σ_t · z
        
        return pred_prev_sample
