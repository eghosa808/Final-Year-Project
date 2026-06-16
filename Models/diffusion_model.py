# Models/diffusion_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# DENOISING NETWORK
# Takes noisy features + timestep and predicts the noise
# -----------------------------
class DenoisingNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, timesteps=1000):
        super().__init__()

        # Timestep embedding
        self.time_embed = nn.Sequential(
            nn.Embedding(timesteps, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Main denoising network
        self.net = nn.Sequential(
            nn.Linear(input_dim + hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def forward(self, x, t):
        t_emb = self.time_embed(t)            # [B, hidden_dim]
        x_in  = torch.cat([x, t_emb], dim=1) # [B, input_dim + hidden_dim]
        return self.net(x_in)                 # [B, input_dim]


# -----------------------------
# DIFFUSION MODEL
# Handles forward noising and reverse denoising
# -----------------------------
class DiffusionModel(nn.Module):
    def __init__(self, input_dim, timesteps=1000, hidden_dim=128):
        super().__init__()

        self.timesteps = timesteps
        self.input_dim = input_dim
        self.denoiser  = DenoisingNetwork(input_dim, hidden_dim, timesteps)

        # Linear beta schedule
        self.register_buffer('betas', torch.linspace(1e-4, 0.02, timesteps))

        alphas         = 1.0 - self.betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer('alphas_cumprod',                alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod',           torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))

    # Forward process — add noise to clean data
    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alpha   = self.sqrt_alphas_cumprod[t].view(-1, 1)
        sqrt_1_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
        return sqrt_alpha * x_start + sqrt_1_alpha * noise

    # Training loss — predict noise added at timestep t
    def p_losses(self, x_start, t):
        noise     = torch.randn_like(x_start)
        x_noisy   = self.q_sample(x_start, t, noise)
        predicted = self.denoiser(x_noisy, t)
        return F.mse_loss(predicted, noise)

    # Reverse diffusion — generate clean samples from pure Gaussian noise
    @torch.no_grad()
    def sample(self, n: int, device=None):
        """
        Run the full reverse diffusion chain (T → 0) to generate n new samples.
        Implements DDPM ancestral sampling (Ho et al. 2020).
        """
        if device is None:
            device = next(self.parameters()).device

        self.eval()

        # Precompute values needed for reverse step
        alphas      = 1.0 - self.betas                          # [T]
        ac          = self.alphas_cumprod                       # ᾱ_t  [T]
        ac_prev     = torch.cat([torch.ones(1, device=device), ac[:-1]])  # ᾱ_{t-1}
        # Posterior variance β̃_t = β_t * (1 - ᾱ_{t-1}) / (1 - ᾱ_t)
        posterior_var = self.betas * (1.0 - ac_prev) / (1.0 - ac)

        x = torch.randn(n, self.input_dim, device=device)       # start from N(0,I)

        for t_val in reversed(range(self.timesteps)):
            t_batch    = torch.full((n,), t_val, dtype=torch.long, device=device)

            # Predict noise
            pred_noise = self.denoiser(x, t_batch)

            # Compute x_{t-1} mean  (equation 11 in DDPM paper)
            sqrt_recip_alpha = (1.0 / alphas[t_val]).sqrt()
            coef             = self.betas[t_val] / self.sqrt_one_minus_alphas_cumprod[t_val]
            mean             = sqrt_recip_alpha * (x - coef * pred_noise)

            if t_val == 0:
                x = mean   # no noise at final step
            else:
                noise = torch.randn_like(x)
                x     = mean + posterior_var[t_val].sqrt() * noise

        return x   # [n, input_dim]

    # Anomaly score — reconstruction error
    # Higher score = more anomalous = likely attack
    @torch.no_grad()
    def anomaly_score(self, x, t_val=100):
        self.eval()
        batch_size = x.shape[0]
        t          = torch.full((batch_size,), t_val, dtype=torch.long, device=x.device)
        noise      = torch.randn_like(x)
        x_noisy    = self.q_sample(x, t, noise)
        predicted  = self.denoiser(x_noisy, t)
        score      = ((predicted - noise) ** 2).mean(dim=1)
        return score