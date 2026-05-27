from datasets import load_dataset
import torch
from torch.utils.data import DataLoader, Dataset
import torchaudio
import torchaudio.transforms as TAT
import torch.nn.functional as F
from tqdm import tqdm
import random
import math

def get_index_from_list(vals, t, x_shape):
    batch_size = t.shape[0]
    out = vals.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

def forward_diffusion_sample(x_0, t, device="cpu"):
    noise = torch.randn_like(x_0).to(device)
    sqrt_alphas_cumprod_t = get_index_from_list(sqrt_alphas_cumprod, t, x_0.shape).to(device)
    sqrt_one_minus_alphas_cumprod_t = get_index_from_list(sqrt_one_minus_alphas_cumprod, t,  x_0.shape).to(device)
    
    return sqrt_alphas_cumprod_t * x_0.to(device) + sqrt_one_minus_alphas_cumprod_t * noise, noise


def linear_beta_scheduler(timesteps, start=0.0001, end=0.02):
    return torch.linspace(start, end, timesteps)

def cosine_beta_scheduler(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, min=0.0, max=0.999)

T = 1000
betas = linear_beta_scheduler(T)

alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, axis=0)
alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1,0), value=1.0)
sqrt_recip_alphas = torch.sqrt(1 / alphas)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)
posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)


def get_loss(model, x_0, t, genre_ids, device): 
    x_0_padded = F.pad(x_0, (0, 0, 0, 28))
    x_noisy_padded, noise_padded = forward_diffusion_sample(x_0_padded, t, device)
    noise_pred_padded = model(x_noisy_padded, t, genre_ids)
    return F.mse_loss(noise_padded, noise_pred_padded)


def spec_to_audio_vocoder(spec, vocoder, device='cpu'):

    spec = spec.squeeze() 
    spec = spec.unsqueeze(0)
    spec = spec.to(device)
    with torch.no_grad():
        waveform = vocoder(spec)
        
    return waveform.squeeze().cpu().numpy()


@torch.no_grad()
def sample_timestep(model, x, t, target_genre_id, null_class_id, w=4.20):
    x_double = torch.cat([x, x], dim=0)
    t_double = torch.cat([t, t], dim=0)
    genres_double = torch.tensor([target_genre_id, null_class_id], device=x.device)
    
    
    predicted_noise = model(x_double, t_double, genres_double)
        
    noise_cond, noise_uncond = predicted_noise.chunk(2)
    cfg_noise = noise_uncond + w * (noise_cond - noise_uncond)
    
    std_cond = noise_cond.std(dim=(1, 2, 3), keepdim=True)
    std_cfg = cfg_noise.std(dim=(1, 2, 3), keepdim=True)
    cfg_noise_rescaled = cfg_noise * (std_cond / (std_cfg + 1e-5))
    rescale_factor = 0.7
    cfg_noise = rescale_factor * cfg_noise_rescaled + (1.0 - rescale_factor) * cfg_noise
        
    
    betas_t = get_index_from_list(betas, t, x.shape)
    sqrt_one_minus_alphas_cumprod_t = get_index_from_list(sqrt_one_minus_alphas_cumprod, t, x.shape)
    sqrt_recip_alphas_t = get_index_from_list(sqrt_recip_alphas, t, x.shape)
    
    model_mean = sqrt_recip_alphas_t * (
        x - betas_t * cfg_noise / sqrt_one_minus_alphas_cumprod_t
    )
    posterior_variance_t = get_index_from_list(posterior_variance, t, x.shape)
    
    if t.item() == 0:
        return model_mean
    else:
        noise = torch.randn_like(x)
        return model_mean + torch.sqrt(posterior_variance_t) * noise


@torch.no_grad()
def sample_audio(device, dataset, model, vocoder,  target_genre_id, null_class_id=164, w=4.20):
    x = torch.randn((1, 1, 128, 640), device=device)
    
    b_mean = torch.tensor(dataset.global_mean).to(device)
    b_std = torch.tensor(dataset.global_std).to(device)

    
    for i in range(0, T)[::-1]:
        t = torch.full((1,), i, device=device, dtype=torch.long)
        x = sample_timestep(model, x, t, target_genre_id, null_class_id, w)
        
        #if i % 100 == 0:
            #print(f"Step {i}: min={x.min().item():.2f}, max={x.max().item():.2f}")
            
    print(f"Step {i}: min={x.min().item():.2f}, max={x.max().item():.2f}")
        
    x = x[:, :, :100, :]
    x = (x * b_std) + b_mean
    audio_vocoder = spec_to_audio_vocoder(x.squeeze(0).cpu(), vocoder)
    return audio_vocoder


GLOBAL_MEAN = -3.762816
GLOBAL_STD = 2.164573
NULL_CLASS_ID = 164

class FMADataset(Dataset):
    def __init__(self, hf_dataset, sample_rate=22050, n_fft=2048, hop_length=256, n_mels=128, spec_frames=640, normalize=True, randomize_clip=True):
        self.dataset = hf_dataset
        self.target_sr = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.normalize = normalize
        self.randomize_clip = randomize_clip
        
        self.global_std = GLOBAL_STD
        self.global_mean = GLOBAL_MEAN
        
        self.spec_frames = spec_frames
        self.max_samples = (spec_frames - 1) * hop_length
        
        self.mel_transform = TAT.MelSpectrogram(
            sample_rate=self.target_sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            f_min=0.0,
            f_max=12000.0,
            power=1.0,
            norm="slaney",     
            mel_scale="slaney"
        )
        
        self.inverse_mel = TAT.InverseMelScale(
            n_stft=(self.n_fft // 2) + 1, # n_fft // 2 + 1
            n_mels=self.n_mels,
            sample_rate=self.target_sr,
            f_min=0.0,
            f_max=12000.0,
            norm="slaney",
            mel_scale="slaney",
            driver="gelsd"
        )
        
        self.griffin_lim = TAT.GriffinLim(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
           n_iter=64,
            momentum=0.99,
            power=1.0
        )
        


    def __getitem__(self, idx):
        item = self.dataset[idx]
        waveform = torch.tensor(item["audio"]["array"], dtype=torch.float32)
        native_sr = item["audio"]["sampling_rate"]

        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if native_sr != self.target_sr:
            waveform = TAT.Resample(native_sr, self.target_sr)(waveform)

        actual_samples = waveform.shape[1]

        if actual_samples < self.max_samples:
            waveform = torch.nn.functional.pad(waveform, (0, self.max_samples - actual_samples))
            
        elif self.randomize_clip:
            max_start = actual_samples - self.max_samples
            start_idx = random.randint(0, max_start)
            
            waveform = waveform[:, start_idx : start_idx + self.max_samples]
        else:
            waveform = waveform[:, :self.max_samples]
        
        spec = self.mel_transform(waveform)
        
        spec = torch.log(torch.clamp(spec, min=1e-5))

        mean = self.global_mean
        std = self.global_std
        
        if self.normalize:
            spec = (spec - mean) / (std + 1e-8)

        genre_list = item["genres"]
        
        if len(genre_list) == 0:
            chosen_genre_id = NULL_CLASS_ID 
        else:
            chosen_genre_id = random.choice(genre_list)

        return {"spec": spec, "title": item["title"], "genre_id": chosen_genre_id, "mean": mean, "std": std}
    
    def __len__(self):
        return len(self.dataset)

def collate_fn(batch):
    return {
        "spec": torch.stack([b["spec"] for b in batch]),
        "title": [b["title"] for b in batch],
        "genre_id": torch.tensor([b["genre_id"] for b in batch], dtype=torch.long),
        "mean": torch.tensor([b["mean"] for b in batch]),
        "std": torch.tensor([b["std"] for b in batch]), 
    }
    
    
import numpy as np
import matplotlib.pyplot as plt


def plot_loss(losses, window=50):
    losses_array = np.array(losses)


    plt.plot(range(len(losses)), losses, alpha=0.4, label="Original")
    
    if len(losses) >= window:
        moving_avg = np.convolve(losses_array, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(losses)), moving_avg, label="Moving Average")
    
    plt.legend()
    plt.savefig("Training_losses")