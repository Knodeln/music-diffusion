from torch import nn
import math
from torch.utils.checkpoint import checkpoint
import torch

class Block(nn.Module):
    def __init__(self, in_dim, out_dim, time_emb_dim, up=False, is_mid=False):
        super().__init__()
        self.up = up
        self.is_mid = is_mid
        
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_dim)
        )
        
        if up:
            self.transform = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(in_dim, in_dim, 3, padding=1)
            )
            self.conv1 = nn.Conv2d(2*in_dim, out_dim, 3, padding=1)
            
        elif is_mid:
            self.conv1 = nn.Conv2d(in_dim, out_dim, 3, padding=1)
            self.transform = nn.Identity()
            
        else: # Down path
            self.conv1 = nn.Conv2d(in_dim, out_dim, 3, padding=1)
            self.transform = nn.Conv2d(out_dim, out_dim, 4, 2, 1)
            
        self.conv2 = nn.Conv2d(out_dim, out_dim, 3, padding=1)
        self.bnorm1 = nn.GroupNorm(32, out_dim)
        self.bnorm2 = nn.GroupNorm(32, out_dim)
        self.relu = nn.SiLU()
        
    def forward(self, x, t, skip=None):
        if self.up:
            x = self.transform(x)
            x = torch.cat((x, skip), dim=1)
            
        h = self.conv1(x)
        h = self.bnorm1(h)
        h = self.relu(h)
        
        time_emb = self.time_mlp(t)
        time_emb = time_emb[(..., ) + (None, ) * 2]
        h = h + time_emb
        
        h = self.conv2(h)
        h = self.bnorm2(h)
        h = self.relu(h)
        
        if not self.up and not self.is_mid:
            return self.transform(h), h
            
        return h
    
    
class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.to_qkv = nn.Conv2d(channels, channels * 3, 1)
        self.to_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.to_qkv(self.norm(x)).chunk(3, dim=1)
        q = q.reshape(b, c, -1)
        k = k.reshape(b, c, -1)
        v = v.reshape(b, c, -1)
        attn = torch.softmax(torch.bmm(q.transpose(1,2), k) / c**0.5, dim=-1)
        out = torch.bmm(v, attn.transpose(1,2)).reshape(b, c, h, w)
        return x + self.to_out(out)
    
    
class SinusoidalEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings
    
class SimpleUnet(nn.Module):
    def __init__(self):
        super().__init__()
        image_channels = 1
        down_channels = (128, 256, 384, 512, 768, 1024)
        up_channels = (1024, 768, 512, 384, 256, 128)
        time_emb_dim = 512
        num_genres = 164
        self.genre_embedding = nn.Embedding(num_genres + 1, time_emb_dim)
        
        
        self.time_mlp = nn.Sequential(
            SinusoidalEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        
        self.conv0 = nn.Conv2d(image_channels, down_channels[0], 3, padding=1)
        
        self.downs = nn.ModuleList([Block(down_channels[i], down_channels[i+1], time_emb_dim) for i in range(len(down_channels)-1)])
        self.ups = nn.ModuleList([Block(up_channels[i], up_channels[i+1], time_emb_dim, up=True) for i in range(len(up_channels)-1)])
        
        self.mid_block = Block(down_channels[-1], down_channels[-1], time_emb_dim, is_mid=True)
        self.mid_attn = AttentionBlock(down_channels[-1])
        
        self.output = nn.Conv2d(up_channels[-1], image_channels, kernel_size = 3, padding=1)
        
    def forward(self, x, timestep, genre_id):
        t = self.time_mlp(timestep)
        g = self.genre_embedding(genre_id)
        t = t + g
        
        x = self.conv0(x)
        residuals = []
        for down in self.downs:
            x, skip = checkpoint(down, x, t, use_reentrant=False)
            residuals.append(skip)
            
        x = checkpoint(self.mid_block, x, t, use_reentrant=False)
        x = checkpoint(self.mid_attn, x, use_reentrant=False)
            
        for up in self.ups:
            skip = residuals.pop()
            x = checkpoint(up, x, t, skip, use_reentrant=False)
        return self.output(x)
    
    

class EMA:
    def __init__(self, model, decay=0.995):

        self.decay = decay
        self.shadow = {}
        self.backup = {}

        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.shadow[name] = param.data.clone()

    def update(self, model):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad:
                    new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                    self.shadow[name] = new_average.clone()

    def apply_shadow(self, model):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.backup[name] = param.data.clone()
                    param.data = self.shadow[name].clone()

    def restore(self, model):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad:
                    param.data = self.backup[name].clone()
        self.backup = {}