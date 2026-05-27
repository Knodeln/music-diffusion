import torch
from models import SimpleUnet, EMA
from utils import FMADataset, get_loss, T, NULL_CLASS_ID, collate_fn, plot_loss, sample_audio
from datasets import load_dataset
import bigvgan
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import soundfile as sf
import random
import re


def train():

    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    sample_dir = "testing/random_gen_songs_no_guide"
    os.makedirs(sample_dir, exist_ok=True)


    print("Loading dataset...")
    dataset = load_dataset("benjamin-paine/free-music-archive-medium", split="train")
    genres_feature = dataset.features["genres"].feature


    SAMPLE_RATE = 24000
    N_FFT = 1024         
    HOP_LENGTH = 256     
    N_MELS = 100          
    SPEC_FRAMES = 640
    HIP_HOP_ID = 70

    torch_dataset = FMADataset(
        dataset, 
        sample_rate=SAMPLE_RATE, 
        n_fft=N_FFT,        
        hop_length=HOP_LENGTH,   
        n_mels=N_MELS,        
        spec_frames=SPEC_FRAMES
    )

    dataloader = DataLoader(
        torch_dataset,
        batch_size=12,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=True,
        num_workers=4
    )


    print("Loading BigVGAN...")
    vocoder = bigvgan.BigVGAN.from_pretrained('nvidia/bigvgan_24khz_100band')
    vocoder.remove_weight_norm()
    vocoder.eval().to('cpu')


    EPOCHS = 100000
    start_epoch = 1

    print("Loading diffusion model...")
    model = SimpleUnet()
    device = ("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005)
    checkpoint_path = os.path.join(checkpoint_dir, "checkpoint_epoch_340.pt") 

    if os.path.exists(checkpoint_path):

        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        start_epoch = checkpoint["epoch"] + 1
        last_epoch_loss = checkpoint.get("loss", 0.0)
        ema = EMA(model, decay=0.995)
        ema.shadow = checkpoint["ema_shadow"]
        
        losses = checkpoint["training_losses"]
            
        print(f"Successfully restored loaded model.")

    else:
        print("No checkpoint found")
        return



    model.eval()
    
    ema.apply_shadow(model)
    
    SONGS_TO_GENERATE = 100
    start_i = 36
    
    for i in range(start_i, SONGS_TO_GENERATE):
        random_genre = random.randint(0, len(genres_feature.names) - 1)
        random_audio = sample_audio(device, torch_dataset, model, vocoder, target_genre_id=HIP_HOP_ID, null_class_id=NULL_CLASS_ID, w=1.0)
        
        genre_name = genres_feature.names[random_genre]
        safe_genre_name = re.sub(r'[<>:"/\\|?*]', '_', genre_name)

        output_path = os.path.join(sample_dir, f"random_sample_{i}_{safe_genre_name}.wav")
        
        #sf.write(os.path.join(sample_dir, f"random_sample_{i}_{genres_feature.names[random_genre]}.wav"), random_audio, SAMPLE_RATE)
        sf.write(output_path, random_audio, SAMPLE_RATE)

    
    
    
if __name__ == "__main__":
    train()