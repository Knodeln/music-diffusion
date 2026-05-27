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


def train():

    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    sample_dir = "samples"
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
    checkpoint_path = os.path.join(checkpoint_dir, "checkpoint_epoch_320.pt") 

    if os.path.exists(checkpoint_path):
        print(f"Resuming training from {checkpoint_path}...")

        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        start_epoch = checkpoint["epoch"] + 1
        last_epoch_loss = checkpoint.get("loss", 0.0)

        ema = EMA(model, decay=0.995)
        ema.shadow = checkpoint["ema_shadow"]
        #ema.shadow = {name: param.cpu() for name, param in checkpoint["ema_shadow"].items()}
        
        losses = checkpoint["training_losses"]
            
        print(f"Successfully restored. Resuming at epoch {start_epoch}.")

    else:
        print("No checkpoint found. Starting from scratch...")
        ema = EMA(model, decay=0.995)
        start_epoch = 1
        last_epoch_loss = 0
        losses = []


    # model.eval()
    # ema.apply_shadow(model)
    # hiphop_audio = sample_audio(device, torch_dataset, model, vocoder, target_genre_id=HIP_HOP_ID, null_class_id=NULL_CLASS_ID)

    # random_genre = random.randint(0, len(genres_feature.names) - 1)
    # random_audio = sample_audio(device, torch_dataset, model, vocoder, target_genre_id=random_genre, null_class_id=NULL_CLASS_ID)
    # sf.write(os.path.join(sample_dir, f"sample_epoch_hip_hop_test.wav"), hiphop_audio, SAMPLE_RATE)
    # sf.write(os.path.join(sample_dir, f"sample_epoch_{genres_feature.names[random_genre]}_test.wav"), random_audio, SAMPLE_RATE)
    # ema.restore(model)


    model.train()

    print("Starting training...")
    for epoch in range(start_epoch, EPOCHS+1):
        total_loss = 0
        for batch in tqdm(dataloader, desc=f"Epoch: {epoch} | Last epoch loss: {last_epoch_loss:.5f}"):
            
            optimizer.zero_grad()
            t = torch.randint(0, T, (batch["spec"].shape[0],), device=device).long()
            
            genre_ids = batch["genre_id"].to(device)
            dropout_mask = torch.rand(genre_ids.shape[0], device=device) < 0.125
            genre_ids[dropout_mask] = NULL_CLASS_ID

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                loss = get_loss(model, batch["spec"], t, genre_ids, device=device)
            
            loss.backward()
            optimizer.step()
            ema.update(model)
            
            total_loss += loss.item()

            
        losses.append(total_loss)
        last_epoch_loss = total_loss
        
        if epoch % 5 == 0:
            model.eval()
            print(f"Saving and sampling...")
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'ema_shadow': ema.shadow,
                'loss': total_loss,
                'training_losses': losses
            }, os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch}.pt"))
            
            plot_loss(losses)
            
            ema.apply_shadow(model)
            hiphop_audio = sample_audio(device, torch_dataset, model, vocoder, target_genre_id=HIP_HOP_ID, null_class_id=NULL_CLASS_ID)
            
            random_genre = random.randint(0, len(genres_feature.names) - 1)
            random_audio = sample_audio(device, torch_dataset, model, vocoder, target_genre_id=random_genre, null_class_id=NULL_CLASS_ID)
            ema.restore(model)
            
            sf.write(os.path.join(sample_dir, f"sample_epoch_hip_hop_{epoch}.wav"), hiphop_audio, SAMPLE_RATE)
            sf.write(os.path.join(sample_dir, f"sample_epoch_{genres_feature.names[random_genre]}_{epoch}.wav"), random_audio, SAMPLE_RATE)
            
            model.train()

            
    print(f"Epoch {epoch} | Current Loss: {last_epoch_loss:.5f}")
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'ema_shadow': ema.shadow,
        'loss': total_loss,
        'training_losses': losses
    }, os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch}.pt"))
    
    
if __name__ == "__main__":
    train()