# import os
# import torch
# import torchaudio
# import torchaudio.transforms as TAT
# import random
# from datasets import load_dataset
# from tqdm import tqdm

# def extract_real_audio_for_fad(hf_dataset, genres_feature, num_samples=100, save_dir="testing/random_real_songs"):
#     os.makedirs(save_dir, exist_ok=True)
    
#     TARGET_SR = 24000
#     # Match (640 - 1) * 256
#     MAX_SAMPLES = 163584 
    
#     total_songs = len(hf_dataset)
#     random_indices = random.sample(range(total_songs), num_samples)
    
#     print(f"Extracting {num_samples} real audio samples to '{save_dir}'...")
    
#     for i, idx in enumerate(tqdm(random_indices)):
#         item = hf_dataset[idx]
        
#         waveform = torch.tensor(item["audio"]["array"], dtype=torch.float32)
#         native_sr = item["audio"]["sampling_rate"]

#         if waveform.ndim == 1:
#             waveform = waveform.unsqueeze(0)
#         if waveform.shape[0] > 1:
#             waveform = waveform.mean(dim=0, keepdim=True)

#         if native_sr != TARGET_SR:
#             waveform = TAT.Resample(native_sr, TARGET_SR)(waveform)

#         actual_samples = waveform.shape[1]
        
#         if actual_samples < MAX_SAMPLES:
#             # Pad if too short
#             waveform = torch.nn.functional.pad(waveform, (0, MAX_SAMPLES - actual_samples))
#         else:
#             max_start = actual_samples - MAX_SAMPLES
#             start_idx = random.randint(0, max_start)
#             waveform = waveform[:, start_idx : start_idx + MAX_SAMPLES]

#         save_path = os.path.join(save_dir, f"real_sample_{i}_{genres_feature.names[item['genres'][0]] if item['genres'] else 'null'}.wav")
#         torchaudio.save(save_path, waveform, TARGET_SR)

# if __name__ == "__main__":
#     print("Loading HF dataset...")
#     dataset = load_dataset("benjamin-paine/free-music-archive-medium", split="train")
#     genres_feature = dataset.features["genres"].feature
#     extract_real_audio_for_fad(dataset, genres_feature, num_samples=100)


import os
import torch
import torchaudio
import torchaudio.transforms as TAT
import random
from datasets import load_dataset
from tqdm import tqdm

def extract_genre_audio_for_fad(hf_dataset, target_genre_id, num_samples=100, save_dir="testing/rap_real_songs"):

    os.makedirs(save_dir, exist_ok=True)
    
    TARGET_SR = 24000
    MAX_SAMPLES = 163584 
    
    print(f"Filtering dataset for Genre ID {target_genre_id}...")
    genre_dataset = hf_dataset.filter(lambda x: target_genre_id in x["genres"])
    
    total_songs = len(genre_dataset)
    print(f"Found {total_songs} tracks matching genre {target_genre_id}.")
    
    actual_samples_to_pull = min(num_samples, total_songs)
    random_indices = random.sample(range(total_songs), actual_samples_to_pull)
    
    print(f"Extracting {actual_samples_to_pull} real audio samples to '{save_dir}'...")
    
    for i, idx in enumerate(tqdm(random_indices)):
        item = genre_dataset[idx]
        
        waveform = torch.tensor(item["audio"]["array"], dtype=torch.float32)
        native_sr = item["audio"]["sampling_rate"]

        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if native_sr != TARGET_SR:
            waveform = TAT.Resample(native_sr, TARGET_SR)(waveform)

        actual_samples = waveform.shape[1]
        
        if actual_samples < MAX_SAMPLES:
            waveform = torch.nn.functional.pad(waveform, (0, MAX_SAMPLES - actual_samples))
        else:
            max_start = actual_samples - MAX_SAMPLES
            start_idx = random.randint(0, max_start)
            waveform = waveform[:, start_idx : start_idx + MAX_SAMPLES]

        save_path = os.path.join(save_dir, f"real_hiphop_{i:03d}.wav")
        torchaudio.save(save_path, waveform, TARGET_SR)

if __name__ == "__main__":
    print("Loading HF dataset...")
    dataset = load_dataset("benjamin-paine/free-music-archive-medium", split="train")
    
    HIP_HOP_ID = 70
    extract_genre_audio_for_fad(
        dataset, 
        target_genre_id=HIP_HOP_ID, 
        num_samples=100, 
    )