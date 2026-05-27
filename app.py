import torch
import torchaudio
import torchaudio.transforms as TAT
import bigvgan
import soundfile as sf
import os
import random
import re
import gradio as gr

from models import SimpleUnet, EMA
from utils import FMADataset, NULL_CLASS_ID, sample_audio, collate_fn
from datasets import load_dataset

print("Loading models and dataset...")
device = "cuda" if torch.cuda.is_available() else "cpu"


checkpoint_dir = "checkpoints"
sample_dir = "testing/web_gen_songs"
real_sample_dir = "testing/web_real_songs"


archive_gen_dir = "testing/random_gen_songs"
archive_real_dir = "testing/random_real_songs"

for d in [sample_dir, real_sample_dir, archive_gen_dir, archive_real_dir]:
    os.makedirs(d, exist_ok=True)

SAMPLE_RATE = 24000
MAX_SAMPLES = 163584 
HIP_HOP_ID = 70

dataset = load_dataset("benjamin-paine/free-music-archive-medium", split="train")
genres_feature = dataset.features["genres"].feature

vocoder = bigvgan.BigVGAN.from_pretrained('nvidia/bigvgan_24khz_100band')
vocoder.remove_weight_norm()
vocoder.eval().to('cpu')

model = SimpleUnet()
model.to(device)
checkpoint_path = os.path.join(checkpoint_dir, "checkpoint_epoch_340.pt")

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    ema = EMA(model, decay=0.995)
    ema.shadow = checkpoint["ema_shadow"]
    ema.apply_shadow(model)
    model.eval()
    print("Successfully restored loaded model.")
else:
    raise FileNotFoundError("Checkpoint not found! Make sure the path is correct.")

torch_dataset = FMADataset(dataset, sample_rate=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=100, spec_frames=640)

def get_wav_files(directory):
    if not os.path.exists(directory):
        return []
    return sorted([f for f in os.listdir(directory) if f.endswith('.wav')])

def get_real_sample(genre_id, safe_genre_name):
    print(f"Extracting real sample for Genre ID {genre_id}...")
    
    genre_dataset = dataset.filter(lambda x: genre_id in x["genres"])
    total_songs = len(genre_dataset)
    
    if total_songs == 0:
        return None 
        
    random_idx = random.randint(0, total_songs - 1)
    item = genre_dataset[random_idx]
    
    waveform = torch.tensor(item["audio"]["array"], dtype=torch.float32)
    native_sr = item["audio"]["sampling_rate"]

    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if native_sr != SAMPLE_RATE:
        waveform = TAT.Resample(native_sr, SAMPLE_RATE)(waveform)

    actual_samples = waveform.shape[1]
    if actual_samples < MAX_SAMPLES:
        waveform = torch.nn.functional.pad(waveform, (0, MAX_SAMPLES - actual_samples))
    else:
        max_start = actual_samples - MAX_SAMPLES
        start_idx = random.randint(0, max_start)
        waveform = waveform[:, start_idx : start_idx + MAX_SAMPLES]

    real_filename = f"real_sample_{random.randint(1000, 9999)}_{safe_genre_name}.wav"
    save_path = os.path.join(real_sample_dir, real_filename)
    torchaudio.save(save_path, waveform, SAMPLE_RATE)
    
    return save_path

def generate_and_compare(genre_dropdown):
    print(f"\n--- Processing request for: {genre_dropdown} ---")
    
    try:
        genre_id = genres_feature.names.index(genre_dropdown)
    except ValueError:
        genre_id = HIP_HOP_ID # Fallback
    
    safe_genre_name = re.sub(r'[<>:"/\\|?*]', '_', genre_dropdown)

    print("Generating track...")
    with torch.no_grad():
        random_audio = sample_audio(
            device, torch_dataset, model, vocoder, 
            target_genre_id=genre_id, null_class_id=NULL_CLASS_ID, w=1.0
        )
    
    generated_filename = f"gen_sample_{random.randint(1000, 9999)}_{safe_genre_name}.wav"
    generated_path = os.path.join(sample_dir, generated_filename)
    sf.write(generated_path, random_audio, SAMPLE_RATE)

    real_path = get_real_sample(genre_id, safe_genre_name)
    
    print("Done!")
    return generated_path, real_path

with gr.Blocks() as demo:
    gr.Markdown("# 🎵 Diffusion Music Generator")
    gr.Markdown("Demonstrating a custom BigVGAN + diffusion model trained on the Free Music Archive.")
    
    gr.Markdown("---")
    
    # --- Section 1: The Noise Process ---
    gr.Markdown("### 📉 The Diffusion Process")
    gr.Markdown("Listen to how the model sculpts pure Gaussian noise into structured music over 1000 timesteps.")
    with gr.Row():
        gr.Audio(value="noise_process_example/noise_1000.wav", label="Step 1000 (Pure Noise)", interactive=False)
        gr.Audio(value="noise_process_example/noise_300.wav", label="Step 300 (Partial Structure)", interactive=False)
        gr.Audio(value="noise_process_example/no_noise.wav", label="Step 0 (Noiseless)", interactive=False)

    gr.Markdown("---")
    gr.Markdown("### 🎧 Generate & Compare")
    gr.Markdown("Select a genre below. The model will generate a new track from scratch, and pull a real track of the same genre from the training data for comparison.")
    
    with gr.Row():
        with gr.Column(scale=1):
            genre_list = genres_feature.names
            genre_input = gr.Dropdown(choices=genre_list, value="Hip-Hop", label="Select Genre")
            generate_btn = gr.Button("Generate & Fetch", variant="primary")
            
        with gr.Column(scale=2):
            with gr.Row():
                gen_output = gr.Audio(label="🤖 Generated Audio", type="filepath", interactive=False)
                real_output = gr.Audio(label="🧑‍🎤 Real Audio (FMA Dataset)", type="filepath", interactive=False)

    generate_btn.click(
        fn=generate_and_compare, 
        inputs=genre_input, 
        outputs=[gen_output, real_output]
    )

    gr.Markdown("---")
    gr.Markdown("### 🗄️ Sample Archive")
    gr.Markdown("Browse and listen to previously generated tracks and extracted real samples from your local folders.")
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("#### 🤖 Pre-Generated Tracks")
            gen_files = get_wav_files(archive_gen_dir)
            gen_dropdown = gr.Dropdown(choices=gen_files, label="Select a generated file", value=gen_files[0] if gen_files else None)
            gen_archive_audio = gr.Audio(label="Playback", type="filepath", interactive=False)
            
            def load_gen_archive(filename):
                return os.path.join(archive_gen_dir, filename) if filename else None
                
            gen_dropdown.change(fn=load_gen_archive, inputs=gen_dropdown, outputs=gen_archive_audio)
            
        with gr.Column():
            gr.Markdown("#### 🧑‍🎤 Pre-Extracted Real Tracks")
            real_files = get_wav_files(archive_real_dir)
            real_dropdown = gr.Dropdown(choices=real_files, label="Select a real file", value=real_files[0] if real_files else None)
            real_archive_audio = gr.Audio(label="Playback", type="filepath", interactive=False)

            def load_real_archive(filename):
                return os.path.join(archive_real_dir, filename) if filename else None
                
            real_dropdown.change(fn=load_real_archive, inputs=real_dropdown, outputs=real_archive_audio)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True, theme=gr.themes.Monochrome())