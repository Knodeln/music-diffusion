import torch
import torchaudio
import os
from transformers import AutoProcessor, ClapModel

def calculate_clap_directory(generated_dir, target_genre_text):
    print("Loading LAION CLAP model...")
    processor = AutoProcessor.from_pretrained("laion/clap-htsat-unfused")
    clap_model = ClapModel.from_pretrained("laion/clap-htsat-unfused")
    
    scores = []
    
    text_prompt = [f"A {target_genre_text} music track"]
    
    print(f"Evaluating alignment with text: '{text_prompt[0]}'")
    
    for filename in os.listdir(generated_dir):
        if filename.endswith(".wav"):
            filepath = os.path.join(generated_dir, filename)
            
            audio, sr = torchaudio.load(filepath)
            if sr != 48000:
                audio = torchaudio.functional.resample(audio, orig_freq=sr, new_freq=48000)

            audio = audio.squeeze()
            inputs = processor(
                text=text_prompt, 
                audio=audio, 
                return_tensors="pt", 
                padding=True, 
                sampling_rate=48000
            )
            
            with torch.no_grad():
                outputs = clap_model(**inputs)
                
            score = outputs.logits_per_audio[0][0].item()
            scores.append(score)
            
    avg_score = sum(scores) / len(scores)
    
    print(f"Average CLAP Score for {target_genre_text}: {avg_score:.4f}")

if __name__ == "__main__":
    calculate_clap_directory("testing/rap_gen_songs_no_guide", "Hip-Hop")