from frechet_audio_distance import FrechetAudioDistance

def calculate_fad():
    print("Loading VGGish feature extractor...")
    frechet = FrechetAudioDistance(
        model_name="vggish",
        use_pca=False, 
        use_activation=False,
        verbose=True
    )
    
    real_dir = "testing/rap_real_songs"
    generated_dir = "testing/rap_gen_songs"
    
    print(f"Calculating FAD between '{real_dir}' and '{generated_dir}'...")
    fad_score = frechet.score(real_dir, generated_dir)
    
    print(f"Final FAD Score: {fad_score:.4f}")

if __name__ == "__main__":
    calculate_fad()