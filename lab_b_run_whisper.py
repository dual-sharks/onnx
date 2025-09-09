import numpy as np
import soundfile as sf
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration

AUDIO_PATH = "output.wav"


audio, sr = sf.read(AUDIO_PATH)
if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
inputs = processor(audio, sampling_rate = sr, return_tensors = "pt")
input_features = inputs.input_features

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny").to(device)

forced_decoder_ids = processor.get_decoder_prompt_ids(language="en", task="transcribe")
input_features = inputs.input_features.to(device) 
pred_ids = model.generate(input_features, forced_decoder_ids=forced_decoder_ids, max_new_tokens= 64, do_sample=False)

text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
print("TRANSCRIPT:", text)

first10 = pred_ids[0, :10].tolist()
print("FIRST 10 TOKEN IDS:", first10)
print("FIRST 10 TOKENS:", [processor.tokenizer.decode([t]) for t in first10])