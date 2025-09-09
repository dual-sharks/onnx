import numpy as np
import soundfile as sf
from transformers import WhisperProcessor

AUDIO_PATH = "output.wav"
audio, sr = sf.read(AUDIO_PATH)
if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
inputs = processor(audio, sampling_rate = sr, return_tensors = "np")
mel = inputs.input_features
print(mel.dtype, mel.shape)

