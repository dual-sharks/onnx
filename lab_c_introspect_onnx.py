import os, numpy as np, soundfile as sf, onnxruntime as ort
from transformers import WhisperProcessor


ONNX_DIR = "onnx_whisper_tiny_en"  
ENC_PATH = os.path.join(ONNX_DIR, "encoder_model.onnx")
DEC_PATH = os.path.join(ONNX_DIR, "decoder_with_past_model.onnx")  # change if your file is named differently

AUDIO_PATH = "output.wav"  # your 16k mono wav from earlier

def list_ios(session, title):
    print(f"\n== {title} ==")
    print("Providers:", session.get_providers())
    print("-- Inputs --")
    for i, inp in enumerate(session.get_inputs()):
        print(f"{i:2d}: name={inp.name} shape={inp.shape} type={inp.type}")
    print("-- Outputs --")
    for i, out in enumerate(session.get_outputs()):
        print(f"{i:2d}: name={out.name} shape={out.shape} type={out.type}")

# 1) Inspect encoder/decoder I/O
enc_sess = ort.InferenceSession(ENC_PATH, providers=["CPUExecutionProvider"])
list_ios(enc_sess, "ENCODER")

dec_sess = ort.InferenceSession(DEC_PATH, providers=["CPUExecutionProvider"])
list_ios(dec_sess, "DECODER_WITH_PAST")

# 2) Run encoder once on a real mel to verify shapes
audio, sr = sf.read(AUDIO_PATH)
if audio.ndim > 1:
    audio = audio.mean(axis=1)
proc = WhisperProcessor.from_pretrained("openai/whisper-tiny.en")
mel = proc(audio, sampling_rate=sr, return_tensors="np").input_features.astype("float32")  # (1,80,3000)

inp_name = enc_sess.get_inputs()[0].name
outs = enc_sess.run(None, {inp_name: mel})
print("\nEncoder output tensor shapes:", [o.shape for o in outs])
