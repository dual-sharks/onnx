# lab_g_with_past_base.py
# Whisper-base ONNX: encoder -> decoder(no past) -> decoder(with past), greedy decode (timestamp-suppressed)

import os
import numpy as np
import soundfile as sf
import onnxruntime as ort
from transformers import WhisperProcessor

# ---- config ----
MODEL_ID = "openai/whisper-base"
ONNX_DIR = "onnx_whisper_tiny_en"  # <-- set to your Whisper-base ONNX folder
ENC_PATH = os.path.join(ONNX_DIR, "encoder_model.onnx")
DEC_INIT_PATH = os.path.join(ONNX_DIR, "decoder_model.onnx")
DEC_STEP_PATH = os.path.join(ONNX_DIR, "decoder_with_past_model.onnx")
AUDIO_PATH = "output.wav"  # 16 kHz mono WAV you used before

# ---- audio -> mel (Whisper front-end) ----
audio, sr = sf.read(AUDIO_PATH)
if audio.ndim > 1:
    audio = audio.mean(axis=1)

proc = WhisperProcessor.from_pretrained(MODEL_ID)
tok = proc.tokenizer
mel = proc(audio, sampling_rate=sr, return_tensors="np").input_features.astype("float32")  # (1,80,3000)
np.save("mel_proc.npy", mel.astype(np.float32))
print("mel_proc.npy saved", mel.shape, mel.dtype)

# ---- simple suppression: timestamps only during free decode ----
ts_begin = getattr(tok, "timestamp_begin", None)
vocab_size = getattr(tok, "vocab_size", None)
TS_SUPPRESS = set(range(ts_begin, vocab_size)) if (ts_begin is not None and vocab_size is not None) else set()

def pick_next_from_logits(logits_row: np.ndarray) -> int:
    if TS_SUPPRESS:
        logits_row[list(TS_SUPPRESS)] = -1e9
    return int(np.argmax(logits_row))

# ---- ENCODER ----
enc = ort.InferenceSession(ENC_PATH, providers=["CPUExecutionProvider"])
enc_out = enc.run(None, {enc.get_inputs()[0].name: mel})[0]  # (1, 1500, 512)

# ---- FULL PROMPT: <|sot|>, <|en|>, <|transcribe|>, <|notimestamps|> ----
SOT = tok.convert_tokens_to_ids("<|startoftranscript|>")
forced_pairs = proc.get_decoder_prompt_ids(language="en", task="transcribe")
forced_ids = [tid for _, tid in forced_pairs]
nt = getattr(proc, "no_timestamps_token_id", None)
if nt is not None and nt not in forced_ids:
    forced_ids.append(nt)
prompt = [SOT] + forced_ids
prompt_ids = np.array([prompt], dtype=np.int64)  # (1, T_prompt)

# ---- DECODER INIT (no past) -> logits + present.* ----
dec_init = ort.InferenceSession(DEC_INIT_PATH, providers=["CPUExecutionProvider"])

feeds_init = {}
for inp in dec_init.get_inputs():
    name = inp.name
    if "input_ids" in name:
        feeds_init[name] = prompt_ids
    elif "encoder" in name and "hidden" in name:
        feeds_init[name] = enc_out.astype("float32")
    elif name == "attention_mask":
        feeds_init[name] = np.ones((1, prompt_ids.shape[1]), dtype=np.int64)
    elif "encoder_attention_mask" in name:
        feeds_init[name] = np.ones((enc_out.shape[0], enc_out.shape[1]), dtype=np.int64)

outs_init = dec_init.run(None, feeds_init)
outinfo_init = dec_init.get_outputs()
logits_idx = next(i for i, o in enumerate(outinfo_init) if "logits" in o.name)

# split presents into encoder (static) vs decoder (dynamic)
all_present = {o.name: arr for arr, o in zip(outs_init, outinfo_init) if o.name.startswith("present.")}
present_enc = {k: v for k, v in all_present.items() if ".encoder." in k}  # static for the clip
present_dec = {k: v for k, v in all_present.items() if ".decoder." in k}  # updates each step

# first predicted token from init logits
first_logits = outs_init[logits_idx][0, -1, :]
next_id = pick_next_from_logits(first_logits)
tokens = prompt + [next_id]

# ---- DECODER WITH PAST loop ----
dec_step = ort.InferenceSession(DEC_STEP_PATH, providers=["CPUExecutionProvider"])
EOS = tok.eos_token_id
MAX_NEW = 64

for _ in range(MAX_NEW):
    feeds = {}
    for inp in dec_step.get_inputs():
        name = inp.name
        if "input_ids" in name:
            feeds[name] = np.array([[tokens[-1]]], dtype=np.int64)  # (1,1)
        elif name.startswith("past_key_values."):
            pname = name.replace("past_key_values", "present")
            feeds[name] = (present_enc.get(pname, present_dec.get(pname))).astype("float32")
        elif "encoder" in name and "hidden" in name:
            feeds[name] = enc_out.astype("float32")  # some exports still expect it
        elif name == "attention_mask":
            feeds[name] = np.ones((1, 1), dtype=np.int64)
        elif "encoder_attention_mask" in name:
            feeds[name] = np.ones((enc_out.shape[0], enc_out.shape[1]), dtype=np.int64)

    outs = dec_step.run(None, feeds)
    outinfo = dec_step.get_outputs()
    logits_idx2 = next(i for i, o in enumerate(outinfo) if "logits" in o.name)
    logits_row = outs[logits_idx2][0, -1, :]

    # update only decoder cache
    present_dec = {o.name: arr for arr, o in zip(outs, outinfo)
                   if o.name.startswith("present.") and ".decoder." in o.name}

    next_id = pick_next_from_logits(logits_row)
    tokens.append(next_id)
    if EOS is not None and next_id == EOS:
        break

text = tok.decode(tokens, skip_special_tokens=True)
print("TEXT SO FAR:", text)
print("FIRST 16 TOKENS:", [tok.decode([t]) for t in tokens[:16]])
