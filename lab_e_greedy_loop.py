# lab_f_decoder_no_past_loop.py (only changes: MODEL_ID used below)

import os, numpy as np, soundfile as sf, onnxruntime as ort
from transformers import WhisperProcessor

MODEL_ID = "openai/whisper-base"
ONNX_DIR = "onnx_whisper_tiny_en"  # <- your folder with base ONNX files (adjust name)
ENC_PATH = os.path.join(ONNX_DIR, "encoder_model.onnx")
DEC_INIT_PATH = os.path.join(ONNX_DIR, "decoder_model.onnx")
AUDIO_PATH = "output.wav"

audio, sr = sf.read(AUDIO_PATH)
if audio.ndim > 1: audio = audio.mean(axis=1)

proc = WhisperProcessor.from_pretrained(MODEL_ID)
tok = proc.tokenizer
mel = proc(audio, sampling_rate=sr, return_tensors="np").input_features.astype("float32")

# suppress timestamps during free decode
ts_begin = getattr(tok, "timestamp_begin", None)
vocab_size = getattr(tok, "vocab_size", None)
suppress = set(range(ts_begin, vocab_size)) if (ts_begin is not None and vocab_size is not None) else set()

SOT = tok.convert_tokens_to_ids("<|startoftranscript|>")
forced_pairs = proc.get_decoder_prompt_ids(language="en", task="transcribe")
forced_ids = [tid for _, tid in forced_pairs]
nt = getattr(proc, "no_timestamps_token_id", None)
if nt is not None and nt not in forced_ids:
    forced_ids.append(nt)

# don’t re-emit control tokens during free decode
suppress.update([SOT] + forced_ids)

def pick_next(logits_row: np.ndarray) -> int:
    if suppress:
        logits_row[list(suppress)] = -1e9
    return int(np.argmax(logits_row))

enc = ort.InferenceSession(ENC_PATH, providers=["CPUExecutionProvider"])
enc_out = enc.run(None, {enc.get_inputs()[0].name: mel})[0]

dec = ort.InferenceSession(DEC_INIT_PATH, providers=["CPUExecutionProvider"])

tokens = [SOT] + forced_ids
EOS = tok.eos_token_id
for _ in range(64):
    input_ids = np.array([tokens], dtype=np.int64)
    feeds = {}
    for inp in dec.get_inputs():
        name = inp.name
        if "input_ids" in name:
            feeds[name] = input_ids
        elif "encoder" in name and "hidden" in name:
            feeds[name] = enc_out.astype("float32")
        elif name == "attention_mask":
            feeds[name] = np.ones((1, input_ids.shape[1]), dtype=np.int64)
        elif "encoder_attention_mask" in name:
            feeds[name] = np.ones((enc_out.shape[0], enc_out.shape[1]), dtype=np.int64)

    outs = dec.run(None, feeds)
    outinfo = dec.get_outputs()
    li = next(i for i,o in enumerate(outinfo) if "logits" in o.name)
    logits_row = outs[li][0, -1, :]

    next_id = pick_next(logits_row)
    tokens.append(next_id)
    if EOS is not None and next_id == EOS:
        break

text = tok.decode(tokens, skip_special_tokens=True)
print("TEXT SO FAR:", text)
