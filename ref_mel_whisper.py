# mel_hf_decode_onnx.py
# Compute HF-compatible (WhisperProcessor) log-mel features in Python, then run ONNX encoder/decoder.

import os
import argparse
import numpy as np
import soundfile as sf
import onnxruntime as ort

# librosa is used to 1) resample and 2) build the Slaney mel filterbank exactly like WhisperProcessor
import librosa

from transformers import WhisperProcessor

# ---------- mel (HF-compatible) ----------
def compute_logmel_hf(audio_16k: np.ndarray, sr: int = 16000) -> np.ndarray:
    """
    Returns (1, 80, 3000) float32 log-mel in the same convention as WhisperProcessor:
      - n_fft=400, hop_length=160, win_length=400, window='hann'
      - center=True, pad_mode='reflect'
      - power=2.0
      - mel: n_mels=80, fmin=0, fmax=8000, htk=False, norm='slaney'
      - log: natural log, eps ~ 1e-10
      - then crop/pad to exactly 3000 frames
    """
    if audio_16k.ndim != 1:
        raise ValueError("audio_16k must be mono 1-D array")
    # librosa STFT with center=True does reflect-pad by n_fft//2 (200) on both sides
    n_fft = 400
    hop = 160
    win_length = 400
    S = librosa.feature.melspectrogram(
        y=audio_16k,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop,
        win_length=win_length,
        window="hann",
        center=True,
        pad_mode="reflect",
        power=2.0,
        n_mels=80,
        fmin=0.0,
        fmax=8000.0,
        htk=False,
        norm="slaney",
    )  # shape (80, T)

    # natural log
    S = np.log(np.maximum(S, 1e-10), dtype=np.float64)
    # enforce exactly 3000 frames
    T = S.shape[1]
    T_target = 3000
    if T < T_target:
        S_fix = np.zeros((80, T_target), dtype=np.float64)
        S_fix[:, :T] = S
        S = S_fix
    elif T > T_target:
        S = S[:, :T_target]

    # (1, 80, 3000), float32
    S = S.astype(np.float32, copy=False)[None, :, :]
    return S


def load_audio_16k(path: str) -> np.ndarray:
    audio, sr = sf.read(path, always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=16000, res_type="kaiser_best")
    # Whisper expects up to 30s; you can keep longer too, the encoder will just use 3000 frames of mel.
    return audio.astype(np.float32)


# ---------- ONNX helpers ----------
def find_io(mapping, name_contains):
    """Return first key in mapping whose name contains the substring."""
    for name, idx in mapping.items():
        if name_contains in name:
            return name, idx
    return None, None


def run_encoder(enc_sess: ort.InferenceSession, mel: np.ndarray) -> np.ndarray:
    # input name can vary (e.g., "input_features")
    enc_inputs = {inp.name: mel for inp in enc_sess.get_inputs()}
    outs = enc_sess.run(None, enc_inputs)
    # pick first output (usually last_hidden_state)
    return outs[0]  # (1, 1500, 512)


def greedy_decode_with_past(
    enc_out: np.ndarray,
    tok,
    proc: WhisperProcessor,
    dec_init_sess: ort.InferenceSession,
    dec_step_sess: ort.InferenceSession,
    max_new_tokens: int = 64,
):
    # Build forced prompt: <|sot|>, <|en|>, <|transcribe|>, <|notimestamps|>
    SOT = tok.convert_tokens_to_ids("<|startoftranscript|>")
    forced_pairs = proc.get_decoder_prompt_ids(language="en", task="transcribe")
    forced_ids = [tid for _, tid in forced_pairs]

    nt = getattr(proc, "no_timestamps_token_id", None)
    if nt is not None and nt not in forced_ids:
        forced_ids.append(nt)

    prompt = [SOT] + forced_ids
    prompt_ids = np.array([prompt], dtype=np.int64)  # (1, T_prompt)

    # Timestamp suppression set
    ts_begin = getattr(tok, "timestamp_begin", None)
    vocab_size = getattr(tok, "vocab_size", None)
    ts_suppress = set(range(ts_begin, vocab_size)) if (ts_begin is not None and vocab_size is not None) else set()

    def pick_next(logits_row: np.ndarray) -> int:
        if ts_suppress:
            logits_row[list(ts_suppress)] = -1e9
        return int(np.argmax(logits_row))

    # ---- init pass (decoder_model.onnx) ----
    feeds = {}
    for inp in dec_init_sess.get_inputs():
        name = inp.name
        if "input_ids" in name:
            feeds[name] = prompt_ids
        elif "encoder" in name and "hidden" in name:
            feeds[name] = enc_out.astype("float32")
        elif name == "attention_mask":
            feeds[name] = np.ones((1, prompt_ids.shape[1]), dtype=np.int64)
        elif "encoder_attention_mask" in name:
            feeds[name] = np.ones((enc_out.shape[0], enc_out.shape[1]), dtype=np.int64)  # (1, 1500)

    outs = dec_init_sess.run(None, feeds)
    outinfo = dec_init_sess.get_outputs()
    logits_idx = next(i for i, o in enumerate(outinfo) if "logits" in o.name)

    # split presents
    all_present = {o.name: arr for arr, o in zip(outs, outinfo) if o.name.startswith("present.")}
    present_enc = {k: v for k, v in all_present.items() if ".encoder." in k}
    present_dec = {k: v for k, v in all_present.items() if ".decoder." in k}

    first_logits = outs[logits_idx][0, -1, :]
    next_id = pick_next(first_logits)
    tokens = prompt + [next_id]

    # ---- step loop (decoder_with_past_model.onnx) ----
    EOS = tok.eos_token_id
    for _ in range(max_new_tokens):
        feeds = {}
        for inp in dec_step_sess.get_inputs():
            name = inp.name
            if "input_ids" in name:
                feeds[name] = np.array([[tokens[-1]]], dtype=np.int64)  # (1,1)
            elif name.startswith("past_key_values."):
                pname = name.replace("past_key_values", "present")
                feeds[name] = (present_enc.get(pname, present_dec.get(pname))).astype("float32")
            elif "encoder" in name and "hidden" in name:
                feeds[name] = enc_out.astype("float32")
            elif name == "attention_mask":
                feeds[name] = np.ones((1, 1), dtype=np.int64)
            elif "encoder_attention_mask" in name:
                feeds[name] = np.ones((enc_out.shape[0], enc_out.shape[1]), dtype=np.int64)

        outs = dec_step_sess.run(None, feeds)
        outinfo = dec_step_sess.get_outputs()
        logits_idx = next(i for i, o in enumerate(outinfo) if "logits" in o.name)
        logits_row = outs[logits_idx][0, -1, :]

        # update only decoder cache
        present_dec = {o.name: arr for arr, o in zip(outs, outinfo)
                       if o.name.startswith("present.") and ".decoder." in o.name}

        next_id = pick_next(logits_row)
        tokens.append(next_id)
        if EOS is not None and next_id == EOS:
            break

    text = tok.decode(tokens, skip_special_tokens=True)
    return text, tokens


def greedy_decode_merged(
    enc_out: np.ndarray,
    tok,
    proc: WhisperProcessor,
    dec_sess: ort.InferenceSession,
    max_new_tokens: int = 64,
):
    # Same prompt as above
    SOT = tok.convert_tokens_to_ids("<|startoftranscript|>")
    forced_pairs = proc.get_decoder_prompt_ids(language="en", task="transcribe")
    forced_ids = [tid for _, tid in forced_pairs]
    nt = getattr(proc, "no_timestamps_token_id", None)
    if nt is not None and nt not in forced_ids:
        forced_ids.append(nt)
    tokens = [SOT] + forced_ids
    prefix_len = len(tokens)

    # Timestamp suppression set
    ts_begin = getattr(tok, "timestamp_begin", None)
    vocab_size = getattr(tok, "vocab_size", None)
    ts_suppress = set(range(ts_begin, vocab_size)) if (ts_begin is not None and vocab_size is not None) else set()

    def pick_next(logits_row: np.ndarray) -> int:
        if ts_suppress:
            logits_row[list(ts_suppress)] = -1e9
        # also suppress the control prompt tokens to avoid re-emitting them
        for t in tokens[:prefix_len]:
            if 0 <= t < logits_row.size:
                logits_row[t] = -1e9
        return int(np.argmax(logits_row))

    EOS = tok.eos_token_id
    for _ in range(max_new_tokens):
        cur = np.array([tokens], dtype=np.int64)  # (1, T)
        feeds = {}
        for inp in dec_sess.get_inputs():
            name = inp.name
            if "input_ids" in name:
                feeds[name] = cur
            elif "encoder" in name and "hidden" in name:
                feeds[name] = enc_out.astype("float32")
            elif name == "attention_mask":
                feeds[name] = np.ones((1, cur.shape[1]), dtype=np.int64)
            elif "encoder_attention_mask" in name:
                feeds[name] = np.ones((enc_out.shape[0], enc_out.shape[1]), dtype=np.int64)

            elif name == "use_cache_branch":
                feeds[name] = np.array([False], dtype=bool)

            elif name.startswith("past_key_values."):
                # supply zeros just to satisfy shapes (ignored when use_cache_branch=False)
                if ".decoder." in name:
                    # [1, 8, T, 64] or [1,8,1,64]; we can give [1,8,1,64]
                    feeds[name] = np.zeros((1, 8, 1, 64), dtype=np.float32)
                else:
                    # encoder side: [1,8,1500,64]
                    feeds[name] = np.zeros((1, 8, enc_out.shape[1], 64), dtype=np.float32)

        outs = dec_sess.run(None, feeds)
        outinfo = dec_sess.get_outputs()
        logits_idx = next(i for i, o in enumerate(outinfo) if "logits" in o.name)
        logits = outs[logits_idx]
        row = logits[0, -1, :] if logits.ndim == 3 else logits[0, :]
        nxt = pick_next(row)
        tokens.append(int(nxt))
        if EOS is not None and nxt == EOS:
            break

    text = tok.decode(tokens, skip_special_tokens=True)
    return text, tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True, help="path to audio .wav")
    ap.add_argument("--onnx_dir", required=True, help="folder with encoder/decoder onnx files")
    ap.add_argument("--compare_processor", action="store_true", help="also compare to WhisperProcessor mels")
    ap.add_argument("--save_mel", default="mel_hf.npy", help="where to save (1,80,3000) mel")
    ap.add_argument("--max_new", type=int, default=64)
    args = ap.parse_args()

    # Paths
    enc_path = os.path.join(args.onnx_dir, "encoder_model.onnx")
    dec_init_path = os.path.join(args.onnx_dir, "decoder_model.onnx")
    dec_step_path = os.path.join(args.onnx_dir, "decoder_with_past_model.onnx")
    dec_merged_path = os.path.join(args.onnx_dir, "decoder_model_merged.onnx")

    # Audio -> 16 kHz
    audio16 = load_audio_16k(args.wav)

    # Our HF-compatible mel
    mel = compute_logmel_hf(audio16, sr=16000)  # (1, 80, 3000)
    np.save(args.save_mel, mel.astype(np.float32))
    print(f"mel_hf saved {mel.shape} float32 | stats: min={mel.min():.4f} max={mel.max():.4f} mean={mel.mean():.4f}")

    # Optional: compare with WhisperProcessor
    proc = WhisperProcessor.from_pretrained("openai/whisper-base")
    tok = proc.tokenizer

    if args.compare_processor:
        mel_proc = proc(audio16, sampling_rate=16000, return_tensors="np").input_features.astype("float32")
        np.save("mel_proc.npy", mel_proc)
        diff = np.abs(mel_proc - mel).mean()
        print(f"[compare] |mel_proc - mel_hf| mean = {diff:.6f}")

    # ONNX: encoder
    enc_sess = ort.InferenceSession(enc_path, providers=["CPUExecutionProvider"])
    enc_out = run_encoder(enc_sess, mel)  # (1, 1500, 512)

    # ONNX: decoder
    text = None
    if os.path.exists(dec_init_path) and os.path.exists(dec_step_path):
        dec_init = ort.InferenceSession(dec_init_path, providers=["CPUExecutionProvider"])
        dec_step = ort.InferenceSession(dec_step_path, providers=["CPUExecutionProvider"])
        text, tokens = greedy_decode_with_past(enc_out, tok, proc, dec_init, dec_step, max_new_tokens=args.max_new)
    elif os.path.exists(dec_merged_path):
        dec_merged = ort.InferenceSession(dec_merged_path, providers=["CPUExecutionProvider"])
        text, tokens = greedy_decode_merged(enc_out, tok, proc, dec_merged, max_new_tokens=args.max_new)
    else:
        raise FileNotFoundError("Could not find decoder_model.onnx + decoder_with_past_model.onnx OR decoder_model_merged.onnx")

    print("TEXT:", text)
    if len(tokens) >= 16:
        print("FIRST 16 TOKENS:", [tok.decode([t]) for t in tokens[:16]])


if __name__ == "__main__":
    main()
