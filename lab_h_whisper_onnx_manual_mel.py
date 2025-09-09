# lab_h_whisper_onnx_manual_mel.py
# End-to-end Whisper-base ONNX using manual log-mel that matches WhisperProcessor
# Usage:
#   python lab_h_whisper_onnx_manual_mel.py --wav output.wav --onnx_dir onnx_whisper_base

import os
import argparse
import numpy as np
import soundfile as sf
import librosa
import onnxruntime as ort
from transformers import WhisperProcessor

def compute_logmel_whisper_manual(audio16: np.ndarray, sr: int = 16000):
    assert sr == 16000
    # exactly 30s, like HF
    target_len = sr * 30
    if audio16.shape[0] < target_len:
        audio16 = np.pad(audio16, (0, target_len - audio16.shape[0]), mode="constant")
    else:
        audio16 = audio16[:target_len]

    n_fft = 400
    hop = 160
    win = 400
    hann = np.hanning(win).astype(np.float32)

    # STFT with center=True, reflect pad
    D = librosa.stft(audio16, n_fft=n_fft, hop_length=hop, win_length=win,
                     window=hann, center=True, pad_mode="reflect")
    S = (np.abs(D) ** 2).astype(np.float32)  # power

    # Slaney mel
    mel_basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=80,
                                    fmin=0.0, fmax=8000.0, htk=False, norm="slaney").astype(np.float32)
    M = mel_basis @ S  # (80, T)
    M = np.maximum(M, 1e-10).astype(np.float32)
    M_log10 = np.log10(M, dtype=np.float32)

    # Whisper post-process: clamp to max-8, then (x+4)/4
    mmax = np.max(M_log10)
    M_log10 = np.maximum(M_log10, mmax - 8.0)
    M_feat = (M_log10 + 4.0) / 4.0

    # pad/truncate to 3000 frames
    out = np.zeros((1, 80, 3000), dtype=np.float32)
    T = min(3000, M_feat.shape[1])
    out[0, :, :T] = M_feat[:, :T]
    return out

def load_mono16(wav_path: str):
    y, sr = sf.read(wav_path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000, res_type="linear")
        sr = 16000
    return y.astype(np.float32), sr

def suppress_for_greedy(row, ids_to_block):
    row[ids_to_block] = -1e9

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--onnx_dir", required=True)
    ap.add_argument("--model_id", default="openai/whisper-base")
    args = ap.parse_args()

    ENC_PATH      = os.path.join(args.onnx_dir, "encoder_model.onnx")
    DEC_INIT_PATH = os.path.join(args.onnx_dir, "decoder_model.onnx")
    DEC_STEP_PATH = os.path.join(args.onnx_dir, "decoder_with_past_model.onnx")

    # audio -> manual mel
    audio, sr = load_mono16(args.wav)
    mel = compute_logmel_whisper_manual(audio, sr=sr)  # (1,80,3000) float32

    # tokenizer (for prompt & ids)
    proc = WhisperProcessor.from_pretrained(args.model_id)
    tok = proc.tokenizer

    # ids
    SOT    = tok.convert_tokens_to_ids("<|startoftranscript|>")
    EN     = tok.convert_tokens_to_ids("<|en|>")
    TRANS  = tok.convert_tokens_to_ids("<|transcribe|>")
    NOTS   = tok.convert_tokens_to_ids("<|notimestamps|>")
    EOT    = tok.eos_token_id
    ts_beg = getattr(tok, "timestamp_begin", 50364)
    vocab  = tok.vocab_size

    # prompt
    prompt = [SOT, EN, TRANS, NOTS]
    prompt_ids = np.array([prompt], dtype=np.int64)

    # ENCODER
    enc = ort.InferenceSession(ENC_PATH, providers=["CPUExecutionProvider"])
    enc_in_name = enc.get_inputs()[0].name
    enc_out = enc.run(None, {enc_in_name: mel})[0]  # (1,1500,512) float32

    # DECODER INIT (no past)
    dec_init = ort.InferenceSession(DEC_INIT_PATH, providers=["CPUExecutionProvider"])
    feeds_init = {}
    for inp in dec_init.get_inputs():
        n = inp.name
        if "input_ids" in n:
            feeds_init[n] = prompt_ids
        elif "encoder" in n and "hidden" in n:
            feeds_init[n] = enc_out.astype("float32")
        elif n == "attention_mask":
            feeds_init[n] = np.ones((1, prompt_ids.shape[1]), dtype=np.int64)
        elif "encoder_attention_mask" in n:
            feeds_init[n] = np.ones((enc_out.shape[0], enc_out.shape[1]), dtype=np.int64)

    outs_init = dec_init.run(None, feeds_init)
    outinfo_init = dec_init.get_outputs()
    logits_idx = next(i for i,o in enumerate(outinfo_init) if "logits" in o.name)

    # split presents
    all_present = {o.name: arr for arr,o in zip(outs_init, outinfo_init) if o.name.startswith("present.")}
    present_enc = {k:v for k,v in all_present.items() if ".encoder." in k}
    present_dec = {k:v for k,v in all_present.items() if ".decoder." in k}

    # first next id (suppress timestamps + prompt tokens)
    row = outs_init[logits_idx][0, -1, :].astype(np.float32)
    to_block = np.arange(ts_beg, vocab, dtype=np.int64)
    for t in [SOT, EN, TRANS, NOTS]:
        if 0 <= t < vocab: row[t] = -1e9
    row[to_block] = -1e9
    next_id = int(np.argmax(row))
    tokens = prompt + [next_id]

    # DECODER STEP (with past)
    dec_step = ort.InferenceSession(DEC_STEP_PATH, providers=["CPUExecutionProvider"])
    MAX_NEW = 64

    for _ in range(MAX_NEW):
        feeds = {}
        for inp in dec_step.get_inputs():
            n = inp.name
            if "input_ids" in n:
                feeds[n] = np.array([[tokens[-1]]], dtype=np.int64)
            elif n.startswith("past_key_values."):
                pname = n.replace("past_key_values", "present")
                feeds[n] = (present_enc.get(pname, present_dec.get(pname))).astype("float32")
            elif "encoder" in n and "hidden" in n:
                feeds[n] = enc_out.astype("float32")
            elif n == "attention_mask":
                feeds[n] = np.ones((1,1), dtype=np.int64)
            elif "encoder_attention_mask" in n:
                feeds[n] = np.ones((enc_out.shape[0], enc_out.shape[1]), dtype=np.int64)

        outs = dec_step.run(None, feeds)
        outinfo = dec_step.get_outputs()
        logits_idx2 = next(i for i,o in enumerate(outinfo) if "logits" in o.name)
        logits_row = outs[logits_idx2][0, -1, :].astype(np.float32)

        # update decoder cache only
        present_dec = {o.name: arr for arr,o in zip(outs, outinfo)
                       if o.name.startswith("present.") and ".decoder." in o.name}

        # suppress timestamps + prompt tokens each step
        logits_row[to_block] = -1e9
        for t in [SOT, EN, TRANS, NOTS]:
            if 0 <= t < vocab: logits_row[t] = -1e9

        nid = int(np.argmax(logits_row))
        tokens.append(nid)
        if EOT is not None and nid == EOT:
            break

    text = tok.decode(tokens, skip_special_tokens=True)
    print("TEXT:", repr(text))

if __name__ == "__main__":
    main()
