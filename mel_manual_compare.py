# mel_manual_compare.py
# Manual Whisper log-mel to match WhisperProcessor(input_features)
# Usage:
#   python mel_manual_compare.py --wav output.wav --out_dir . --model_id openai/whisper-base

import os
import json
import argparse
import numpy as np
import soundfile as sf
import librosa
from transformers import WhisperProcessor

def load_audio_mono_16k(path: str):
    y, sr = sf.read(path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000, res_type="linear")
        sr = 16000
    if y.dtype != np.float32:
        y = y.astype(np.float32)
    return y, sr

def whisper_postprocess_log10(mel_log10: np.ndarray) -> np.ndarray:
    """
    Whisper’s feature pipeline:
      mel_log10 = log10( mel_energy )
      mel_log10 = maximum(mel_log10, max(mel_log10) - 8)
      mel_feat  = (mel_log10 + 4) / 4
    """
    mmax = np.max(mel_log10)
    mel_log10 = np.maximum(mel_log10, mmax - 8.0)
    mel_feat = (mel_log10 + 4.0) / 4.0
    return mel_feat

def compute_logmel_whisper_manual(audio16: np.ndarray, sr: int = 16000):
    """
    Parameters to mirror WhisperProcessor:
      - n_fft=400, win_length=400, hop_length=160
      - window = Hann(400) (fftbins=True)
      - center=True, pad_mode='reflect'
      - power = |STFT|**2
      - mel filter: Slaney, htk=False, n_mels=80, fmin=0, fmax=8000
      - log10 with floor 1e-10
      - clamp to max-8, then (x+4)/4
      - output is (1,80,3000)
    """
    assert sr == 16000
    # force exactly 30 s like WhisperProcessor
    target_len = sr * 30
    if audio16.shape[0] < target_len:
        audio16 = np.pad(audio16, (0, target_len - audio16.shape[0]), mode="constant")
    else:
        audio16 = audio16[:target_len]

    n_fft = 400
    hop = 160
    win = 400

    hann = np.hanning(win).astype(np.float32)

    # STFT (center=True reflect pad)
    D = librosa.stft(
        audio16, n_fft=n_fft, hop_length=hop, win_length=win,
        window=hann, center=True, pad_mode="reflect"
    )  # (201, T)
    S = (np.abs(D) ** 2).astype(np.float32)  # power

    # Slaney mel (matches HF)
    mel_basis = librosa.filters.mel(
        sr=sr, n_fft=n_fft, n_mels=80,
        fmin=0.0, fmax=8000.0,
        htk=False, norm="slaney"
    ).astype(np.float32)  # (80, 201)

    M = mel_basis @ S  # (80, T)
    # log10 + floor
    M = np.maximum(M, 1e-10)
    M_log10 = np.log10(M).astype(np.float32)

    # Whisper post-processing to match processor
    M_feat = whisper_postprocess_log10(M_log10).astype(np.float32)

    # pad/truncate to 3000
    T = M_feat.shape[1]
    out = np.zeros((1, 80, 3000), dtype=np.float32)
    out[0, :, :min(3000, T)] = M_feat[:, :min(3000, T)]
    return out, hann, mel_basis, M_log10  # return also raw log10 for inspection

def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--model_id", default="openai/whisper-base")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    y, sr = load_audio_mono_16k(args.wav)

    # Manual (Whisper-processed) features
    mel_manual, hann, mel_basis, mel_log10_raw = compute_logmel_whisper_manual(y, sr=sr)
    np.save(os.path.join(args.out_dir, "mel_manual.npy"), mel_manual)
    np.save(os.path.join(args.out_dir, "hann_400.npy"), hann)
    np.save(os.path.join(args.out_dir, "mel_basis_80x201.npy"), mel_basis)
    np.save(os.path.join(args.out_dir, "mel_log10_raw.npy"), mel_log10_raw[None, ...])  # (1,80,T)

    # Processor reference
    proc = WhisperProcessor.from_pretrained(args.model_id)
    mel_proc = proc(y, sampling_rate=sr, return_tensors="np").input_features.astype("float32")
    np.save(os.path.join(args.out_dir, "mel_proc.npy"), mel_proc)

    # Stats + diff
    print(f"mel_manual saved {mel_manual.shape} float32 | stats: "
          f"min={mel_manual.min():.4f} max={mel_manual.max():.4f} mean={mel_manual.mean():.4f}")
    print(f"mel_proc   saved {mel_proc.shape} float32 | stats: "
          f"min={mel_proc.min():.4f} max={mel_proc.max():.4f} mean={mel_proc.mean():.4f}")
    diff = np.abs(mel_proc - mel_manual).mean()
    print(f"[compare] |mel_proc - mel_manual| mean = {diff:.6f}")

    meta = {
        "librosa_version": librosa.__version__,
        "sr": 16000,
        "target_seconds": 30,
        "stft": {
            "n_fft": 400, "win_length": 400, "hop_length": 160,
            "window": "hann(np.hanning, fftbins=True)",
            "center": True, "pad_mode": "reflect", "power": 2.0
        },
        "mel": {"n_mels": 80, "fmin": 0.0, "fmax": 8000.0, "htk": False, "norm": "slaney"},
        "log10": {"floor": 1e-10},
        "postprocess": "m = max(m, max(m)-8); out = (m + 4)/4",
        "output_shape": [1, 80, 3000]
    }
    with open(os.path.join(args.out_dir, "mel_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("Saved hann_400.npy, mel_basis_80x201.npy, mel_log10_raw.npy, mel_meta.json")

if __name__ == "__main__":
    run()
