# export_mel_assets.py
# Save hann(400) and Slaney mel(80x201) to raw .bin (float32 little-endian)
# Usage:
#   python export_mel_assets.py --out_dir mel_assets

import os
import argparse
import numpy as np
import librosa
import json

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="mel_assets")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--n_fft", type=int, default=400)
    ap.add_argument("--n_mels", type=int, default=80)
    ap.add_argument("--fmin", type=float, default=0.0)
    ap.add_argument("--fmax", type=float, default=8000.0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    hann = np.hanning(args.n_fft).astype(np.float32)  # length=400
    mel_basis = librosa.filters.mel(
        sr=args.sr, n_fft=args.n_fft, n_mels=args.n_mels,
        fmin=args.fmin, fmax=args.fmax, htk=False, norm="slaney"
    ).astype(np.float32)  # (80, 201)

    hann.tofile(os.path.join(args.out_dir, "hann_400.bin"))
    mel_basis.tofile(os.path.join(args.out_dir, "mel_80x201_slaney.bin"))

    meta = {
        "sr": args.sr,
        "n_fft": args.n_fft,
        "hop_length": 160,
        "win_length": 400,
        "window": "hann",
        "center": True,
        "pad_mode": "reflect",
        "mel": {"n_mels": args.n_mels, "fmin": args.fmin, "fmax": args.fmax, "htk": False, "norm": "slaney"},
        "postprocess": "log10 -> clamp to max-8 -> (x+4)/4",
        "mel_shape": [int(mel_basis.shape[0]), int(mel_basis.shape[1])],
        "dtype": "float32",
        "endianness": "little",
    }
    with open(os.path.join(args.out_dir, "mel_assets_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("Wrote:")
    print(" -", os.path.join(args.out_dir, "hann_400.bin"), f"({hann.shape[0]})")
    print(" -", os.path.join(args.out_dir, "mel_80x201_slaney.bin"), mel_basis.shape)
    print(" -", os.path.join(args.out_dir, "mel_assets_meta.json"))

if __name__ == "__main__":
    main()
