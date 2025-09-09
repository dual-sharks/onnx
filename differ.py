import numpy as np
a = np.load("mel_ref.npy")
b = np.load("mel_proc.npy")
print("diff:", np.max(np.abs(a - b)), "mean:", np.mean(np.abs(a-b)))
