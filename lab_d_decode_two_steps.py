import os, numpy as np, soundfile as sf, onnxruntime as ort
from transformers import WhisperProcessor

# === paths ===
ONNX_DIR = "onnx_whisper_tiny_en"  # folder with encoder_model.onnx, decoder_model.onnx, decoder_with_past_model.onnx
ENC_PATH = os.path.join(ONNX_DIR, "encoder_model.onnx")
DEC_INIT_PATH = os.path.join(ONNX_DIR, "decoder_model.onnx")             # first step (no past)
DEC_STEP_PATH = os.path.join(ONNX_DIR, "decoder_with_past_model.onnx")   # subsequent steps
AUDIO_PATH = "output.wav"  # your 16k mono wav from earlier

# === helper: build a dict for feeding decoder_model.onnx robustly ===
def build_init_decoder_inputs(dec_sess, input_ids, enc_out):
    feeds = {}
    for inp in dec_sess.get_inputs():
        name, shape, dtype = inp.name, inp.shape, inp.type
        if "input_ids" in name:
            feeds[name] = input_ids.astype(np.int64)
        elif "encoder" in name and "hidden" in name:
            feeds[name] = enc_out.astype(np.float32)
        elif "encoder_attention_mask" in name:
            feeds[name] = np.ones((enc_out.shape[0], enc_out.shape[1]), dtype=np.int64)
        elif name == "attention_mask":        # some exports ask for this too
            feeds[name] = np.ones((input_ids.shape[0], input_ids.shape[1]), dtype=np.int64)
        # if your export has optional cache inputs on the init graph, we skip them; ORT will use empty past internally
    return feeds

# === helper: map present.* outputs -> past_key_values.* inputs for with_past graph ===
def map_present_to_past(dec_step_sess, present_outputs):
    mapping = {}
    # Build a name->ndarray dict for outputs
    present_by_name = {o.name: None for o in dec_step_sess.get_outputs()}
    # We will actually fill from the init decoder outputs passed into this helper
    def fill_present_dict(outputs, sess):
        # outputs is a list aligned to sess.get_outputs()
        for arr, outinfo in zip(outputs, sess.get_outputs()):
            present_by_name[outinfo.name] = arr
    return mapping, present_by_name, fill_present_dict

# === load audio -> mel ===
audio, sr = sf.read(AUDIO_PATH)
if audio.ndim > 1:
    audio = audio.mean(axis=1)

proc = WhisperProcessor.from_pretrained("openai/whisper-tiny.en")

mel = proc(audio, sampling_rate=sr, return_tensors="np").input_features.astype("float32")  # (1,80,3000)

# === run encoder ===
enc_sess = ort.InferenceSession(ENC_PATH, providers=["CPUExecutionProvider"])
enc_in = {enc_sess.get_inputs()[0].name: mel}
enc_out_list = enc_sess.run(None, enc_in)
enc_out = enc_out_list[0]  # (1, 1500, 512)
print("Encoder out:", enc_out.shape)

# === build initial prompt tokens ===
forced = proc.get_decoder_prompt_ids(language="en", task="transcribe")  # list of [position, token_id]
prompt_ids = np.array([[tok_id for _, tok_id in forced]], dtype=np.int64)  # shape (1, T)
print("Prompt shape:", prompt_ids.shape, "first few ids:", prompt_ids[0, :6].tolist())

# === step 1: decoder_model.onnx (no past) ===
dec_init_sess = ort.InferenceSession(DEC_INIT_PATH, providers=["CPUExecutionProvider"])

# Inspect outputs to know which ones are logits vs present.*
dec_init_outinfo = dec_init_sess.get_outputs()
logits_index = next(i for i, o in enumerate(dec_init_outinfo) if "logits" in o.name)
feeds_init = build_init_decoder_inputs(dec_init_sess, prompt_ids, enc_out)
dec_init_outs = dec_init_sess.run(None, feeds_init)
logits = dec_init_outs[logits_index]  # (1, T, vocab)
next_id = int(np.argmax(logits[0, -1, :]))
print("STEP 1 NEXT TOKEN ID:", next_id, "TEXT:", proc.tokenizer.decode([next_id]))

# === prepare for step 2: decoder_with_past ===
dec_step_sess = ort.InferenceSession(DEC_STEP_PATH, providers=["CPUExecutionProvider"])

# Build a dict of present arrays by name using the init decoder outputs
present_name_to_arr = {}
for arr, outinfo in zip(dec_init_outs, dec_init_outinfo):
    if outinfo.name.startswith("present."):
        present_name_to_arr[outinfo.name] = arr

# Build feeds for with_past graph:
feeds_step = {}
for inp in dec_step_sess.get_inputs():
    name = inp.name
    if "input_ids" in name:
        feeds_step[name] = np.array([[next_id]], dtype=np.int64)  # shape (1,1)
    elif name.startswith("past_key_values."):
        # turn "past_key_values.X.decoder.key" into "present.X.decoder.key"
        present_name = name.replace("past_key_values", "present")
        feeds_step[name] = present_name_to_arr[present_name].astype(np.float32)
    elif "encoder" in name and "hidden" in name:
        # Some with_past exports still want encoder states; if your graph doesn't, this code won't run.
        feeds_step[name] = enc_out.astype(np.float32)
    elif name == "attention_mask":
        feeds_step[name] = np.ones((1,1), dtype=np.int64)
    elif "encoder_attention_mask" in name:
        feeds_step[name] = np.ones((enc_out.shape[0], enc_out.shape[1]), dtype=np.int64)

# === step 2: run with_past ===
dec_step_outinfo = dec_step_sess.get_outputs()
logits_index2 = next(i for i, o in enumerate(dec_step_outinfo) if "logits" in o.name)
dec_step_outs = dec_step_sess.run(None, feeds_step)
logits2 = dec_step_outs[logits_index2]  # (1,1,vocab)
next_id2 = int(np.argmax(logits2[0, -1, :]))
print("STEP 2 NEXT TOKEN ID:", next_id2, "TEXT:", proc.tokenizer.decode([next_id2]))
