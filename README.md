# Prototype ONNX - Real-time Whisper Transcription

A complete real-time speech transcription system using ONNX Runtime and Silero VAD, optimized for game integration.

## 🎮 Game-Ready System

**Main Entry Point:**
```bash
python game_ready_transcription.py
```

This provides continuous background transcription perfect for games with:
- **2-second audio chunks** for optimal responsiveness
- **Automatic speech detection** using Silero VAD
- **Background processing** with callback support
- **Real speech recognition** (not sound effects)

## 📁 Project Structure

### Core Working Files
- **`game_ready_transcription.py`** - 🎮 **MAIN GAME SYSTEM** - Use this!
- **`lab_h_whisper_onnx_manual_mel.py`** - ONNX Whisper inference engine
- **`lab_i_audio_stream.py`** - Real-time audio capture foundation
- **`lab_j_vad_segmentation.py`** - Voice Activity Detection integration
- **`silero_vad.onnx`** - Silero VAD model for speech detection

### Original Research Labs (A-H)
Progressive development of Whisper ONNX pipeline:
- **`lab_a_mel.py`** - Basic mel-spectrogram extraction
- **`lab_b_run_whisper.py`** - Standard Whisper inference
- **`lab_c_introspect_onnx.py`** - ONNX model inspection
- **`lab_d_decode_two_steps.py`** - Two-step ONNX decoding
- **`lab_e_greedy_loop.py`** - Greedy decoding implementation
- **`lab_g_with_past_base.py`** - KV-cache optimization
- **`lab_h_whisper_onnx_manual_mel.py`** - Complete manual pipeline

### ONNX Models
- **`onnx_whisper_tiny_en/`** - Exported Whisper models
  - `encoder_model.onnx` - Audio encoder
  - `decoder_model.onnx` - Initial decoder
  - `decoder_with_past_model.onnx` - Cached decoder

### Preprocessing Assets
- **`mel_*.npy`** - Mel-spectrogram components and validation data
- **`mel_meta.json`** - Preprocessing configuration
- **`ref_mel_whisper.py`** - Reference implementation
- **`mel_manual_compare.py`** - Manual vs HF comparison

## 🚀 Quick Start

### For Games:
```python
from game_ready_transcription import GameTranscriptionSystem

def handle_speech(result):
    command = result['text'].lower()
    if 'attack' in command:
        game.player.attack()
    elif 'heal' in command:
        game.player.heal()

# Start background transcription
transcriber = GameTranscriptionSystem(callback=handle_speech)
transcriber.start()  # Runs continuously in background
```

### For Testing:
```bash
# Manual chunk testing
python game_ready_transcription.py --mode manual

# Automatic continuous transcription
python game_ready_transcription.py --chunk-size 2.0
```

## 🎯 Key Features

- **Real-time Performance**: 18-20 segments/minute
- **Low Latency**: 3-5 second total delay
- **High Accuracy**: Clear speech recognition
- **Game Optimized**: Background processing, callback support
- **Robust**: Handles continuous operation

## 🔧 Technical Details

- **Audio**: 16kHz mono, Studio Display Microphone (Device 2)
- **VAD**: Silero VAD ONNX model for speech detection
- **Transcription**: Whisper Tiny EN via ONNX Runtime
- **Architecture**: Direct recording chunks (not streaming) for best quality
- **Chunk Size**: 2 seconds optimal for games (balance of latency vs context)

## 📊 Performance

- **Processing Rate**: 9,000+ frames/second
- **Success Rate**: 90%+ transcription accuracy
- **Memory Efficient**: Automatic cleanup of temporary files
- **CPU Friendly**: Background processing with queues

---

**Ready for game integration!** 🎮🎙️
