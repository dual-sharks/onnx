# C++ Implementation Guide for Real-time Whisper Transcription

This document provides a complete guide for implementing the Python prototype in C++/Unreal Engine.

## 🎯 System Overview

The Python prototype has proven a working architecture for real-time speech transcription:
```
Audio Capture → VAD Detection → Speech Segmentation → Whisper ONNX → Game Integration
```

## 📊 Performance Baseline (Python)

| Metric | Python Performance | C++ Target |
|--------|-------------------|------------|
| Total Latency | 6-65 seconds | 0.5-2 seconds |
| Chunk Processing | 10-15/minute | 30+/minute |
| Model Loading | 1-2s per call | 0.1s once |
| Memory Usage | High (subprocess) | Low (native) |
| CPU Usage | High (Python overhead) | Low (optimized) |

## 🔧 Core Components to Port

### 1. Audio Capture System
**Python Reference**: `lab_i_audio_stream.py`

**Key Parameters:**
- Sample Rate: 16kHz
- Chunk Size: 2-3 seconds
- Device: Studio Display Microphone (or auto-detect best)
- Format: Float32 mono

**C++ Implementation:**
```cpp
class AudioCapture {
private:
    static constexpr int SAMPLE_RATE = 16000;
    static constexpr float CHUNK_DURATION = 2.0f; // seconds
    
    std::vector<float> audio_buffer;
    std::mutex buffer_mutex;
    std::atomic<bool> is_recording{false};
    
public:
    void StartCapture();
    void StopCapture();
    std::vector<float> GetAudioChunk(float duration_seconds);
    
    // Unreal integration
    UFUNCTION(BlueprintCallable)
    void StartGameAudioCapture();
};
```

**Unreal Integration:**
```cpp
// Hook into Unreal's audio system
void AGameMode::SetupVoiceCapture() {
    if (UVoiceCapture* VoiceCapture = UVoiceCapture::CreateVoiceCapture()) {
        VoiceCapture->Start();
        // Bind to our transcription system
    }
}
```

### 2. Silero VAD Integration
**Python Reference**: `lab_j_vad_segmentation.py`

**Key Parameters:**
- Model: `silero_vad.onnx`
- Window Size: 256 samples (16ms)
- Speech Threshold: 0.5
- Silence Threshold: 0.3

**C++ Implementation:**
```cpp
class SileroVAD {
private:
    std::unique_ptr<Ort::Session> vad_session;
    std::vector<float> state_buffer; // (2, 1, 128)
    
    static constexpr float SPEECH_THRESHOLD = 0.5f;
    static constexpr float SILENCE_THRESHOLD = 0.3f;
    static constexpr int WINDOW_SIZE = 256; // samples
    
public:
    bool Initialize(const std::string& model_path);
    float PredictSpeechProbability(const std::vector<float>& audio_chunk);
    void ResetState();
};

class VADSegmenter {
private:
    SileroVAD vad;
    std::vector<float> current_segment;
    bool is_speaking = false;
    int silence_frames = 0;
    int speech_frames = 0;
    
    static constexpr int MIN_SPEECH_FRAMES = 10;  // ~0.16s
    static constexpr int MIN_SILENCE_FRAMES = 20; // ~0.32s
    
public:
    std::optional<std::vector<float>> ProcessAudioChunk(const std::vector<float>& chunk);
};
```

### 3. Whisper ONNX Engine
**Python Reference**: `lab_h_whisper_onnx_manual_mel.py`

**Key Components:**
- Manual mel-spectrogram computation
- ONNX encoder/decoder pipeline
- Token management and suppression

**C++ Implementation:**
```cpp
class WhisperONNX {
private:
    std::unique_ptr<Ort::Session> encoder_session;
    std::unique_ptr<Ort::Session> decoder_init_session;
    std::unique_ptr<Ort::Session> decoder_step_session;
    
    // Mel-spectrogram computation
    std::vector<std::vector<float>> mel_basis; // Pre-computed filter bank
    std::vector<float> hann_window; // Pre-computed window
    
public:
    bool Initialize(const std::string& onnx_dir);
    std::vector<std::vector<float>> ComputeMelSpectrogram(const std::vector<float>& audio);
    std::string TranscribeAudio(const std::vector<float>& audio);
    
private:
    std::vector<float> RunEncoder(const std::vector<std::vector<float>>& mel_features);
    std::string RunDecoder(const std::vector<float>& encoder_output);
};
```

### 4. Game Integration System
**Python Reference**: `working_game_transcription.py`

**C++ Implementation:**
```cpp
DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(FOnTranscriptionReceived, const FString&, Transcription);

UCLASS(BlueprintType)
class YOURGAME_API URealtimeTranscriber : public UObject {
    GENERATED_BODY()

private:
    std::unique_ptr<AudioCapture> audio_capture;
    std::unique_ptr<VADSegmenter> vad_segmenter;
    std::unique_ptr<WhisperONNX> whisper_engine;
    
    std::thread recording_thread;
    std::thread transcription_thread;
    std::queue<std::vector<float>> transcription_queue;
    std::mutex queue_mutex;
    std::atomic<bool> is_running{false};
    
public:
    UFUNCTION(BlueprintCallable, Category = "Voice")
    void StartTranscription();
    
    UFUNCTION(BlueprintCallable, Category = "Voice")
    void StopTranscription();
    
    UPROPERTY(BlueprintAssignable, Category = "Voice")
    FOnTranscriptionReceived OnTranscriptionReceived;
    
private:
    void RecordingWorker();
    void TranscriptionWorker();
    void ProcessTranscription(const std::string& text);
};
```

## 🎮 Unreal Blueprint Integration

```cpp
// In your GameMode or PlayerController
UCLASS()
class AYourGameMode : public AGameModeBase {
    GENERATED_BODY()

protected:
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Voice")
    URealtimeTranscriber* VoiceTranscriber;

public:
    virtual void BeginPlay() override;
    
    UFUNCTION()
    void OnVoiceCommand(const FString& Command);
    
    // Voice command handlers
    UFUNCTION(BlueprintImplementableEvent, Category = "Voice")
    void HandleAttackCommand();
    
    UFUNCTION(BlueprintImplementableEvent, Category = "Voice")
    void HandleHealCommand();
};
```

## 🚀 Performance Optimizations for C++

### 1. **Pre-load Everything**
```cpp
void URealtimeTranscriber::BeginPlay() {
    // Load all models once at game start
    whisper_engine->Initialize("Content/Models/whisper_onnx/");
    vad_segmenter->Initialize("Content/Models/silero_vad.onnx");
    
    // Pre-compute mel basis and windows
    whisper_engine->PrecomputeFilters();
}
```

### 2. **Memory Pool for Audio**
```cpp
class AudioMemoryPool {
private:
    std::vector<std::vector<float>> chunk_pool;
    std::queue<std::vector<float>*> available_chunks;
    
public:
    std::vector<float>* GetChunk();
    void ReturnChunk(std::vector<float>* chunk);
};
```

### 3. **SIMD Optimizations**
```cpp
// Vectorized mel-spectrogram computation
void ComputeMelSpectrogramSIMD(const float* audio, float* mel_output) {
    // Use Unreal's VectorRegister for SIMD operations
    // 4x-8x faster than scalar operations
}
```

## 📋 Implementation Checklist

### Phase 1: Core Engine (1-2 weeks)
- [ ] ONNX Runtime C++ integration
- [ ] Whisper encoder/decoder porting
- [ ] Mel-spectrogram computation
- [ ] Basic transcription pipeline

### Phase 2: VAD Integration (3-5 days)
- [ ] Silero VAD C++ implementation
- [ ] Speech segmentation logic
- [ ] Audio chunk management

### Phase 3: Unreal Integration (1 week)
- [ ] Unreal audio system integration
- [ ] Blueprint component creation
- [ ] Event system for voice commands
- [ ] Game logic integration

### Phase 4: Optimization (3-5 days)
- [ ] Memory pooling
- [ ] SIMD optimizations
- [ ] Threading optimization
- [ ] Performance profiling

## 🔧 Key Files for Reference

### Python Implementation Reference:
1. **`working_game_transcription.py`** - Main system architecture
2. **`lab_h_whisper_onnx_manual_mel.py`** - ONNX Whisper implementation
3. **`lab_i_audio_stream.py`** - Audio capture system
4. **`lab_j_vad_segmentation.py`** - VAD integration
5. **`mel_meta.json`** - Preprocessing parameters

### Models to Port:
1. **`onnx_whisper_tiny_en/`** - Whisper ONNX models
2. **`silero_vad.onnx`** - VAD model
3. **`mel_basis_80x201.npy`** - Mel filter bank
4. **`hann_400.npy`** - Window function

## 🎯 Expected C++ Performance

**Target Performance (based on Python baseline):**
- **Latency**: 0.5-2 seconds (10-30x improvement)
- **Throughput**: 30+ segments/minute (3x improvement)  
- **Memory**: 90% reduction in memory usage
- **CPU**: 70% reduction in CPU usage
- **Integration**: Native Unreal components

## 💡 Implementation Tips

1. **Start with the mel-spectrogram computation** - it's the most complex part
2. **Use the exact same parameters** from `mel_meta.json`
3. **Port the VAD logic exactly** - the thresholds are already optimized
4. **Implement the same threading model** - proven to work
5. **Use Unreal's audio system** for native integration

---

**This guide provides everything needed to port the working Python system to high-performance C++/Unreal implementation.**
