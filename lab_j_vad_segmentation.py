# lab_j_vad_segmentation.py
# Silero VAD integration with real-time audio streaming for speech segmentation
# Usage:
#   python lab_j_vad_segmentation.py --duration 10 --test_transcription

import argparse
import threading
import time
import queue
import numpy as np
import soundfile as sf
import onnxruntime as ort
from pathlib import Path
from collections import deque
from lab_i_audio_stream import RealTimeAudioCapture, find_working_microphone

class SileroVAD:
    """Silero VAD for voice activity detection"""
    
    def __init__(self, model_path="silero_vad.onnx", sample_rate=16000):
        self.sample_rate = sample_rate
        self.model_path = model_path
        
        # Load ONNX model
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        
        # Get model input/output info
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        
        self.input_names = [inp.name for inp in inputs]
        self.output_names = [out.name for out in outputs]
        
        # Initialize state (2 x batch_size x 128)
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        
        # Model works well with 256 sample chunks (16ms at 16kHz)
        self.window_size_samples = 256
        
        print(f"✅ Silero VAD loaded: {model_path}")
        print(f"   Inputs: {self.input_names}")
        print(f"   Outputs: {self.output_names}")
        print(f"   Sample rate: {sample_rate}")
        print(f"   Initial window size: {self.window_size_samples} samples")
    
    def predict(self, audio_chunk):
        """
        Predict voice activity for audio chunk
        
        Args:
            audio_chunk: numpy array of audio samples
            
        Returns:
            float: Voice activity probability (0.0 = no speech, 1.0 = speech)
        """
        # Prepare inputs
        input_tensor = audio_chunk.astype(np.float32)[None, :]  # Add batch dimension
        sr_tensor = np.array([self.sample_rate], dtype=np.int64)  # Sample rate as int64 scalar
        
        # Prepare input dictionary
        inputs = {
            'input': input_tensor,
            'state': self.state,
            'sr': sr_tensor
        }
        
        # Run inference
        outputs = self.session.run(self.output_names, inputs)
        speech_prob = outputs[0][0][0]  # Extract scalar probability
        
        # Update state for next prediction
        self.state = outputs[1]  # Update internal state
        
        return float(speech_prob)
    
    def reset_state(self):
        """Reset the internal state"""
        self.state = np.zeros((2, 1, 128), dtype=np.float32)

class VADSegmenter:
    """Voice Activity Detection based audio segmentation"""
    
    def __init__(self, vad_model, sample_rate=16000, 
                 speech_threshold=0.5, silence_threshold=0.3,
                 min_speech_duration=0.5, min_silence_duration=0.3,
                 max_speech_duration=30.0):
        """
        Args:
            vad_model: SileroVAD instance
            speech_threshold: Probability above which audio is considered speech
            silence_threshold: Probability below which audio is considered silence
            min_speech_duration: Minimum duration of speech segment (seconds)
            min_silence_duration: Minimum silence duration to end speech segment (seconds)
            max_speech_duration: Maximum speech segment duration (seconds)
        """
        self.vad = vad_model
        self.sample_rate = sample_rate
        self.speech_threshold = speech_threshold
        self.silence_threshold = silence_threshold
        self.min_speech_samples = int(min_speech_duration * sample_rate)
        self.min_silence_samples = int(min_silence_duration * sample_rate)
        self.max_speech_samples = int(max_speech_duration * sample_rate)
        
        # State tracking
        self.is_speaking = False
        self.current_segment = []
        self.silence_counter = 0
        self.speech_counter = 0
        
        # Statistics
        self.stats = {
            'segments_detected': 0,
            'total_speech_time': 0,
            'total_silence_time': 0,
            'avg_speech_prob': 0.0,
            'frames_processed': 0
        }
        
        print(f"📊 VAD Segmenter configured:")
        print(f"   Speech threshold: {speech_threshold}")
        print(f"   Silence threshold: {silence_threshold}")
        print(f"   Min speech: {min_speech_duration}s ({self.min_speech_samples} samples)")
        print(f"   Min silence: {min_silence_duration}s ({self.min_silence_samples} samples)")
        print(f"   Max speech: {max_speech_duration}s ({self.max_speech_samples} samples)")
    
    def process_audio_chunk(self, audio_chunk):
        """
        Process audio chunk and return speech segments when detected
        
        Args:
            audio_chunk: numpy array of 512 audio samples
            
        Returns:
            numpy array or None: Complete speech segment if detected, None otherwise
        """
        # Get VAD prediction
        speech_prob = self.vad.predict(audio_chunk)
        
        # Update statistics
        self.stats['frames_processed'] += 1
        self.stats['avg_speech_prob'] = (
            (self.stats['avg_speech_prob'] * (self.stats['frames_processed'] - 1) + speech_prob) / 
            self.stats['frames_processed']
        )
        
        # Determine if this chunk contains speech
        is_speech_chunk = speech_prob > self.speech_threshold
        is_silence_chunk = speech_prob < self.silence_threshold
        
        if not self.is_speaking:
            # Currently in silence, check for speech start
            if is_speech_chunk:
                self.speech_counter += len(audio_chunk)
                self.current_segment.extend(audio_chunk)
                
                # Start speech segment if we have enough speech
                if self.speech_counter >= self.min_speech_samples:
                    self.is_speaking = True
                    self.silence_counter = 0
                    print(f"🎙️  Speech started (prob: {speech_prob:.3f})")
            else:
                # Reset if we don't have continuous speech
                self.speech_counter = 0
                self.current_segment = []
                
        else:
            # Currently in speech, check for speech end
            self.current_segment.extend(audio_chunk)
            
            if is_silence_chunk:
                self.silence_counter += len(audio_chunk)
                
                # End speech segment if we have enough silence
                if self.silence_counter >= self.min_silence_samples:
                    segment = np.array(self.current_segment, dtype=np.float32)
                    self._finalize_segment(segment, speech_prob)
                    return segment
                    
            else:
                # Reset silence counter if we detect speech again
                self.silence_counter = 0
            
            # Force end segment if it's too long
            if len(self.current_segment) >= self.max_speech_samples:
                segment = np.array(self.current_segment, dtype=np.float32)
                self._finalize_segment(segment, speech_prob, forced=True)
                return segment
        
        return None
    
    def _finalize_segment(self, segment, final_prob, forced=False):
        """Finalize a speech segment"""
        duration = len(segment) / self.sample_rate
        self.stats['segments_detected'] += 1
        self.stats['total_speech_time'] += duration
        
        print(f"🔚 Speech ended (prob: {final_prob:.3f}, duration: {duration:.1f}s, samples: {len(segment)})")
        if forced:
            print("   ⚠️  Segment force-ended due to max duration")
        
        # Reset state
        self.is_speaking = False
        self.current_segment = []
        self.silence_counter = 0
        self.speech_counter = 0
    
    def get_current_segment(self):
        """Get current incomplete segment (if any)"""
        if self.is_speaking and self.current_segment:
            return np.array(self.current_segment, dtype=np.float32)
        return None
    
    def print_stats(self):
        """Print segmentation statistics"""
        print(f"\n📈 VAD Segmentation Stats:")
        print(f"   Segments detected: {self.stats['segments_detected']}")
        print(f"   Frames processed: {self.stats['frames_processed']}")
        print(f"   Total speech time: {self.stats['total_speech_time']:.1f}s")
        print(f"   Avg speech probability: {self.stats['avg_speech_prob']:.3f}")

class RealTimeVADSystem:
    """Complete real-time VAD system combining audio capture and segmentation"""
    
    def __init__(self, device=None, vad_model_path="silero_vad.onnx"):
        # Initialize components
        self.vad = SileroVAD(vad_model_path)
        self.segmenter = VADSegmenter(self.vad)
        
        # Find working microphone
        if device is None:
            device = find_working_microphone()
            if device is None:
                raise RuntimeError("No working microphone found")
        
        self.device = device
        self.sample_rate = 16000
        self.chunk_size = 256  # VAD window size (16ms)
        
        # Audio capture with smaller chunks for VAD
        self.capture = RealTimeAudioCapture(
            sample_rate=self.sample_rate,
            chunk_size=self.chunk_size,
            device=device
        )
        
        # Segment queue for processing
        self.segment_queue = queue.Queue()
        self.running = False
        
    def start(self):
        """Start the real-time VAD system"""
        print("🚀 Starting Real-time VAD System...")
        self.running = True
        self.capture.start_capture()
        
        # Start processing thread
        self.process_thread = threading.Thread(target=self._process_audio_loop)
        self.process_thread.daemon = True
        self.process_thread.start()
        
    def stop(self):
        """Stop the real-time VAD system"""
        print("⏹️  Stopping Real-time VAD System...")
        self.running = False
        self.capture.stop_capture()
        
        if hasattr(self, 'process_thread'):
            self.process_thread.join(timeout=1.0)
            
        self.segmenter.print_stats()
        self.capture.print_stats()
    
    def _process_audio_loop(self):
        """Main processing loop for VAD"""
        print("🔄 VAD processing loop started...")
        
        while self.running:
            try:
                # Get recent audio chunk (256 samples = 16ms)
                audio_chunk = self.capture.get_audio_chunk(duration_seconds=0.016)
                
                # Ensure exactly 256 samples
                if len(audio_chunk) != 256:
                    audio_chunk = np.pad(audio_chunk, (0, max(0, 256 - len(audio_chunk))))[:256]
                
                # Process with VAD
                segment = self.segmenter.process_audio_chunk(audio_chunk)
                
                # If we got a complete segment, add to queue
                if segment is not None:
                    self.segment_queue.put(segment)
                
                # Small delay to prevent busy waiting
                time.sleep(0.01)  # 10ms
                
            except Exception as e:
                print(f"❌ Error in VAD processing: {e}")
                break
    
    def get_next_segment(self, timeout=None):
        """Get the next speech segment (blocking)"""
        try:
            return self.segment_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def has_segments(self):
        """Check if there are segments available"""
        return not self.segment_queue.empty()

def test_vad_only():
    """Test VAD detection without transcription"""
    print("🧪 Testing VAD-only mode...")
    
    vad_system = RealTimeVADSystem()
    
    try:
        vad_system.start()
        
        print("🎤 Speak into your microphone... (Ctrl+C to stop)")
        print("VAD will detect and segment your speech automatically.")
        
        segment_count = 0
        while True:
            segment = vad_system.get_next_segment(timeout=1.0)
            if segment is not None:
                segment_count += 1
                duration = len(segment) / 16000
                rms = np.sqrt(np.mean(segment**2))
                
                print(f"📦 Segment {segment_count}: {duration:.1f}s, {len(segment)} samples, RMS: {rms:.4f}")
                
                # Save segment for inspection
                segment_file = f"vad_segment_{segment_count:03d}.wav"
                sf.write(segment_file, segment, 16000)
                print(f"   💾 Saved: {segment_file}")
                
    except KeyboardInterrupt:
        print("\n⏹️  Stopped by user")
    finally:
        vad_system.stop()

def test_vad_with_transcription():
    """Test VAD with transcription pipeline"""
    print("🧪 Testing VAD + Transcription...")
    
    # Import transcription function
    try:
        from lab_h_whisper_onnx_manual_mel import compute_logmel_whisper_manual
        import os
        
        # Check if ONNX models exist
        onnx_dir = "onnx_whisper_tiny_en"
        if not os.path.exists(onnx_dir):
            print(f"❌ ONNX directory not found: {onnx_dir}")
            return
            
    except ImportError as e:
        print(f"❌ Cannot import transcription: {e}")
        return
    
    vad_system = RealTimeVADSystem()
    
    try:
        vad_system.start()
        
        print("🎤 Speak into your microphone for real-time transcription...")
        print("VAD will detect speech and transcribe automatically.")
        
        segment_count = 0
        while True:
            segment = vad_system.get_next_segment(timeout=1.0)
            if segment is not None:
                segment_count += 1
                duration = len(segment) / 16000
                
                print(f"\n📦 Processing segment {segment_count} ({duration:.1f}s)...")
                
                # Save segment temporarily
                temp_file = f"temp_segment_{segment_count}.wav"
                sf.write(temp_file, segment, 16000)
                
                # Transcribe using lab_h
                import subprocess
                try:
                    result = subprocess.run([
                        "poetry", "run", "python", "lab_h_whisper_onnx_manual_mel.py",
                        "--wav", temp_file,
                        "--onnx_dir", onnx_dir
                    ], capture_output=True, text=True, timeout=10)
                    
                    if result.returncode == 0:
                        # Extract transcription from output
                        lines = result.stdout.strip().split('\n')
                        for line in lines:
                            if line.startswith('TEXT:'):
                                transcription = line[5:].strip().strip('"')
                                print(f"🎯 TRANSCRIPTION: {transcription}")
                                break
                    else:
                        print(f"❌ Transcription failed: {result.stderr}")
                        
                except subprocess.TimeoutExpired:
                    print("⏰ Transcription timed out")
                except Exception as e:
                    print(f"❌ Transcription error: {e}")
                finally:
                    # Clean up temp file
                    Path(temp_file).unlink(missing_ok=True)
                
    except KeyboardInterrupt:
        print("\n⏹️  Stopped by user")
    finally:
        vad_system.stop()

def main():
    parser = argparse.ArgumentParser(description="Silero VAD integration for speech segmentation")
    parser.add_argument("--device", type=int, help="Audio input device ID")
    parser.add_argument("--vad_model", default="silero_vad.onnx", help="Path to Silero VAD ONNX model")
    parser.add_argument("--test_transcription", action="store_true", help="Test with transcription pipeline")
    parser.add_argument("--duration", type=int, default=60, help="How long to run the test (seconds)")
    
    args = parser.parse_args()
    
    # Check if VAD model exists
    if not Path(args.vad_model).exists():
        print(f"❌ VAD model not found: {args.vad_model}")
        print("Please ensure silero_vad.onnx is in the current directory")
        return
    
    print(f"🎙️  Lab J - VAD Segmentation")
    print("=" * 50)
    
    if args.test_transcription:
        test_vad_with_transcription()
    else:
        test_vad_only()

if __name__ == "__main__":
    main()
