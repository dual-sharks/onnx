# lab_i_audio_stream.py
# Real-time audio capture with ring buffer for Whisper processing
# Usage:
#   python lab_i_audio_stream.py --duration 30 --test_with_lab_h

import argparse
import threading
import time
import queue
import numpy as np
import soundfile as sf
import sounddevice as sd
from collections import deque
from pathlib import Path

def find_working_microphone():
    """Find a working microphone device"""
    print("🔍 Searching for working microphone...")
    
    devices = sd.query_devices()
    working_devices = []
    
    for i, device in enumerate(devices):
        if isinstance(device, dict) and device.get('max_input_channels', 0) > 0:
            try:
                # Quick test recording
                test_rec = sd.rec(4800, samplerate=16000, channels=1, dtype=np.float32, device=i)  # 0.3 seconds
                sd.wait()
                
                rms = np.sqrt(np.mean(test_rec**2))
                if rms > 0.0001:  # Very low threshold to detect any activity
                    working_devices.append((i, device['name'], rms))
                    print(f"  ✅ Device {i}: {device['name']} (RMS: {rms:.6f})")
                else:
                    print(f"  ❌ Device {i}: {device['name']} - silence only")
                    
            except Exception as e:
                print(f"  ❌ Device {i}: {device['name']} - Error: {e}")
    
    if working_devices:
        # Sort by RMS level (higher = more active)
        working_devices.sort(key=lambda x: x[2], reverse=True)
        best_device = working_devices[0]
        print(f"\n🎤 Using device {best_device[0]}: {best_device[1]}")
        return best_device[0]
    else:
        print("\n⚠️  No working microphones found!")
        return None

class AudioRingBuffer:
    """Ring buffer for continuous audio capture"""
    
    def __init__(self, sample_rate=16000, buffer_duration=60):
        """
        Args:
            sample_rate: Audio sample rate (16kHz for Whisper)
            buffer_duration: Total buffer duration in seconds
        """
        self.sample_rate = sample_rate
        self.buffer_size = int(sample_rate * buffer_duration)
        self.buffer = np.zeros(self.buffer_size, dtype=np.float32)
        self.write_pos = 0
        self.lock = threading.Lock()
        
    def write(self, audio_chunk):
        """Write audio chunk to ring buffer"""
        with self.lock:
            chunk_len = len(audio_chunk)
            
            # Handle wrap-around
            if self.write_pos + chunk_len <= self.buffer_size:
                self.buffer[self.write_pos:self.write_pos + chunk_len] = audio_chunk
            else:
                # Split write across buffer boundary
                first_part = self.buffer_size - self.write_pos
                self.buffer[self.write_pos:] = audio_chunk[:first_part]
                self.buffer[:chunk_len - first_part] = audio_chunk[first_part:]
            
            self.write_pos = (self.write_pos + chunk_len) % self.buffer_size
    
    def read_last_seconds(self, duration_seconds):
        """Read the last N seconds of audio from buffer"""
        with self.lock:
            samples_needed = int(self.sample_rate * duration_seconds)
            samples_needed = min(samples_needed, self.buffer_size)
            
            # Calculate read start position
            read_start = (self.write_pos - samples_needed) % self.buffer_size
            
            if read_start + samples_needed <= self.buffer_size:
                # No wrap-around needed
                return self.buffer[read_start:read_start + samples_needed].copy()
            else:
                # Handle wrap-around
                first_part = self.buffer_size - read_start
                result = np.zeros(samples_needed, dtype=np.float32)
                result[:first_part] = self.buffer[read_start:]
                result[first_part:] = self.buffer[:samples_needed - first_part]
                return result

class RealTimeAudioCapture:
    """Real-time audio capture system"""
    
    def __init__(self, sample_rate=16000, chunk_size=1024, buffer_duration=60, device=None):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.device = device
        self.ring_buffer = AudioRingBuffer(sample_rate, buffer_duration)
        self.is_recording = False
        self.audio_queue = queue.Queue()
        self.stats = {
            'chunks_captured': 0,
            'total_samples': 0,
            'dropouts': 0,
            'start_time': None
        }
        
    def audio_callback(self, indata, frames, time_info, status):
        """Callback for sounddevice audio stream"""
        if status:
            print(f"Audio callback status: {status}")
            self.stats['dropouts'] += 1
            
        # Convert to mono if stereo
        if indata.ndim > 1:
            audio_chunk = indata.mean(axis=1).astype(np.float32)
        else:
            audio_chunk = indata[:, 0].astype(np.float32)
            
        # Write to ring buffer
        self.ring_buffer.write(audio_chunk)
        
        # Update stats
        self.stats['chunks_captured'] += 1
        self.stats['total_samples'] += len(audio_chunk)
    
    def start_capture(self):
        """Start audio capture"""
        print(f"Starting audio capture at {self.sample_rate}Hz...")
        print(f"Chunk size: {self.chunk_size} samples ({self.chunk_size/self.sample_rate*1000:.1f}ms)")
        
        self.is_recording = True
        self.stats['start_time'] = time.time()
        
        # Start audio stream
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            blocksize=self.chunk_size,
            callback=self.audio_callback,
            dtype=np.float32,
            device=self.device
        )
        self.stream.start()
        
    def stop_capture(self):
        """Stop audio capture"""
        if hasattr(self, 'stream'):
            self.stream.stop()
            self.stream.close()
        self.is_recording = False
        print("Audio capture stopped.")
        
    def get_audio_chunk(self, duration_seconds=30):
        """Get the last N seconds of audio as a chunk ready for Whisper"""
        audio_chunk = self.ring_buffer.read_last_seconds(duration_seconds)
        
        # Ensure exactly the right length for Whisper (pad or truncate)
        target_samples = int(self.sample_rate * duration_seconds)
        if len(audio_chunk) < target_samples:
            # Pad with zeros
            padded = np.zeros(target_samples, dtype=np.float32)
            padded[:len(audio_chunk)] = audio_chunk
            audio_chunk = padded
        elif len(audio_chunk) > target_samples:
            # Truncate
            audio_chunk = audio_chunk[:target_samples]
            
        return audio_chunk
    
    def print_stats(self):
        """Print capture statistics"""
        if self.stats['start_time']:
            elapsed = time.time() - self.stats['start_time']
            print(f"\nCapture Statistics:")
            print(f"  Duration: {elapsed:.1f}s")
            print(f"  Chunks captured: {self.stats['chunks_captured']}")
            print(f"  Total samples: {self.stats['total_samples']}")
            print(f"  Audio dropouts: {self.stats['dropouts']}")
            print(f"  Avg samples/sec: {self.stats['total_samples']/elapsed:.0f}")
            print(f"  Expected samples/sec: {self.sample_rate}")

def test_with_lab_h(audio_chunk, sample_rate=16000):
    """Test audio chunk with existing lab_h pipeline"""
    # Save temporary audio file
    temp_file = "temp_streaming_test.wav"
    sf.write(temp_file, audio_chunk, sample_rate)
    
    # Import and run lab_h processing
    try:
        from lab_h_whisper_onnx_manual_mel import compute_logmel_whisper_manual, load_mono16
        
        # Load using lab_h's loader (should be identical)
        audio_loaded, sr_loaded = load_mono16(temp_file)
        
        # Compute mel features
        mel_features = compute_logmel_whisper_manual(audio_loaded, sr=sr_loaded)
        
        print(f"✓ Lab H compatibility test passed!")
        print(f"  Audio shape: {audio_chunk.shape} -> {audio_loaded.shape}")
        print(f"  Sample rate: {sample_rate} -> {sr_loaded}")
        print(f"  Mel features: {mel_features.shape}")
        print(f"  Audio stats: min={audio_chunk.min():.4f}, max={audio_chunk.max():.4f}, rms={np.sqrt(np.mean(audio_chunk**2)):.4f}")
        
        # Clean up
        Path(temp_file).unlink(missing_ok=True)
        
        return True
        
    except ImportError as e:
        print(f"⚠ Cannot import lab_h: {e}")
        return False
    except Exception as e:
        print(f"✗ Lab H compatibility test failed: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Real-time audio capture for Whisper")
    parser.add_argument("--duration", type=int, default=30, help="Audio chunk duration in seconds")
    parser.add_argument("--sample_rate", type=int, default=16000, help="Audio sample rate")
    parser.add_argument("--chunk_size", type=int, default=1024, help="Audio chunk size for capture")
    parser.add_argument("--test_with_lab_h", action="store_true", help="Test compatibility with lab_h")
    parser.add_argument("--capture_time", type=int, default=10, help="How long to capture before testing")
    parser.add_argument("--save_chunks", type=str, help="Directory to save audio chunks for inspection")
    parser.add_argument("--device", type=int, help="Audio input device ID (auto-detect if not specified)")
    
    args = parser.parse_args()
    
    # Find working microphone if not specified
    device_id = args.device
    if device_id is None:
        device_id = find_working_microphone()
        if device_id is None:
            print("❌ No working microphone found. Exiting.")
            return
    
    # Create capture system
    capture = RealTimeAudioCapture(
        sample_rate=args.sample_rate,
        chunk_size=args.chunk_size,
        device=device_id
    )
    
    try:
        # Start capture
        capture.start_capture()
        
        print(f"\n🎤 Recording for {args.capture_time} seconds...")
        print("Speak into your microphone!")
        
        # Let it capture some audio
        time.sleep(args.capture_time)
        
        # Get audio chunk
        print(f"\n📊 Extracting last {args.duration} seconds of audio...")
        audio_chunk = capture.get_audio_chunk(args.duration)
        
        print(f"Audio chunk extracted: {audio_chunk.shape} samples")
        print(f"Duration: {len(audio_chunk)/args.sample_rate:.1f}s")
        print(f"Audio level: RMS={np.sqrt(np.mean(audio_chunk**2)):.4f}")
        
        # Save chunk if requested
        if args.save_chunks:
            Path(args.save_chunks).mkdir(exist_ok=True)
            chunk_file = Path(args.save_chunks) / f"chunk_{int(time.time())}.wav"
            sf.write(chunk_file, audio_chunk, args.sample_rate)
            print(f"💾 Saved audio chunk to: {chunk_file}")
        
        # Test with lab_h if requested
        if args.test_with_lab_h:
            print(f"\n🧪 Testing compatibility with lab_h...")
            test_with_lab_h(audio_chunk, args.sample_rate)
        
        # Show stats
        capture.print_stats()
        
        # Interactive mode (only if not in automated testing)
        import sys
        if sys.stdin.isatty():
            print(f"\n🔄 Interactive mode - press Enter to capture new {args.duration}s chunks, 'q' to quit:")
            while True:
                try:
                    user_input = input("> ").strip().lower()
                    if user_input == 'q':
                        break
                    
                    # Get fresh audio chunk
                    fresh_chunk = capture.get_audio_chunk(args.duration)
                    print(f"Fresh chunk: {fresh_chunk.shape}, RMS={np.sqrt(np.mean(fresh_chunk**2)):.4f}")
                    
                    if args.test_with_lab_h:
                        test_with_lab_h(fresh_chunk, args.sample_rate)
                except (EOFError, KeyboardInterrupt):
                    break
        else:
            print("\n✓ Non-interactive mode - test completed successfully!")
                
    except KeyboardInterrupt:
        print("\n⏹ Interrupted by user")
    finally:
        capture.stop_capture()

if __name__ == "__main__":
    main()
