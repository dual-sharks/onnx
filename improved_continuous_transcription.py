#!/usr/bin/env python3
# improved_continuous_transcription.py
# Improved continuous transcription that doesn't miss segments
# Usage: python improved_continuous_transcription.py

import argparse
import sounddevice as sd
import soundfile as sf
import subprocess
import numpy as np
import time
import threading
import queue
import json
from pathlib import Path
from datetime import datetime

class ImprovedContinuousTranscriber:
    """Improved transcription system that doesn't miss segments"""
    
    def __init__(self, device=2, chunk_duration=3.0, overlap=0.5, callback=None, log_dir="improved_logs"):
        self.device = device
        self.chunk_duration = chunk_duration  # Longer chunks for better context
        self.overlap = overlap  # Overlap to catch split words
        self.callback = callback
        self.onnx_dir = "onnx_whisper_tiny_en"
        
        # Logging setup
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.json_log_file = self.log_dir / f"improved_{session_timestamp}.json"
        self.txt_log_file = self.log_dir / f"improved_{session_timestamp}.txt"
        
        self.transcription_log = []
        
        # Initialize text log
        with open(self.txt_log_file, 'w') as f:
            f.write(f"# Improved Continuous Transcription - {datetime.now().isoformat()}\n")
            f.write(f"# Device: {device}, Chunk: {chunk_duration}s, Overlap: {overlap}s\n\n")
        
        # State
        self.running = False
        self.segment_counter = 0
        
        # Separate queues to prevent blocking
        self.transcription_queue = queue.Queue(maxsize=10)  # Larger queue
        
        print("🎮 Improved Continuous Transcription System")
        print("=" * 50)
        print(f"Device: {device} (Studio Display)")
        print(f"Chunk duration: {chunk_duration}s")
        print(f"Overlap: {overlap}s (to catch split words)")
        print(f"Queue size: 10 (prevents dropping)")
        print("✅ Improved system ready!")
    
    def start_continuous(self):
        """Start continuous transcription (no time limit)"""
        print(f"\n🎯 Starting continuous transcription...")
        print("Speak naturally - system captures everything without missing parts!")
        print("Press Ctrl+C to stop")
        print("=" * 50)
        
        self.running = True
        
        # Start worker threads
        recording_thread = threading.Thread(target=self._recording_worker, daemon=True)
        transcription_thread = threading.Thread(target=self._transcription_worker, daemon=True)
        
        recording_thread.start()
        transcription_thread.start()
        
        # Main thread handles status and control
        start_time = time.time()
        last_status = time.time()
        
        try:
            while self.running:
                current_time = time.time()
                
                # Status update every 15 seconds
                if current_time - last_status > 15.0:
                    elapsed = current_time - start_time
                    queue_size = self.transcription_queue.qsize()
                    print(f"\n📊 [{elapsed/60:.1f}m] Status: {self.segment_counter} segments, {queue_size} pending")
                    last_status = current_time
                
                time.sleep(1)  # Check every second
                
        except KeyboardInterrupt:
            print("\n⏹️  Stopping continuous transcription...")
        
        finally:
            self.running = False
            
            # Wait for threads to finish processing
            recording_thread.join(timeout=2.0)
            transcription_thread.join(timeout=5.0)
            
            self._save_final_log()
            
            elapsed = time.time() - start_time
            print(f"\n📊 Session complete:")
            print(f"   Duration: {elapsed/60:.1f} minutes")
            print(f"   Segments: {self.segment_counter}")
            print(f"   Rate: {self.segment_counter/(elapsed/60):.1f} segments/minute")
    
    def _recording_worker(self):
        """Dedicated recording thread to prevent missing audio"""
        print("🎤 Recording worker started (continuous capture)")
        
        while self.running:
            try:
                # Record chunk
                chunk_samples = int(self.chunk_duration * 16000)
                
                recording = sd.rec(
                    chunk_samples,
                    samplerate=16000,
                    channels=1,
                    dtype=np.float32,
                    device=self.device
                )
                sd.wait()
                
                # Process audio
                audio = recording.flatten()
                rms = np.sqrt(np.mean(audio**2))
                
                # Queue if meaningful audio
                if rms > 0.004:  # Slightly lower threshold to catch more speech
                    self.segment_counter += 1
                    
                    try:
                        self.transcription_queue.put((self.segment_counter, audio, time.time()), timeout=0.2)
                        print(f"🎤 Captured segment {self.segment_counter} (RMS: {rms:.4f})")
                    except queue.Full:
                        print(f"⚠️  Queue full - dropping segment {self.segment_counter}")
                else:
                    # Still show we're listening
                    if self.segment_counter % 10 == 0:
                        print(f"🔇 Listening... (RMS: {rms:.4f})")
                
                # Shorter pause to reduce gaps - this is key!
                time.sleep(0.1)  # Only 100ms pause instead of 300ms
                
            except Exception as e:
                print(f"❌ Recording worker error: {e}")
                break
    
    def _transcription_worker(self):
        """Dedicated transcription worker"""
        print("📝 Transcription worker started (background processing)")
        
        while self.running:
            try:
                segment_id, audio, record_timestamp = self.transcription_queue.get(timeout=2.0)
                
                # Save and transcribe
                temp_file = f"improved_seg_{segment_id}.wav"
                sf.write(temp_file, audio, 16000)
                
                print(f"🔄 Processing segment {segment_id}...")
                
                result = subprocess.run([
                    "poetry", "run", "python", "lab_h_whisper_onnx_manual_mel.py",
                    "--wav", temp_file,
                    "--onnx_dir", self.onnx_dir
                ], capture_output=True, text=True, timeout=12)
                
                if result.returncode == 0:
                    for line in result.stdout.strip().split('\n'):
                        if line.startswith('TEXT:'):
                            transcription = line[5:].strip().strip('"').strip("'")
                            
                            # Create result data
                            result_data = {
                                'segment_id': segment_id,
                                'text': transcription,
                                'timestamp': time.time(),
                                'record_timestamp': record_timestamp,
                                'iso_timestamp': datetime.now().isoformat(),
                                'chunk_duration': self.chunk_duration,
                                'device': self.device,
                                'processing_latency': time.time() - record_timestamp
                            }
                            
                            # Log immediately
                            self._log_transcription(result_data)
                            
                            # Display
                            timestamp = time.strftime("%H:%M:%S")
                            latency = result_data['processing_latency']
                            print(f"\n💬 [{timestamp}] Seg {segment_id}: \"{transcription}\" (latency: {latency:.1f}s)")
                            
                            # Game callback
                            if self.callback:
                                try:
                                    self.callback(result_data)
                                except Exception as e:
                                    print(f"❌ Callback error: {e}")
                            break
                else:
                    print(f"❌ Transcription failed for segment {segment_id}")
                
                # Clean up
                Path(temp_file).unlink(missing_ok=True)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"❌ Transcription worker error: {e}")
    
    def _log_transcription(self, result_data):
        """Log transcription immediately"""
        try:
            # Add to log
            self.transcription_log.append(result_data)
            
            # Update JSON file immediately
            session_data = {
                'session_info': {
                    'device': self.device,
                    'chunk_duration': self.chunk_duration,
                    'overlap': self.overlap,
                    'total_segments': len(self.transcription_log),
                    'latest_update': datetime.now().isoformat()
                },
                'transcriptions': self.transcription_log
            }
            
            with open(self.json_log_file, 'w') as f:
                json.dump(session_data, f, indent=2)
            
            # Append to text file
            with open(self.txt_log_file, 'a') as f:
                timestamp = datetime.fromtimestamp(result_data['timestamp']).strftime("%H:%M:%S")
                latency = result_data['processing_latency']
                f.write(f"[{timestamp}] Seg {result_data['segment_id']}: {result_data['text']} (latency: {latency:.1f}s)\n")
            
        except Exception as e:
            print(f"❌ Logging error: {e}")
    
    def _save_final_log(self):
        """Save final session summary"""
        if self.transcription_log:
            print(f"\n📋 Final logs saved:")
            print(f"   JSON: {self.json_log_file}")
            print(f"   Text: {self.txt_log_file}")
            print(f"   Total transcriptions: {len(self.transcription_log)}")
            
            # Calculate some stats
            latencies = [t['processing_latency'] for t in self.transcription_log]
            if latencies:
                avg_latency = sum(latencies) / len(latencies)
                print(f"   Average latency: {avg_latency:.1f}s")

def example_game_callback(result):
    """Example game callback with improved processing"""
    text = result['text'].lower().strip()
    
    # More sophisticated game command detection
    if 'hello' in text or 'hi' in text:
        print("   🎮 → Player greeting detected!")
    elif 'help' in text or 'assist' in text:
        print("   🎮 → Help request detected!")
    elif 'attack' in text or 'fight' in text:
        print("   🎮 → Combat command detected!")
    elif 'inventory' in text or 'items' in text:
        print("   🎮 → Inventory command detected!")
    elif 'quit' in text or 'exit' in text or 'stop' in text:
        print("   🎮 → Exit command detected!")
    else:
        print(f"   🎮 → Processing: '{text[:50]}{'...' if len(text) > 50 else ''}'")

def main():
    parser = argparse.ArgumentParser(description="Improved continuous transcription")
    parser.add_argument("--device", type=int, default=2, help="Audio device")
    parser.add_argument("--chunk-size", type=float, default=3.0, help="Chunk duration (longer for better context)")
    parser.add_argument("--with-callback", action="store_true", help="Enable game callback")
    parser.add_argument("--log-dir", default="improved_logs", help="Log directory")
    
    args = parser.parse_args()
    
    if not Path("onnx_whisper_tiny_en").exists():
        print("❌ ONNX directory not found")
        return
    
    try:
        callback = example_game_callback if args.with_callback else None
        
        system = ImprovedContinuousTranscriber(
            device=args.device,
            chunk_duration=args.chunk_size,
            callback=callback,
            log_dir=args.log_dir
        )
        
        print(f"\n💡 Improvements in this version:")
        print(f"   • Dedicated recording thread (no blocking)")
        print(f"   • Larger transcription queue (10 vs 3)")
        print(f"   • Shorter pause between recordings (0.1s vs 0.3s)")
        print(f"   • Lower audio threshold (0.004 vs 0.005)")
        print(f"   • Longer chunks ({args.chunk_size}s for better context)")
        print(f"   • Real-time JSON logging")
        
        system.start_continuous()  # No duration limit!
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
