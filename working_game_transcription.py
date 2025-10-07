#!/usr/bin/env python3
# working_game_transcription.py
# Working game transcription based on proven successful approach
# Usage: python working_game_transcription.py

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

class WorkingGameTranscriber:
    """Working game transcription system using proven approach"""
    
    def __init__(self, device=2, chunk_duration=2.0, callback=None, 
                 log_json=True, log_txt=True, log_dir="transcription_logs"):
        self.device = device  # Studio Display Microphone
        self.chunk_duration = chunk_duration
        self.callback = callback
        self.onnx_dir = "onnx_whisper_tiny_en"
        
        # Logging setup
        self.log_json = log_json
        self.log_txt = log_txt
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Create session log files
        session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.json_log_file = self.log_dir / f"transcription_{session_timestamp}.json"
        self.txt_log_file = self.log_dir / f"transcription_{session_timestamp}.txt"
        
        # Initialize log files
        self.transcription_log = []
        if self.log_txt:
            with open(self.txt_log_file, 'w') as f:
                f.write(f"# Transcription Session - {datetime.now().isoformat()}\n")
                f.write(f"# Device: {device} (Studio Display Microphone)\n")
                f.write(f"# Chunk Duration: {chunk_duration}s\n\n")
        
        # State
        self.running = False
        self.segment_counter = 0
        
        # Queue for background processing
        self.transcription_queue = queue.Queue(maxsize=3)
        
        print("🎮 Working Game Transcription System")
        print("=" * 50)
        print(f"Device: {device} (Studio Display)")
        print(f"Chunk duration: {chunk_duration}s")
        print("✅ System ready!")
    
    def start_continuous(self, duration=120):
        """Start continuous background transcription"""
        print(f"\n🎯 Starting continuous transcription for {duration}s...")
        print("Speak naturally - system captures everything!")
        
        self.running = True
        
        # Start background transcription worker
        worker_thread = threading.Thread(target=self._transcription_worker, daemon=True)
        worker_thread.start()
        
        start_time = time.time()
        
        try:
            while self.running and (time.time() - start_time) < duration:
                # Record chunk using PROVEN method
                print(f"🎤 Recording {self.chunk_duration}s chunk...")
                
                chunk_samples = int(self.chunk_duration * 16000)
                
                # This is the EXACT method that worked
                recording = sd.rec(
                    chunk_samples,
                    samplerate=16000,
                    channels=1,
                    dtype=np.float32,
                    device=self.device
                )
                sd.wait()  # Wait for recording to complete
                
                # Process audio
                audio = recording.flatten()
                rms = np.sqrt(np.mean(audio**2))
                
                print(f"📊 Chunk RMS: {rms:.4f}")
                
                # Queue if there's meaningful audio
                if rms > 0.005:
                    self.segment_counter += 1
                    
                    try:
                        self.transcription_queue.put((self.segment_counter, audio), timeout=0.1)
                        print(f"✅ Queued segment {self.segment_counter}")
                    except queue.Full:
                        print("⚠️  Queue full, skipping")
                else:
                    print("🔇 Too quiet, skipping")
                
                # Game-friendly pause
                time.sleep(0.3)
                
        except KeyboardInterrupt:
            print("\n⏹️  Stopped by user")
        
        finally:
            self.running = False
            worker_thread.join(timeout=3.0)
            
            # Save final logs
            self.save_final_log()
            
            print(f"\n📊 Session complete: {self.segment_counter} segments processed")
    
    def _transcription_worker(self):
        """Background transcription worker"""
        print("📝 Transcription worker started")
        
        while self.running:
            try:
                segment_id, audio = self.transcription_queue.get(timeout=1.0)
                
                # Save and transcribe using proven method
                temp_file = f"game_seg_{segment_id}.wav"
                sf.write(temp_file, audio, 16000)
                
                print(f"🔄 Transcribing segment {segment_id}...")
                
                # Use exact same transcription call that worked
                result = subprocess.run([
                    "poetry", "run", "python", "lab_h_whisper_onnx_manual_mel.py",
                    "--wav", temp_file,
                    "--onnx_dir", self.onnx_dir
                ], capture_output=True, text=True, timeout=10)
                
                if result.returncode == 0:
                    for line in result.stdout.strip().split('\n'):
                        if line.startswith('TEXT:'):
                            transcription = line[5:].strip().strip('"').strip("'")
                            timestamp = time.strftime("%H:%M:%S")
                            
                            # Create result data
                            result_data = {
                                'segment_id': segment_id,
                                'text': transcription,
                                'timestamp': time.time(),
                                'iso_timestamp': datetime.now().isoformat(),
                                'chunk_duration': self.chunk_duration,
                                'device': self.device
                            }
                            
                            # Log to files
                            self._log_transcription(result_data)
                            
                            # Display result
                            print(f"\n💬 [{timestamp}] GAME: \"{transcription}\"")
                            print("-" * 50)
                            
                            # Call game callback if provided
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
                print(f"❌ Worker error: {e}")
    
    def _log_transcription(self, result_data):
        """Log transcription to files"""
        try:
            # Add to in-memory log
            self.transcription_log.append(result_data)
            
            # Log to JSON file
            if self.log_json:
                with open(self.json_log_file, 'w') as f:
                    json.dump({
                        'session_info': {
                            'device': self.device,
                            'chunk_duration': self.chunk_duration,
                            'total_segments': len(self.transcription_log)
                        },
                        'transcriptions': self.transcription_log
                    }, f, indent=2)
            
            # Log to text file
            if self.log_txt:
                with open(self.txt_log_file, 'a') as f:
                    timestamp = datetime.fromtimestamp(result_data['timestamp']).strftime("%H:%M:%S")
                    f.write(f"[{timestamp}] Segment {result_data['segment_id']}: {result_data['text']}\n")
            
            # Print log file info occasionally
            if len(self.transcription_log) % 5 == 1:
                print(f"📝 Logged to: {self.json_log_file.name} & {self.txt_log_file.name}")
                
        except Exception as e:
            print(f"❌ Logging error: {e}")
    
    def get_transcription_log(self):
        """Get all transcriptions from this session"""
        return self.transcription_log.copy()
    
    def save_final_log(self):
        """Save final session log"""
        if self.log_json and self.transcription_log:
            session_summary = {
                'session_info': {
                    'device': self.device,
                    'chunk_duration': self.chunk_duration,
                    'total_segments': len(self.transcription_log),
                    'session_duration': self.transcription_log[-1]['timestamp'] - self.transcription_log[0]['timestamp'] if self.transcription_log else 0,
                    'start_time': self.transcription_log[0]['iso_timestamp'] if self.transcription_log else None,
                    'end_time': self.transcription_log[-1]['iso_timestamp'] if self.transcription_log else None
                },
                'transcriptions': self.transcription_log
            }
            
            with open(self.json_log_file, 'w') as f:
                json.dump(session_summary, f, indent=2)
            
            print(f"\n📋 Final session log saved:")
            print(f"   JSON: {self.json_log_file}")
            print(f"   Text: {self.txt_log_file}")
            print(f"   Total transcriptions: {len(self.transcription_log)}")

def example_game_callback(result):
    """Example game callback"""
    text = result['text'].lower()
    
    print(f"🎮 Game processing: '{text}'")
    
    # Example game logic
    if 'hello' in text:
        print("   → Player greeting detected!")
    elif 'help' in text:
        print("   → Help request detected!")
    elif 'attack' in text:
        print("   → Attack command detected!")
    else:
        print("   → General speech processed")

def main():
    parser = argparse.ArgumentParser(description="Working game transcription with logging")
    parser.add_argument("--device", type=int, default=2, help="Audio device")
    parser.add_argument("--chunk-size", type=float, default=2.0, help="Chunk duration")
    parser.add_argument("--duration", type=int, default=60, help="Test duration")
    parser.add_argument("--with-callback", action="store_true", help="Enable game callback")
    parser.add_argument("--log-dir", default="transcription_logs", help="Directory for log files")
    parser.add_argument("--no-json", action="store_true", help="Disable JSON logging")
    parser.add_argument("--no-txt", action="store_true", help="Disable text logging")
    
    args = parser.parse_args()
    
    if not Path("onnx_whisper_tiny_en").exists():
        print("❌ ONNX directory not found")
        return
    
    try:
        callback = example_game_callback if args.with_callback else None
        
        system = WorkingGameTranscriber(
            device=args.device,
            chunk_duration=args.chunk_size,
            callback=callback,
            log_json=not args.no_json,
            log_txt=not args.no_txt,
            log_dir=args.log_dir
        )
        
        system.start_continuous(args.duration)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
