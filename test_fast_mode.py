#!/usr/bin/env python
"""Test fast mode performance."""

from bronze_detection.pipeline import BronzeDetectionPipeline
from bronze_detection.config import DetectionConfig, ProcessingMode
import json
import time

# Test with fast mode
print("Testing FAST MODE...")
start = time.time()

config = DetectionConfig(processing_mode=ProcessingMode.BATCH)
pipeline = BronzeDetectionPipeline(
    model_path="yolov8n.pt",
    config=config,
    fast_mode=True  # FAST MODE ON
)

results = pipeline.process_video(
    video_path="bronze_detection/three-star.mp4",
    reference_image="bronze_detection/ref1.png"
)

elapsed = time.time() - start

# Calculate stats
times = [r.processing_time for r in results]
avg_time = sum(times) / len(times)
fps = 1000 / avg_time

print(f"\n{'='*60}")
print(f"FAST MODE RESULTS:")
print(f"{'='*60}")
print(f"Total time: {elapsed:.1f}s")
print(f"Frames processed: {len(results)}")
print(f"Average per frame: {avg_time:.2f}ms")
print(f"Processing speed: {fps:.2f} FPS")
print(f"Video FPS: 29.97")
print(f"")
if fps >= 30:
    print("✅ REAL-TIME CAPABLE!")
elif fps >= 20:
    print("⚠️  Near real-time")
else:
    print(f"❌ Need {30/fps:.1f}x more speed")

# Save results
with open('fast_mode_results.json', 'w') as f:
    json.dump([{
        'frame_id': r.frame_id,
        'timestamp': r.timestamp,
        'processing_time': r.processing_time,
        'detections': len(r.detections)
    } for r in results], f)

print(f"\nResults saved to fast_mode_results.json")
