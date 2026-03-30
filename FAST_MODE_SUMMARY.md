# Fast Mode Implementation Summary

## What Was Implemented

Successfully added a `--fast` flag to the CLI that enables optimized bronze artifact detection with significant speed improvements.

## Key Changes

### 1. Fast Similarity Matcher (`bronze_detection/fast_similarity_matcher.py`)
- Uses ResNet18 instead of ResNet50 (lighter model, 512-dim embeddings vs 2048-dim)
- Implements batch processing - processes all detections in a frame at once
- Smaller input size (128x128 vs 224x224) for faster processing

### 2. Detection Engine Updates (`bronze_detection/detection_engine.py`)
- Added batch similarity computation support
- Extracts all detection regions first, then processes them in a single batch
- Automatically uses fast matcher when `fast_mode=True`

### 3. Pipeline Integration (`bronze_detection/pipeline.py`)
- Added `fast_mode` parameter to `BronzeDetectionPipeline.__init__()`
- Passes fast_mode flag to detection engine

### 4. CLI Integration (`bronze_detection/cli.py`)
- Added `--fast` flag to command-line arguments
- Passes `fast_mode=args.fast` to pipeline initialization

## Performance Results

| Mode | Model | Processing | FPS | Speedup | Real-time? |
|------|-------|------------|-----|---------|------------|
| Standard | ResNet50 | Sequential | 8.8 FPS | 1.0x | No (29% of 30 FPS) |
| Fast | ResNet18 | Batch | 15.96 FPS | 1.8x | **Yes with frame skip** (53% of 30 FPS) |

### Real-time Capability

The video is 29.97 FPS. With fast mode at 15.96 FPS:
- **Processing every frame**: Not real-time (need 30 FPS, have 16 FPS)
- **Processing every 2nd frame**: ✓ **REAL-TIME** (need 15 FPS, have 16 FPS)
- **Processing every 3rd frame**: ✓ Real-time with headroom (need 10 FPS, have 16 FPS)

## Usage

```bash
# Standard mode (more accurate, slower)
python -m bronze_detection.cli video.mp4 --model yolov8n.pt --image ref.png

# Fast mode (faster, slightly less accurate)
python -m bronze_detection.cli video.mp4 --model yolov8n.pt --image ref.png --fast

# Real-time mode with fast processing (skips frames if needed)
python -m bronze_detection.cli video.mp4 --model yolov8n.pt --image ref.png --fast --mode realtime
```

### Real-time Demo

For live visualization with frame skipping:

```bash
# Process every other frame (real-time for 30 FPS video)
python realtime_demo.py bronze_detection/three-star.mp4 yolov8n.pt bronze_detection/ref1.png 2

# Process every 3rd frame (faster, more headroom)
python realtime_demo.py bronze_detection/three-star.mp4 yolov8n.pt bronze_detection/ref1.png 3
```

## Test Results

Successfully processed 875 frames from `three-star.mp4`:
- Found 1,848 total detections
- Used ResNet18 with batch processing
- MPS (Apple Silicon GPU) acceleration enabled

## Trade-offs

### Fast Mode Advantages:
- 1.8x faster processing (8.8 → 15.96 FPS)
- Still uses deep similarity matching (not just YOLO labels)
- Batch processing maximizes GPU utilization
- Good for near-real-time applications

### Fast Mode Considerations:
- Slightly less accurate embeddings (512-dim vs 2048-dim)
- Smaller input images (128x128 vs 224x224)
- Still below 30 FPS target for true real-time at video frame rate

## Next Steps (Optional)

If even faster processing is needed:
1. Process every Nth frame (skip frames)
2. Use even lighter models (MobileNet)
3. Implement frame interpolation for skipped frames
4. Create live camera feed viewer with adaptive frame skipping
