# Bronze Artifact Detection CLI Usage Guide

## Quick Start

The Bronze Artifact Detection System provides a command-line interface for processing videos.

## Basic Usage

### Zero-Shot Detection (Text-Based)

Detect bronze artifacts using text descriptions:

```bash
python -m bronze_detection.cli video.mp4 \
    --model yolo_model.pt \
    --text "bronze human head statue"
```

### One-Shot Detection (Visual-Based)

Detect artifacts similar to a reference image:

```bash
python -m bronze_detection.cli video.mp4 \
    --model yolo_model.pt \
    --image reference_bronze.jpg
```

## Advanced Options

### Custom Detection Thresholds

Adjust confidence and NMS thresholds:

```bash
python -m bronze_detection.cli video.mp4 \
    --model yolo_model.pt \
    --text "ancient Chinese bronze bust" \
    --confidence 0.7 \
    --nms 0.5
```

### Processing Modes

Choose between batch (all frames) or realtime (may skip frames):

```bash
# Batch mode (default) - processes all frames
python -m bronze_detection.cli video.mp4 \
    --model yolo_model.pt \
    --text "bronze head" \
    --mode batch

# Realtime mode - may skip frames if processing lags
python -m bronze_detection.cli video.mp4 \
    --model yolo_model.pt \
    --text "bronze head" \
    --mode realtime
```

### Save Results to JSON

Export detection results to a JSON file:

```bash
python -m bronze_detection.cli video.mp4 \
    --model yolo_model.pt \
    --text "Sanxingdui bronze head" \
    --output results.json
```

### Verbose Logging

Enable detailed logging output:

```bash
python -m bronze_detection.cli video.mp4 \
    --model yolo_model.pt \
    --text "bronze statue" \
    --verbose
```

## Command-Line Options

| Option | Type | Required | Default | Description |
|--------|------|----------|---------|-------------|
| `video` | positional | Yes | - | Path to input video file (MP4, AVI, MOV) |
| `--model` | string | Yes | - | Path to YOLO-E model weights file |
| `--text` | string | Yes* | - | Text prompt for zero-shot detection |
| `--image` | string | Yes* | - | Reference image path for one-shot detection |
| `--confidence` | float | No | 0.5 | Confidence threshold (0.0-1.0) |
| `--nms` | float | No | 0.45 | NMS threshold (0.0-1.0) |
| `--mode` | choice | No | batch | Processing mode: `batch` or `realtime` |
| `--output` | string | No | - | Path to save results as JSON |
| `--verbose` | flag | No | False | Enable verbose logging |

*Either `--text` or `--image` must be provided (mutually exclusive)

## Output Format

### Console Output

The CLI displays:
- Backend information (MPS or CPU)
- Number of frames processed
- Total detections found
- Detailed results per frame with:
  - Frame ID and timestamp
  - Processing time
  - Detection details (confidence, bounding box, similarity score)

### JSON Output

When using `--output`, results are saved in JSON format with:
- Frame metadata (ID, timestamp)
- Detection information (bounding boxes, confidence scores)
- Segmentation masks
- Processing time per frame

## Examples

### Example 1: Basic Zero-Shot Detection

```bash
python -m bronze_detection.cli museum_video.mp4 \
    --model yolov8n.pt \
    --text "bronze human head statue"
```

### Example 2: High-Precision Detection

```bash
python -m bronze_detection.cli artifact_footage.mp4 \
    --model yolov8n.pt \
    --text "ancient Chinese bronze bust" \
    --confidence 0.8 \
    --output high_confidence_results.json
```

### Example 3: One-Shot with Reference Image

```bash
python -m bronze_detection.cli exhibition_video.mp4 \
    --model yolov8n.pt \
    --image sanxingdui_reference.jpg \
    --mode batch \
    --output exhibition_detections.json
```

### Example 4: Realtime Processing

```bash
python -m bronze_detection.cli live_stream.mp4 \
    --model yolov8n.pt \
    --text "bronze head" \
    --mode realtime \
    --verbose
```

## Error Handling

The CLI provides clear error messages for common issues:

- **Video file not found**: Check the video path
- **Model file not found**: Verify the model path
- **Invalid threshold values**: Ensure thresholds are between 0.0 and 1.0
- **Missing detection mode**: Provide either `--text` or `--image`
- **Both modes specified**: Use only one detection mode at a time

## Backend Information

The system automatically detects and uses:
- **MPS** (Metal Performance Shaders) on Apple Silicon for GPU acceleration
- **CPU** as fallback on other systems

The active backend is displayed in the output.

## Getting Help

Display help information:

```bash
python -m bronze_detection.cli --help
```
