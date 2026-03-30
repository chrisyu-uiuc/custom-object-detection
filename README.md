# Bronze Artifact Detection System

A video analysis system for detecting bronze head statues (particularly ancient Chinese artifacts like Sanxingdui bronze heads) using YOLO-E. The system supports both text-based (zero-shot) and visual-based (one-shot) detection modes with instance segmentation.

## Features

- Zero-shot detection using text prompts
- One-shot detection using reference images
- Instance segmentation masks for detected objects
- Apple Silicon MPS acceleration with CPU fallback
- Real-time and batch processing modes
- Structured JSON output

## Installation

```bash
pip install -e .
```

## Project Structure

```
bronze-artifact-detection/
├── bronze_detection/
│   ├── __init__.py
│   ├── config.py              # Configuration and backend detection
│   ├── models.py              # Data models
│   ├── video_input.py         # Video input handling
│   ├── frame_extractor.py     # Frame extraction
│   ├── model_manager.py       # YOLO-E model management
│   ├── detection_engine.py    # Detection engine
│   ├── segmentation.py        # Segmentation processing
│   ├── result_formatter.py    # Result formatting
│   ├── pipeline.py            # Main detection pipeline
│   └── errors.py              # Custom exceptions
├── tests/
│   ├── test_pipeline.py       # Pipeline integration tests
│   └── ...
├── example_usage.py           # Usage examples
├── pyproject.toml
└── README.md
```

## Requirements

- Python 3.9+
- PyTorch 2.0+
- ultralytics (YOLO)
- OpenCV
- Pillow
- hypothesis (for property testing)

## Usage

### Command-Line Interface

The system provides a command-line interface for easy video processing:

#### Zero-Shot Detection (Text-Based)

```bash
# Basic usage with text prompt
python -m bronze_detection.cli video.mp4 \
    --model yolo_model.pt \
    --text "bronze human head statue"

# With custom thresholds
python -m bronze_detection.cli video.mp4 \
    --model yolo_model.pt \
    --text "ancient Chinese bronze bust" \
    --confidence 0.7 \
    --nms 0.5

# Save results to JSON file
python -m bronze_detection.cli video.mp4 \
    --model yolo_model.pt \
    --text "Sanxingdui bronze head" \
    --output results.json
```

#### One-Shot Detection (Visual-Based)

```bash
# Detection with reference image
python -m bronze_detection.cli video.mp4 \
    --model yolo_model.pt \
    --image reference_bronze.jpg

# With realtime processing mode
python -m bronze_detection.cli video.mp4 \
    --model yolo_model.pt \
    --image reference.jpg \
    --mode realtime
```

#### CLI Options

- `video`: Path to input video file (MP4, AVI, or MOV)
- `--model`: Path to YOLO-E model weights (required)
- `--text`: Text prompt for zero-shot detection
- `--image`: Reference image for one-shot detection (JPEG, PNG, or BMP)
- `--confidence`: Confidence threshold (0.0-1.0, default: 0.5)
- `--nms`: NMS threshold (0.0-1.0, default: 0.45)
- `--mode`: Processing mode (`batch` or `realtime`, default: batch)
- `--output`: Path to save results as JSON file
- `--verbose`: Enable verbose logging

### Python API

### Basic Example: Zero-Shot Detection

```python
from bronze_detection import BronzeDetectionPipeline, DetectionConfig, ProcessingMode

# Initialize pipeline
config = DetectionConfig(
    confidence_threshold=0.5,
    nms_threshold=0.45,
    processing_mode=ProcessingMode.BATCH
)

pipeline = BronzeDetectionPipeline(
    model_path="path/to/yolo_model.pt",
    config=config
)

# Process video with text prompt
results = pipeline.process_video(
    video_path="video.mp4",
    text_prompt="bronze human head statue"
)

# Save results
pipeline.save_results(results, "results.json")
```

### One-Shot Detection with Reference Image

```python
# Process video with reference image
results = pipeline.process_video(
    video_path="video.mp4",
    reference_image="reference_bronze.jpg"
)

# Access detection results
for result in results:
    print(f"Frame {result.frame_id}: {len(result.detections)} detections")
    for detection in result.detections:
        print(f"  Confidence: {detection.confidence:.2f}")
        print(f"  Similarity: {detection.similarity_score:.2f}")
        print(f"  BBox: {detection.bbox}")
```

### Configuration Options

```python
config = DetectionConfig(
    confidence_threshold=0.5,    # Detection confidence threshold (0.0-1.0)
    nms_threshold=0.45,          # Non-maximum suppression threshold (0.0-1.0)
    processing_mode=ProcessingMode.BATCH,  # BATCH or REALTIME
    backend=Backend.MPS          # MPS (Apple Silicon) or CPU
)
```

### Processing Modes

- **BATCH**: Processes all frames in the video (slower but complete)
- **REALTIME**: May skip frames if processing lags behind video frame rate (faster)

### Backend Selection

The system automatically detects and uses:
- **MPS** (Metal Performance Shaders) on Apple Silicon for GPU acceleration
- **CPU** as fallback on other systems

Check active backend:
```python
print(pipeline.get_backend_info())
```

## Examples

See `example_usage.py` for complete working examples.

## Testing

Run the test suite:
```bash
pytest tests/
```

Run with coverage:
```bash
pytest tests/ --cov=bronze_detection
```
