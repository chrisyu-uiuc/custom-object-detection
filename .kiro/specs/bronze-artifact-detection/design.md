# Design Document: Bronze Artifact Detection System

## Overview

The Bronze Artifact Detection System is a video analysis application that leverages YOLO-E (the latest YOLO family model) to detect and segment objects in video files. The system supports two detection modes: zero-shot detection using text prompts and one-shot detection using reference images. It is optimized for Apple Silicon devices using Metal Performance Shaders (MPS) for GPU acceleration.

The system processes video files frame-by-frame, applies the YOLO-E model for object detection and instance segmentation, and returns structured results containing bounding boxes, confidence scores, and pixel-level masks. It supports both real-time and batch processing modes to accommodate different use cases.

## Architecture

The system follows a modular pipeline architecture with clear separation of concerns:

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│   Video     │────▶│   Frame      │────▶│   YOLO-E    │────▶│   Result     │
│   Input     │     │  Extractor   │     │  Detector   │     │  Formatter   │
└─────────────┘     └──────────────┘     └─────────────┘     └──────────────┘
                                                │
                                                │
                                          ┌─────▼──────┐
                                          │   Model    │
                                          │   Config   │
                                          └────────────┘
```

**Key Components:**

1. **Video Input Handler**: Reads video files and validates format compatibility
2. **Frame Extractor**: Extracts individual frames from video with timing metadata
3. **Model Manager**: Loads and configures YOLO-E model with MPS backend
4. **Detection Engine**: Executes inference in either zero-shot or one-shot mode
5. **Segmentation Processor**: Generates instance segmentation masks from model output
6. **Result Formatter**: Structures detection results with bounding boxes, masks, and metadata
7. **Configuration Manager**: Manages detection parameters (confidence threshold, NMS threshold)

## Components and Interfaces

### VideoInputHandler

**Responsibility**: Read and validate video files

**Interface**:
```python
class VideoInputHandler:
    def open_video(file_path: str) -> VideoStream
    def validate_format(file_path: str) -> bool
    def get_video_metadata(stream: VideoStream) -> VideoMetadata
```

**Key Methods**:
- `open_video`: Opens a video file and returns a stream object
- `validate_format`: Checks if the video format is supported (MP4, AVI, MOV)
- `get_video_metadata`: Extracts frame rate, resolution, and duration

### FrameExtractor

**Responsibility**: Extract frames from video stream with timing information

**Interface**:
```python
class FrameExtractor:
    def extract_frames(stream: VideoStream, mode: ProcessingMode) -> Iterator[Frame]
    def get_frame_at_timestamp(stream: VideoStream, timestamp: float) -> Frame
```

**Key Methods**:
- `extract_frames`: Yields frames based on processing mode (real-time skips frames if needed, batch processes all)
- `get_frame_at_timestamp`: Retrieves a specific frame by timestamp

### ModelManager

**Responsibility**: Load YOLO-E model and manage backend configuration

**Interface**:
```python
class ModelManager:
    def load_model(model_path: str) -> YOLOEModel
    def configure_backend() -> Backend
    def verify_mps_availability() -> bool
```

**Key Methods**:
- `load_model`: Loads YOLO-E model weights from disk
- `configure_backend`: Selects MPS if available, otherwise falls back to CPU
- `verify_mps_availability`: Checks if Apple Silicon MPS is available

### DetectionEngine

**Responsibility**: Execute object detection using YOLO-E in zero-shot or one-shot mode

**Interface**:
```python
class DetectionEngine:
    def detect_with_text(frame: Frame, text_prompts: List[str], config: DetectionConfig) -> List[Detection]
    def detect_with_image(frame: Frame, reference_image: Image, config: DetectionConfig) -> List[Detection]
    def compute_visual_similarity(reference: Image, candidate: Detection) -> float
```

**Key Methods**:
- `detect_with_text`: Performs zero-shot detection using text prompts
- `detect_with_image`: Performs one-shot detection using a reference image
- `compute_visual_similarity`: Calculates similarity score between reference and detected object

### SegmentationProcessor

**Responsibility**: Generate instance segmentation masks from detection results

**Interface**:
```python
class SegmentationProcessor:
    def generate_masks(detections: List[Detection], frame: Frame) -> List[Mask]
    def align_mask_with_bbox(mask: Mask, bbox: BoundingBox) -> Mask
```

**Key Methods**:
- `generate_masks`: Creates pixel-level masks for each detection
- `align_mask_with_bbox`: Ensures mask boundaries match bounding box coordinates

### ResultFormatter

**Responsibility**: Structure and serialize detection results

**Interface**:
```python
class ResultFormatter:
    def format_results(detections: List[Detection], masks: List[Mask], frame_id: str, timestamp: float) -> DetectionResult
    def serialize_to_json(results: List[DetectionResult]) -> str
```

**Key Methods**:
- `format_results`: Combines detections, masks, and metadata into structured result
- `serialize_to_json`: Converts results to JSON format for persistence

### ConfigurationManager

**Responsibility**: Manage detection parameters and validate configuration

**Interface**:
```python
class ConfigurationManager:
    def set_confidence_threshold(threshold: float) -> None
    def set_nms_threshold(threshold: float) -> None
    def validate_config(config: DetectionConfig) -> bool
```

**Key Methods**:
- `set_confidence_threshold`: Sets minimum confidence for detections (0.0-1.0)
- `set_nms_threshold`: Sets non-maximum suppression threshold (0.0-1.0)
- `validate_config`: Ensures all configuration values are within valid ranges

## Data Models

### Frame
```python
@dataclass
class Frame:
    frame_id: str          # Unique identifier for the frame
    timestamp: float       # Timestamp in seconds from video start
    image_data: ndarray    # Raw pixel data (H, W, C)
    width: int            # Frame width in pixels
    height: int           # Frame height in pixels
```

### Detection
```python
@dataclass
class Detection:
    bbox: BoundingBox      # Bounding box coordinates
    confidence: float      # Detection confidence score (0.0-1.0)
    class_label: str       # Detected object class
    similarity_score: float # Visual similarity score (one-shot mode only)
```

### BoundingBox
```python
@dataclass
class BoundingBox:
    x1: int  # Top-left x coordinate
    y1: int  # Top-left y coordinate
    x2: int  # Bottom-right x coordinate
    y2: int  # Bottom-right y coordinate
```

### Mask
```python
@dataclass
class Mask:
    mask_data: ndarray     # Binary mask (H, W)
    bbox: BoundingBox      # Associated bounding box
```

### DetectionResult
```python
@dataclass
class DetectionResult:
    frame_id: str                  # Source frame identifier
    timestamp: float               # Frame timestamp
    detections: List[Detection]    # List of detected objects
    masks: List[Mask]             # Instance segmentation masks
    processing_time: float         # Time taken to process frame (ms)
```

### DetectionConfig
```python
@dataclass
class DetectionConfig:
    confidence_threshold: float = 0.5  # Minimum confidence (0.0-1.0)
    nms_threshold: float = 0.45        # NMS threshold (0.0-1.0)
    processing_mode: ProcessingMode    # REALTIME or BATCH
    backend: Backend                   # MPS or CPU
```

### ProcessingMode
```python
class ProcessingMode(Enum):
    REALTIME = "realtime"  # Skip frames if processing lags
    BATCH = "batch"        # Process all frames
```

### Backend
```python
class Backend(Enum):
    MPS = "mps"    # Apple Silicon Metal Performance Shaders
    CPU = "cpu"    # CPU fallback
```

## Correctness Properties


A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.

### Property 1: Frame Extraction Preserves Order and Timing

*For any* valid video file, extracting frames should produce a sequence where frame identifiers are sequential and timestamps are monotonically increasing.

**Validates: Requirements 1.1, 1.2**

### Property 2: Invalid Video Input Produces Descriptive Errors

*For any* corrupted or unreadable video file, the system should return an error message that describes the nature of the failure.

**Validates: Requirements 1.4**

### Property 3: Text-Based Detection Returns Results

*For any* valid text prompt and video frame, zero-shot detection should return a list of detections (possibly empty) without errors.

**Validates: Requirements 2.1**

### Property 4: Whitespace-Only Text Prompts Are Rejected

*For any* string composed entirely of whitespace characters, the system should reject it as a text prompt and return an error.

**Validates: Requirements 2.4**

### Property 5: Multiple Text Prompts Produce Union of Detections

*For any* set of valid text prompts, detections should include objects matching any of the prompts (union behavior, not intersection).

**Validates: Requirements 2.3**

### Property 6: Visual-Based Detection Returns Results

*For any* valid reference image and video frame, one-shot detection should return a list of detections (possibly empty) with similarity scores.

**Validates: Requirements 3.1, 3.4**

### Property 7: Invalid Reference Images Produce Descriptive Errors

*For any* corrupted or unreadable reference image, the system should return an error message that describes the nature of the failure.

**Validates: Requirements 3.2**

### Property 8: Each Detection Has Corresponding Mask

*For any* frame with N detections, the system should generate exactly N instance segmentation masks.

**Validates: Requirements 4.1, 4.2**

### Property 9: Masks Align With Bounding Boxes

*For any* detection with a bounding box and mask, the mask's non-zero pixels should fall within the bounding box coordinates.

**Validates: Requirements 4.3**

### Property 10: Detection Results Contain Required Fields

*For any* detection result, it should contain bounding box coordinates, confidence score, segmentation mask, frame identifier, and timestamp.

**Validates: Requirements 5.1, 5.2, 5.3, 5.4**

### Property 11: Detection Result Serialization Round-Trip

*For any* valid detection result, serializing to JSON then deserializing should produce an equivalent result object.

**Validates: Requirements 5.5**

### Property 12: Backend Initialization Reports Active Backend

*For any* model initialization, the system should report which backend (MPS or CPU) is being used for inference.

**Validates: Requirements 6.3**

### Property 13: Batch Mode Processes All Frames

*For any* video file processed in batch mode, the number of processed frames should equal the total number of frames in the video.

**Validates: Requirements 7.2, 7.4**

### Property 14: Configuration Threshold Validation

*For any* threshold value (confidence or NMS) outside the range [0.0, 1.0], the system should reject the configuration and return an error.

**Validates: Requirements 8.3, 8.4**

### Property 15: Configuration Changes Affect Detection Behavior

*For any* two different confidence threshold values, processing the same frame should produce different detection counts (higher threshold → fewer detections).

**Validates: Requirements 8.1**

### Property 16: Error Messages Include Context Information

*For any* error during video processing, the error message should include the frame number and error type.

**Validates: Requirements 9.1**

### Property 17: Model Loading Errors Include Model Path

*For any* model loading failure, the error message should include the attempted model path.

**Validates: Requirements 9.2**

### Property 18: All Errors Are Logged With Timestamps

*For any* error that occurs, a log entry should be created containing a timestamp and context information.

**Validates: Requirements 9.4**

### Property 19: Detection Mode Selection Is Mutually Exclusive

*For any* input combination, the system should select exactly one detection mode (zero-shot or one-shot) or return an error if the input is ambiguous or missing.

**Validates: Requirements 10.1, 10.2, 10.3, 10.4**

## Error Handling

The system implements comprehensive error handling at each pipeline stage:

**Video Input Errors**:
- Invalid file paths → FileNotFoundError with path information
- Unsupported formats → UnsupportedFormatError with format details
- Corrupted video files → CorruptedVideoError with frame number where corruption detected

**Model Errors**:
- Model file not found → ModelNotFoundError with model path
- Model loading failure → ModelLoadError with detailed error message
- Insufficient memory → OutOfMemoryError with suggestions to reduce batch size or resolution

**Detection Errors**:
- Invalid text prompt (empty/whitespace) → InvalidPromptError
- Invalid reference image → InvalidReferenceImageError with format/corruption details
- Ambiguous detection mode → DetectionModeError indicating conflicting inputs

**Configuration Errors**:
- Invalid threshold values → ConfigurationError with valid range information
- Backend initialization failure → BackendError with fallback information

**Processing Errors**:
- Frame extraction failure → FrameExtractionError with frame number
- Segmentation failure → SegmentationError with detection information

All errors include:
- Timestamp of occurrence
- Context information (frame number, file path, etc.)
- Suggested remediation steps where applicable
- Stack trace for debugging (in debug mode)

## Testing Strategy

The testing strategy employs a dual approach combining unit tests and property-based tests to ensure comprehensive coverage.

**Property-Based Testing**:

Property-based tests validate universal properties across randomly generated inputs. We will use `hypothesis` (Python) for property-based testing with a minimum of 100 iterations per test.

Each property test must be tagged with a comment referencing the design document property:
```python
# Feature: bronze-artifact-detection, Property 1: Frame Extraction Preserves Order and Timing
@given(video=valid_video_strategy())
def test_frame_extraction_preserves_order(video):
    frames = extract_frames(video)
    # Verify sequential frame IDs and monotonic timestamps
    ...
```

**Property Test Coverage**:
- Frame extraction and ordering (Property 1)
- Input validation for text prompts and images (Properties 4, 7)
- Detection result structure and completeness (Property 10)
- Serialization round-trips (Property 11)
- Configuration validation (Property 14)
- Mode selection logic (Property 19)
- Mask-bbox alignment (Property 9)
- Error message content (Properties 2, 16, 17, 18)

**Unit Testing**:

Unit tests verify specific examples, edge cases, and integration points:

- Specific video format support (MP4, AVI, MOV)
- Specific image format support (JPEG, PNG, BMP)
- Specific text prompts ("bronze human head statue", etc.)
- MPS backend selection on Apple Silicon
- CPU fallback when MPS unavailable
- Real-time mode frame skipping under load
- Empty detection results (no objects detected)
- Multiple detections in single frame
- Backend reporting during initialization

**Integration Testing**:

End-to-end tests verify complete pipeline functionality:
- Full video processing in zero-shot mode
- Full video processing in one-shot mode
- Real-time vs batch mode comparison
- MPS vs CPU backend comparison
- Error recovery and logging

**Test Data**:

- Synthetic video files with known frame counts and timing
- Sample bronze artifact images for reference
- Corrupted video/image files for error testing
- Videos with varying resolutions and frame rates
- Reference images of different object types

**Performance Testing**:

While not part of correctness properties, performance benchmarks should be established:
- Frame processing latency on MPS vs CPU
- Memory usage patterns for different video resolutions
- Real-time mode frame skip rates under load
- Batch mode throughput (frames per second)
