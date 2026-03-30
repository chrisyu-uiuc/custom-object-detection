# Implementation Plan: Bronze Artifact Detection System

## Overview

This implementation plan breaks down the bronze artifact detection system into discrete coding tasks. The system will be built in Python using YOLO-E for object detection and instance segmentation, with support for both zero-shot (text-based) and one-shot (image-based) detection modes. The implementation prioritizes Apple Silicon MPS acceleration while maintaining CPU fallback capability.

## Tasks

- [x] 1. Set up project structure and dependencies
  - Create Python package structure with appropriate modules
  - Set up `pyproject.toml` or `requirements.txt` with dependencies: PyTorch, ultralytics (YOLO), OpenCV, Pillow, hypothesis (for property testing)
  - Configure MPS backend detection for Apple Silicon
  - Create configuration file structure for detection parameters
  - _Requirements: 6.1, 6.2, 8.1, 8.2_

- [x] 2. Implement core data models
  - [x] 2.1 Create data classes for Frame, BoundingBox, Detection, Mask, DetectionResult, DetectionConfig
    - Define dataclasses with type hints matching design document
    - Implement validation methods for configuration parameters (threshold ranges)
    - _Requirements: 8.3, 8.4_
  
  - [ ]* 2.2 Write property test for configuration validation
    - **Property 14: Configuration Threshold Validation**
    - **Validates: Requirements 8.3, 8.4**
  
  - [ ]* 2.3 Write unit tests for data models
    - Test valid configuration creation
    - Test edge cases for threshold boundaries (0.0, 1.0)
    - _Requirements: 8.3, 8.4_

- [x] 3. Implement VideoInputHandler and FrameExtractor
  - [x] 3.1 Create VideoInputHandler class
    - Implement `open_video()` to read video files using OpenCV
    - Implement `validate_format()` to check for MP4, AVI, MOV support
    - Implement `get_video_metadata()` to extract frame rate, resolution, duration
    - Add error handling for invalid/corrupted video files
    - _Requirements: 1.1, 1.3, 1.4_
  
  - [x] 3.2 Create FrameExtractor class
    - Implement `extract_frames()` with support for REALTIME and BATCH modes
    - Ensure frames include sequential IDs and monotonically increasing timestamps
    - Implement frame skipping logic for REALTIME mode
    - _Requirements: 1.1, 1.2, 7.2, 7.3, 7.4_
  
  - [ ]* 3.3 Write property test for frame extraction ordering
    - **Property 1: Frame Extraction Preserves Order and Timing**
    - **Validates: Requirements 1.1, 1.2**
  
  - [ ]* 3.4 Write property test for invalid video input
    - **Property 2: Invalid Video Input Produces Descriptive Errors**
    - **Validates: Requirements 1.4**
  
  - [ ]* 3.5 Write property test for batch mode completeness
    - **Property 13: Batch Mode Processes All Frames**
    - **Validates: Requirements 7.2, 7.4**
  
  - [ ]* 3.6 Write unit tests for video input handling
    - Test specific video formats (MP4, AVI, MOV)
    - Test real-time mode frame skipping behavior
    - Test empty video handling
    - _Requirements: 1.3, 7.3_

- [x] 4. Checkpoint - Ensure video processing tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Implement ModelManager
  - [x] 5.1 Create ModelManager class
    - Implement `load_model()` to load YOLO-E weights
    - Implement `configure_backend()` to select MPS or CPU
    - Implement `verify_mps_availability()` to check for Apple Silicon support
    - Add error handling for model loading failures with model path in error message
    - Log backend selection (MPS or CPU) during initialization
    - _Requirements: 6.1, 6.2, 6.3, 9.2_
  
  - [ ]* 5.2 Write property test for backend reporting
    - **Property 12: Backend Initialization Reports Active Backend**
    - **Validates: Requirements 6.3**
  
  - [ ]* 5.3 Write property test for model loading errors
    - **Property 17: Model Loading Errors Include Model Path**
    - **Validates: Requirements 9.2**
  
  - [ ]* 5.4 Write unit tests for ModelManager
    - Test MPS backend selection on Apple Silicon
    - Test CPU fallback when MPS unavailable
    - Test model loading with invalid path
    - _Requirements: 6.1, 6.2, 9.2_

- [ ] 6. Implement DetectionEngine for zero-shot mode
  - [ ] 6.1 Create DetectionEngine class with text-based detection
    - Implement `detect_with_text()` using YOLO-E text prompts
    - Apply confidence threshold and NMS threshold from configuration
    - Validate text prompts (reject empty/whitespace-only prompts)
    - Support multiple text prompts with union behavior
    - Return list of Detection objects with bounding boxes and confidence scores
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 8.1, 8.2_
  
  - [ ]* 6.2 Write property test for text-based detection
    - **Property 3: Text-Based Detection Returns Results**
    - **Validates: Requirements 2.1**
  
  - [ ]* 6.3 Write property test for whitespace prompt rejection
    - **Property 4: Whitespace-Only Text Prompts Are Rejected**
    - **Validates: Requirements 2.4**
  
  - [ ]* 6.4 Write property test for multiple prompts union behavior
    - **Property 5: Multiple Text Prompts Produce Union of Detections**
    - **Validates: Requirements 2.3**
  
  - [ ]* 6.5 Write property test for configuration effect on detections
    - **Property 15: Configuration Changes Affect Detection Behavior**
    - **Validates: Requirements 8.1**
  
  - [ ]* 6.6 Write unit tests for zero-shot detection
    - Test specific text prompts ("bronze human head statue", "ancient Chinese bronze bust", "Sanxingdui bronze head")
    - Test empty detection results (no objects found)
    - Test confidence threshold filtering
    - _Requirements: 2.2, 8.1_

- [x] 7. Implement DetectionEngine for one-shot mode
  - [x] 7.1 Add visual-based detection to DetectionEngine
    - Implement `detect_with_image()` using YOLO-E reference image
    - Implement `compute_visual_similarity()` to calculate similarity scores
    - Validate reference images (check format, handle corrupted images)
    - Support JPEG, PNG, BMP formats for reference images
    - Return detections with similarity scores
    - _Requirements: 3.1, 3.2, 3.3, 3.4_
  
  - [ ]* 7.2 Write property test for visual-based detection
    - **Property 6: Visual-Based Detection Returns Results**
    - **Validates: Requirements 3.1, 3.4**
  
  - [ ]* 7.3 Write property test for invalid reference images
    - **Property 7: Invalid Reference Images Produce Descriptive Errors**
    - **Validates: Requirements 3.2**
  
  - [ ]* 7.4 Write unit tests for one-shot detection
    - Test specific image formats (JPEG, PNG, BMP)
    - Test similarity score computation
    - Test corrupted image handling
    - _Requirements: 3.3, 3.2_

- [x] 8. Checkpoint - Ensure detection engine tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 9. Implement SegmentationProcessor
  - [x] 9.1 Create SegmentationProcessor class
    - Implement `generate_masks()` to create instance segmentation masks from YOLO-E output
    - Implement `align_mask_with_bbox()` to ensure mask boundaries match bounding boxes
    - Generate one mask per detection
    - Handle empty detection case (return empty mask list)
    - _Requirements: 4.1, 4.2, 4.3, 4.4_
  
  - [ ]* 9.2 Write property test for mask generation
    - **Property 8: Each Detection Has Corresponding Mask**
    - **Validates: Requirements 4.1, 4.2**
  
  - [ ]* 9.3 Write property test for mask-bbox alignment
    - **Property 9: Masks Align With Bounding Boxes**
    - **Validates: Requirements 4.3**
  
  - [ ]* 9.4 Write unit tests for segmentation
    - Test multiple detections produce multiple masks
    - Test empty detection case (no masks)
    - Test mask pixel boundaries
    - _Requirements: 4.2, 4.4_

- [x] 10. Implement ResultFormatter
  - [x] 10.1 Create ResultFormatter class
    - Implement `format_results()` to structure DetectionResult objects
    - Ensure all required fields are included: bbox, confidence, mask, frame_id, timestamp
    - Implement `serialize_to_json()` for JSON encoding
    - Implement JSON deserialization for round-trip support
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5_
  
  - [ ]* 10.2 Write property test for result structure
    - **Property 10: Detection Results Contain Required Fields**
    - **Validates: Requirements 5.1, 5.2, 5.3, 5.4**
  
  - [ ]* 10.3 Write property test for serialization round-trip
    - **Property 11: Detection Result Serialization Round-Trip**
    - **Validates: Requirements 5.5**
  
  - [ ]* 10.4 Write unit tests for result formatting
    - Test JSON serialization format
    - Test result structure with multiple detections
    - _Requirements: 5.5_

- [x] 11. Implement detection mode selection logic
  - [x] 11.1 Create mode selection function
    - Implement logic to select Zero_Shot_Mode when only text prompt provided
    - Implement logic to select One_Shot_Mode when only reference image provided
    - Return error when both text prompt and reference image provided
    - Return error when neither text prompt nor reference image provided
    - _Requirements: 10.1, 10.2, 10.3, 10.4_
  
  - [ ]* 11.2 Write property test for mode selection
    - **Property 19: Detection Mode Selection Is Mutually Exclusive**
    - **Validates: Requirements 10.1, 10.2, 10.3, 10.4**
  
  - [ ]* 11.3 Write unit tests for mode selection
    - Test each input combination (text only, image only, both, neither)
    - _Requirements: 10.1, 10.2, 10.3, 10.4_

- [x] 12. Implement error handling and logging
  - [x] 12.1 Create error handling infrastructure
    - Define custom exception classes for all error types (FileNotFoundError, ModelLoadError, etc.)
    - Implement error message formatting with context information
    - Implement logging system with timestamps and context
    - Ensure frame number included in processing errors
    - Ensure model path included in model loading errors
    - _Requirements: 9.1, 9.2, 9.4_
  
  - [ ]* 12.2 Write property test for error message context
    - **Property 16: Error Messages Include Context Information**
    - **Validates: Requirements 9.1**
  
  - [ ]* 12.3 Write property test for error logging
    - **Property 18: All Errors Are Logged With Timestamps**
    - **Validates: Requirements 9.4**
  
  - [ ]* 12.4 Write unit tests for error handling
    - Test each error type produces correct message format
    - Test logging captures all required information
    - _Requirements: 9.1, 9.2, 9.4_

- [x] 13. Integrate all components into main pipeline
  - [x] 13.1 Create main detection pipeline
    - Wire VideoInputHandler → FrameExtractor → DetectionEngine → SegmentationProcessor → ResultFormatter
    - Implement mode selection at pipeline entry
    - Apply configuration to detection engine
    - Handle errors at each pipeline stage
    - Support both REALTIME and BATCH processing modes
    - _Requirements: 1.1, 2.1, 3.1, 4.1, 5.1, 7.2, 7.4, 10.1, 10.2_
  
  - [ ]* 13.2 Write integration tests
    - Test full pipeline with zero-shot mode
    - Test full pipeline with one-shot mode
    - Test real-time vs batch mode behavior
    - Test MPS vs CPU backend comparison
    - Test error recovery and logging
    - _Requirements: 2.1, 3.1, 7.2, 7.4_

- [x] 14. Create command-line interface
  - [x] 14.1 Implement CLI for the detection system
    - Accept video file path as input
    - Accept text prompt OR reference image path
    - Accept configuration parameters (confidence threshold, NMS threshold, processing mode)
    - Display detection results or save to JSON file
    - Show backend information (MPS or CPU)
    - _Requirements: 2.1, 3.1, 5.5, 6.3, 8.1, 8.2_

- [ ] 15. Final checkpoint - Ensure all tests pass
  - Run full test suite including property tests and unit tests
  - Verify all 19 correctness properties are validated
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Property tests validate universal correctness properties with minimum 100 iterations
- Unit tests validate specific examples and edge cases
- Checkpoints ensure incremental validation throughout development
- The implementation uses Python with PyTorch, ultralytics (YOLO), OpenCV, and hypothesis for property testing
