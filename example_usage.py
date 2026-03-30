"""Example usage of the Bronze Detection Pipeline.

This script demonstrates how to use the bronze artifact detection system
to process video files in both zero-shot and one-shot modes.
"""

from bronze_detection import BronzeDetectionPipeline, DetectionConfig, ProcessingMode

# Example 1: Zero-shot detection with text prompt
def example_zero_shot():
    """Example of zero-shot detection using text prompts."""
    print("=" * 60)
    print("Example 1: Zero-Shot Detection (Text-Based)")
    print("=" * 60)
    
    # Initialize pipeline with model
    config = DetectionConfig(
        confidence_threshold=0.5,
        nms_threshold=0.45,
        processing_mode=ProcessingMode.BATCH
    )
    
    pipeline = BronzeDetectionPipeline(
        model_path="yolov8n.pt",  # Replace with your YOLO model path
        config=config
    )
    
    # Print backend information
    print(pipeline.get_backend_info())
    
    # Process video with text prompt
    results = pipeline.process_video(
        video_path="path/to/your/video.mp4",
        text_prompt="bronze human head statue"
    )
    
    # Print results
    print(f"\nProcessed {len(results)} frames")
    for result in results[:3]:  # Show first 3 frames
        print(f"\nFrame: {result.frame_id}")
        print(f"  Timestamp: {result.timestamp:.2f}s")
        print(f"  Detections: {len(result.detections)}")
        print(f"  Processing time: {result.processing_time:.2f}ms")
    
    # Save results to JSON
    pipeline.save_results(results, "detection_results.json")
    print("\nResults saved to detection_results.json")


# Example 2: One-shot detection with reference image
def example_one_shot():
    """Example of one-shot detection using a reference image."""
    print("\n" + "=" * 60)
    print("Example 2: One-Shot Detection (Visual-Based)")
    print("=" * 60)
    
    # Initialize pipeline
    config = DetectionConfig(
        confidence_threshold=0.4,
        processing_mode=ProcessingMode.REALTIME
    )
    
    pipeline = BronzeDetectionPipeline(
        model_path="yolov8n.pt",
        config=config
    )
    
    # Process video with reference image
    results = pipeline.process_video(
        video_path="path/to/your/video.mp4",
        reference_image="path/to/reference/bronze_statue.jpg"
    )
    
    # Print results with similarity scores
    print(f"\nProcessed {len(results)} frames")
    for result in results[:3]:
        print(f"\nFrame: {result.frame_id}")
        for i, detection in enumerate(result.detections):
            print(f"  Detection {i+1}:")
            print(f"    Confidence: {detection.confidence:.2f}")
            print(f"    Similarity: {detection.similarity_score:.2f}")
            print(f"    BBox: ({detection.bbox.x1}, {detection.bbox.y1}) to "
                  f"({detection.bbox.x2}, {detection.bbox.y2})")


# Example 3: Custom configuration
def example_custom_config():
    """Example with custom configuration."""
    print("\n" + "=" * 60)
    print("Example 3: Custom Configuration")
    print("=" * 60)
    
    # Create custom configuration
    config = DetectionConfig(
        confidence_threshold=0.7,  # Higher threshold for fewer false positives
        nms_threshold=0.3,         # Lower NMS for less overlap
        processing_mode=ProcessingMode.BATCH
    )
    
    pipeline = BronzeDetectionPipeline("yolov8n.pt", config)
    
    print(f"Configuration:")
    print(f"  Confidence threshold: {config.confidence_threshold}")
    print(f"  NMS threshold: {config.nms_threshold}")
    print(f"  Processing mode: {config.processing_mode.value}")
    print(f"  Backend: {config.backend.value}")


if __name__ == "__main__":
    print("Bronze Artifact Detection System - Usage Examples")
    print("=" * 60)
    print("\nNote: Update the file paths before running these examples!")
    print()
    
    # Uncomment the examples you want to run:
    # example_zero_shot()
    # example_one_shot()
    example_custom_config()
