"""Quick test to verify real-time capability with frame skipping."""

import time
from bronze_detection.config import DetectionConfig, ProcessingMode
from bronze_detection.pipeline import BronzeDetectionPipeline

def test_realtime_speed():
    """Test if we can achieve real-time with frame skipping."""
    
    video_path = "bronze_detection/three-star.mp4"
    model_path = "yolov8n.pt"
    reference_image = "bronze_detection/ref1.png"
    
    # Initialize with fast mode
    config = DetectionConfig(
        confidence_threshold=0.5,
        nms_threshold=0.45,
        processing_mode=ProcessingMode.BATCH
    )
    
    print("Testing real-time capability...")
    print("="*60)
    
    pipeline = BronzeDetectionPipeline(
        model_path=model_path,
        config=config,
        fast_mode=True
    )
    
    # Get video info
    import cv2
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    cap.release()
    
    print(f"Video: {fps:.2f} FPS, {total_frames} frames, {duration:.1f}s duration")
    print()
    
    # Test 1: Process first 30 frames to measure speed
    print("Test 1: Processing first 30 frames...")
    start = time.time()
    
    results = pipeline.process_video(
        video_path=video_path,
        reference_image=reference_image
    )
    
    # Only count first 30 frames
    test_frames = min(30, len(results))
    elapsed = time.time() - start
    processing_fps = test_frames / elapsed
    
    print(f"  Processed {test_frames} frames in {elapsed:.2f}s")
    print(f"  Processing speed: {processing_fps:.2f} FPS")
    print()
    
    # Calculate real-time scenarios
    print("Real-time Analysis:")
    print("-"*60)
    
    scenarios = [
        (1, "Process every frame"),
        (2, "Process every 2nd frame"),
        (3, "Process every 3rd frame"),
    ]
    
    for skip, desc in scenarios:
        required_fps = fps / skip
        can_do_realtime = processing_fps >= required_fps
        status = "✓ YES" if can_do_realtime else "✗ NO"
        
        print(f"{desc:30s} | Need: {required_fps:5.2f} FPS | {status}")
    
    print("-"*60)
    print()
    
    # Recommendation
    if processing_fps >= fps:
        print("✓ Can process in REAL-TIME without skipping frames!")
    elif processing_fps >= fps / 2:
        print("✓ Can process in REAL-TIME by skipping every other frame")
        print(f"  Use: --mode realtime (already implemented)")
    elif processing_fps >= fps / 3:
        print("✓ Can process in REAL-TIME by skipping 2 out of 3 frames")
    else:
        print("✗ Cannot achieve real-time even with frame skipping")
    
    print()
    print("="*60)


if __name__ == '__main__':
    test_realtime_speed()
