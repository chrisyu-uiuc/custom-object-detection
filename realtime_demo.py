"""Real-time bronze detection demo with frame skipping."""

import cv2
import time
import numpy as np
from bronze_detection.config import DetectionConfig, ProcessingMode
from bronze_detection.pipeline import BronzeDetectionPipeline

def run_realtime_demo(video_path, model_path, reference_image, skip_frames=1):
    """
    Run real-time detection demo with frame skipping.
    
    Args:
        video_path: Path to video file
        model_path: Path to YOLO model
        reference_image: Path to reference image
        skip_frames: Process every Nth frame (1=all, 2=every other, etc.)
    """
    # Initialize pipeline with fast mode
    config = DetectionConfig(
        confidence_threshold=0.5,
        nms_threshold=0.45,
        processing_mode=ProcessingMode.REALTIME
    )
    
    print("Initializing pipeline with fast mode...")
    pipeline = BronzeDetectionPipeline(
        model_path=model_path,
        config=config,
        fast_mode=True  # Use fast mode for speed
    )
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {fps:.2f} FPS, {total_frames} frames")
    print(f"Processing every {skip_frames} frame(s)")
    print(f"Target processing speed: {fps/skip_frames:.2f} FPS")
    print("\nPress 'q' to quit\n")
    
    # Encode reference image
    from bronze_detection.detection_engine import DetectionEngine
    from bronze_detection.models import Frame
    
    engine = DetectionEngine(pipeline.model, fast_mode=True)
    engine.encode_reference_image(reference_image)
    
    frame_count = 0
    processed_count = 0
    start_time = time.time()
    last_result_frame = None
    
    while cap.isOpened():
        ret, frame_data = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Skip frames for speed
        if frame_count % skip_frames != 0:
            # Show last processed frame if available
            if last_result_frame is not None:
                cv2.imshow('Real-time Bronze Detection', last_result_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue
        
        # Process this frame
        process_start = time.time()
        
        # Create Frame object
        timestamp = frame_count / fps
        frame = Frame(
            frame_id=f"frame_{frame_count:06d}",
            data=frame_data,
            timestamp=timestamp
        )
        
        # Detect objects
        detections = engine.detect_with_image(frame, reference_image, config)
        
        # Draw detections
        result_frame = frame_data.copy()
        for det in detections:
            if det.similarity_score > 0.5:  # Only show good matches
                x1, y1, x2, y2 = int(det.bbox.x1), int(det.bbox.y1), int(det.bbox.x2), int(det.bbox.y2)
                
                # Color based on similarity
                if det.similarity_score > 0.9:
                    color = (0, 255, 0)  # Green for excellent match
                elif det.similarity_score > 0.7:
                    color = (0, 255, 255)  # Yellow for good match
                else:
                    color = (0, 165, 255)  # Orange for ok match
                
                # Draw box
                cv2.rectangle(result_frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw label
                label = f"{det.class_label} {det.similarity_score:.2f}"
                cv2.putText(result_frame, label, (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        process_time = time.time() - process_start
        processed_count += 1
        
        # Add FPS info
        elapsed = time.time() - start_time
        processing_fps = processed_count / elapsed if elapsed > 0 else 0
        effective_fps = frame_count / elapsed if elapsed > 0 else 0
        
        info_text = f"Processing: {processing_fps:.1f} FPS | Effective: {effective_fps:.1f} FPS | Frame: {frame_count}/{total_frames}"
        cv2.putText(result_frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show frame
        last_result_frame = result_frame
        cv2.imshow('Real-time Bronze Detection', result_frame)
        
        # Print progress
        if processed_count % 10 == 0:
            print(f"Processed {processed_count} frames | {processing_fps:.2f} FPS | {process_time*1000:.1f}ms/frame")
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    
    # Final stats
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"FINAL STATS")
    print(f"{'='*60}")
    print(f"Total frames: {frame_count}")
    print(f"Processed frames: {processed_count}")
    print(f"Skip rate: every {skip_frames} frame(s)")
    print(f"Processing FPS: {processed_count/elapsed:.2f}")
    print(f"Effective FPS: {frame_count/elapsed:.2f}")
    print(f"Real-time capable: {'YES' if frame_count/elapsed >= fps else 'NO'}")
    print(f"{'='*60}")


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 4:
        print("Usage: python realtime_demo.py <video> <model> <reference_image> [skip_frames]")
        print("\nExample:")
        print("  python realtime_demo.py bronze_detection/three-star.mp4 yolov8n.pt bronze_detection/ref1.png 2")
        print("\nSkip frames:")
        print("  1 = process every frame (slowest, most accurate)")
        print("  2 = process every other frame (2x faster)")
        print("  3 = process every 3rd frame (3x faster)")
        sys.exit(1)
    
    video = sys.argv[1]
    model = sys.argv[2]
    ref_img = sys.argv[3]
    skip = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    
    run_realtime_demo(video, model, ref_img, skip)
