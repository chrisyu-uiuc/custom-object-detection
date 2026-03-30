"""Create a video demo showing real-time bronze detection with fast mode."""

import cv2
import time
import numpy as np
from bronze_detection.config import DetectionConfig, ProcessingMode
from bronze_detection.pipeline import BronzeDetectionPipeline
from bronze_detection.detection_engine import DetectionEngine
from bronze_detection.models import Frame

def create_realtime_video(video_path, model_path, reference_image, output_path, 
                          skip_frames=2, similarity_threshold=0.5):
    """
    Create a video with real-time detection visualization.
    
    Args:
        video_path: Input video path
        model_path: YOLO model path
        reference_image: Reference image path
        output_path: Output video path
        skip_frames: Process every Nth frame (2 = every other frame)
        similarity_threshold: Minimum similarity to show detection
    """
    print("="*70)
    print("REAL-TIME BRONZE DETECTION VIDEO GENERATOR")
    print("="*70)
    
    # Initialize pipeline with fast mode
    config = DetectionConfig(
        confidence_threshold=0.5,
        nms_threshold=0.45,
        processing_mode=ProcessingMode.REALTIME
    )
    
    print("\n[1/5] Initializing pipeline with FAST mode...")
    pipeline = BronzeDetectionPipeline(
        model_path=model_path,
        config=config,
        fast_mode=True  # Fast mode enabled!
    )
    
    # Initialize detection engine
    engine = DetectionEngine(pipeline.model, fast_mode=True)
    
    # Encode reference image
    if engine.similarity_matcher:
        engine.similarity_matcher.encode_reference_image(reference_image)
    else:
        raise RuntimeError("Similarity matcher not initialized")
    
    # Open input video
    print("[2/5] Opening input video...")
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"  Video: {width}x{height}, {fps:.2f} FPS, {total_frames} frames")
    print(f"  Processing every {skip_frames} frame(s)")
    print(f"  Target speed: {fps/skip_frames:.2f} FPS")
    
    # Create output video
    print(f"[3/5] Creating output video: {output_path}")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Process video
    print("[4/5] Processing frames...")
    frame_count = 0
    processed_count = 0
    detection_count = 0
    start_time = time.time()
    last_detections = []
    
    while cap.isOpened():
        ret, frame_data = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Process frame or reuse last detections
        if frame_count % skip_frames == 1:  # Process this frame
            timestamp = frame_count / fps
            frame = Frame(
                frame_id=f"frame_{frame_count:06d}",
                image_data=frame_data,
                timestamp=timestamp,
                width=width,
                height=height
            )
            
            # Detect objects
            detections = engine.detect_with_image(frame, reference_image, config)
            last_detections = detections
            processed_count += 1
            
            # Count high-quality detections
            detection_count += sum(1 for d in detections if d.similarity_score >= similarity_threshold)
        else:
            # Reuse last detections for skipped frames
            detections = last_detections
        
        # Draw detections on frame
        result_frame = frame_data.copy()
        
        for det in detections:
            if det.similarity_score >= similarity_threshold:
                x1, y1, x2, y2 = int(det.bbox.x1), int(det.bbox.y1), int(det.bbox.x2), int(det.bbox.y2)
                
                # Color based on similarity score
                if det.similarity_score >= 0.9:
                    color = (0, 255, 0)  # Green - excellent match
                    thickness = 3
                elif det.similarity_score >= 0.7:
                    color = (0, 255, 255)  # Yellow - good match
                    thickness = 2
                else:
                    color = (0, 165, 255)  # Orange - ok match
                    thickness = 2
                
                # Draw bounding box
                cv2.rectangle(result_frame, (x1, y1), (x2, y2), color, thickness)
                
                # Draw label with background
                label = f"{det.class_label} {det.similarity_score:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(result_frame, (x1, y1-25), (x1+label_size[0]+10, y1), color, -1)
                cv2.putText(result_frame, label, (x1+5, y1-8),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Add info overlay
        elapsed = time.time() - start_time
        processing_fps = processed_count / elapsed if elapsed > 0 else 0
        
        # Semi-transparent background for text
        overlay = result_frame.copy()
        cv2.rectangle(overlay, (10, 10), (width-10, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, result_frame, 0.4, 0, result_frame)
        
        # Info text
        info_lines = [
            f"REAL-TIME MODE (Fast + Skip {skip_frames})",
            f"Processing: {processing_fps:.1f} FPS | Frame: {frame_count}/{total_frames}",
            f"Detections: {len([d for d in detections if d.similarity_score >= similarity_threshold])} objects"
        ]
        
        y_offset = 30
        for line in info_lines:
            cv2.putText(result_frame, line, (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_offset += 25
        
        # Write frame
        out.write(result_frame)
        
        # Progress update
        if frame_count % 50 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"  Progress: {progress:.1f}% ({frame_count}/{total_frames}) | {processing_fps:.2f} FPS")
    
    # Cleanup
    cap.release()
    out.release()
    
    # Final stats
    elapsed = time.time() - start_time
    print("\n[5/5] Video generation complete!")
    print("\n" + "="*70)
    print("FINAL STATISTICS")
    print("="*70)
    print(f"Total frames:        {frame_count}")
    print(f"Processed frames:    {processed_count}")
    print(f"Skipped frames:      {frame_count - processed_count}")
    print(f"Processing speed:    {processed_count/elapsed:.2f} FPS")
    print(f"Total time:          {elapsed:.1f}s")
    print(f"Total detections:    {detection_count}")
    print(f"Output video:        {output_path}")
    print(f"Real-time capable:   {'YES ✓' if processed_count/elapsed >= fps/skip_frames else 'NO ✗'}")
    print("="*70)
    
    return output_path


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 5:
        print("Usage: python create_realtime_video.py <input_video> <model> <reference_image> <output_video> [skip_frames] [similarity_threshold]")
        print("\nExample:")
        print("  python create_realtime_video.py bronze_detection/three-star.mp4 yolov8n.pt bronze_detection/ref1.png realtime_output.mp4 2 0.7")
        print("\nParameters:")
        print("  skip_frames: Process every Nth frame (default: 2)")
        print("    1 = all frames (slowest)")
        print("    2 = every other frame (2x faster, real-time)")
        print("    3 = every 3rd frame (3x faster)")
        print("  similarity_threshold: Min similarity to show (default: 0.5)")
        print("    0.5 = show all matches")
        print("    0.7 = show good matches")
        print("    0.9 = show excellent matches only")
        sys.exit(1)
    
    input_video = sys.argv[1]
    model = sys.argv[2]
    ref_image = sys.argv[3]
    output_video = sys.argv[4]
    skip = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    threshold = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
    
    create_realtime_video(input_video, model, ref_image, output_video, skip, threshold)
