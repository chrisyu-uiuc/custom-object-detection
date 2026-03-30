"""Visualize detections by drawing bounding boxes on video frames."""

import cv2
import numpy as np
from pathlib import Path
import argparse

from bronze_detection.pipeline import BronzeDetectionPipeline
from bronze_detection.config import DetectionConfig, ProcessingMode


def draw_detections(frame_data, detections, similarity_threshold=0.5):
    """Draw bounding boxes on frame for high-similarity detections.
    
    Args:
        frame_data: Frame image data (numpy array)
        detections: List of Detection objects
        similarity_threshold: Minimum similarity to draw box
        
    Returns:
        Annotated frame
    """
    annotated = frame_data.copy()
    
    for detection in detections:
        # Only draw if similarity is above threshold
        if detection.similarity_score >= similarity_threshold:
            bbox = detection.bbox
            
            # Draw rectangle (green for high similarity)
            color = (0, 255, 0)  # Green in BGR
            thickness = 3
            cv2.rectangle(
                annotated,
                (bbox.x1, bbox.y1),
                (bbox.x2, bbox.y2),
                color,
                thickness
            )
            
            # Add label with confidence and similarity
            label = f"{detection.class_label} {detection.confidence:.2f} | Sim: {detection.similarity_score:.2f}"
            
            # Draw label background
            (label_width, label_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            cv2.rectangle(
                annotated,
                (bbox.x1, bbox.y1 - label_height - 10),
                (bbox.x1 + label_width, bbox.y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                annotated,
                label,
                (bbox.x1, bbox.y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),  # Black text
                2
            )
    
    return annotated


def create_annotated_video(
    video_path,
    model_path,
    reference_image,
    output_path,
    similarity_threshold=0.5,
    confidence_threshold=0.5
):
    """Create annotated video with bounding boxes on matching detections.
    
    Args:
        video_path: Input video path
        model_path: YOLO model path
        reference_image: Reference image path for one-shot detection
        output_path: Output video path
        similarity_threshold: Minimum similarity to draw boxes
        confidence_threshold: Minimum detection confidence
    """
    print(f"Processing video: {video_path}")
    print(f"Reference image: {reference_image}")
    print(f"Similarity threshold: {similarity_threshold}")
    
    # Initialize pipeline
    config = DetectionConfig(
        confidence_threshold=confidence_threshold,
        processing_mode=ProcessingMode.BATCH
    )
    
    pipeline = BronzeDetectionPipeline(model_path, config)
    print(f"Backend: {pipeline.get_backend_info()}")
    
    # Process video
    print("Running detection...")
    results = pipeline.process_video(
        video_path=video_path,
        reference_image=reference_image
    )
    
    print(f"Processed {len(results)} frames")
    
    # Count high-similarity detections
    high_sim_count = sum(
        1 for r in results 
        for d in r.detections 
        if d.similarity_score >= similarity_threshold
    )
    print(f"Found {high_sim_count} detections with similarity >= {similarity_threshold}")
    
    # Open input video to get properties
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create output video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Creating annotated video: {output_path}")
    print(f"Resolution: {width}x{height}, FPS: {fps}")
    
    # Reset video to beginning
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    # Process each frame
    frame_idx = 0
    for result in results:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Draw detections on frame
        annotated_frame = draw_detections(
            frame,
            result.detections,
            similarity_threshold
        )
        
        # Write frame to output
        out.write(annotated_frame)
        
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"Processed {frame_idx}/{len(results)} frames...")
    
    # Cleanup
    cap.release()
    out.release()
    
    print(f"\nDone! Annotated video saved to: {output_path}")
    print(f"Total frames: {frame_idx}")


def main():
    parser = argparse.ArgumentParser(
        description='Visualize one-shot detections with bounding boxes'
    )
    
    parser.add_argument('video', help='Input video file')
    parser.add_argument('--model', required=True, help='YOLO model path')
    parser.add_argument('--image', required=True, help='Reference image path')
    parser.add_argument('--output', default='annotated_output.mp4', help='Output video path')
    parser.add_argument(
        '--similarity',
        type=float,
        default=0.5,
        help='Minimum similarity threshold to draw boxes (0.0-1.0)'
    )
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.5,
        help='Detection confidence threshold (0.0-1.0)'
    )
    
    args = parser.parse_args()
    
    create_annotated_video(
        video_path=args.video,
        model_path=args.model,
        reference_image=args.image,
        output_path=args.output,
        similarity_threshold=args.similarity,
        confidence_threshold=args.confidence
    )


if __name__ == '__main__':
    main()
