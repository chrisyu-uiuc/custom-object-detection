"""Fast visualization with optimized similarity matching."""

import cv2
import numpy as np
from pathlib import Path
import argparse

from bronze_detection.pipeline import BronzeDetectionPipeline
from bronze_detection.config import DetectionConfig, ProcessingMode


def draw_detections(frame_data, detections, similarity_threshold=0.9):
    """Draw bounding boxes on frame for high-similarity detections."""
    annotated = frame_data.copy()
    
    for detection in detections:
        if detection.similarity_score >= similarity_threshold:
            bbox = detection.bbox
            
            # Green box for high similarity
            color = (0, 255, 0)
            thickness = 3
            cv2.rectangle(
                annotated,
                (bbox.x1, bbox.y1),
                (bbox.x2, bbox.y2),
                color,
                thickness
            )
            
            # Label
            label = f"{detection.class_label} | Sim: {detection.similarity_score:.2f}"
            
            # Background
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
            
            # Text
            cv2.putText(
                annotated,
                label,
                (bbox.x1, bbox.y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )
    
    return annotated


# Run fast detection
print("Running FAST MODE detection...")
config = DetectionConfig(processing_mode=ProcessingMode.BATCH)
pipeline = BronzeDetectionPipeline(
    model_path="yolov8n.pt",
    config=config,
    fast_mode=True
)

print(f"Backend: {pipeline.get_backend_info()}")
print("Processing video...")

results = pipeline.process_video(
    video_path="bronze_detection/three-star.mp4",
    reference_image="bronze_detection/ref1.png"
)

print(f"Processed {len(results)} frames")

# Count high-confidence detections
high_conf = sum(
    1 for r in results 
    for d in r.detections 
    if d.similarity_score >= 0.9
)
print(f"Found {high_conf} detections with similarity >= 0.9")

# Create video
cap = cv2.VideoCapture("bronze_detection/three-star.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('fast_bronze_head_90.mp4', fourcc, fps, (width, height))

print(f"Creating video: {width}x{height} @ {fps} FPS")

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

for idx, result in enumerate(results):
    ret, frame = cap.read()
    if not ret:
        break
    
    annotated = draw_detections(frame, result.detections, 0.9)
    out.write(annotated)
    
    if (idx + 1) % 100 == 0:
        print(f"Processed {idx + 1}/{len(results)} frames...")

cap.release()
out.release()

print(f"\n✅ Done! Video saved: fast_bronze_head_90.mp4")
