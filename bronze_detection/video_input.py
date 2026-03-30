"""Video input handling for the bronze artifact detection system."""

import cv2
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

from bronze_detection.errors import (
    FileNotFoundError,
    CorruptedVideoError,
    UnsupportedFormatError
)


@dataclass
class VideoMetadata:
    """Metadata for a video file."""
    frame_rate: float
    width: int
    height: int
    duration: float
    total_frames: int


class VideoStream:
    """Wrapper for OpenCV video capture."""
    
    def __init__(self, capture: cv2.VideoCapture, file_path: str):
        """Initialize video stream.
        
        Args:
            capture: OpenCV VideoCapture object
            file_path: Path to the video file
        """
        self.capture = capture
        self.file_path = file_path
    
    def read(self):
        """Read next frame from video.
        
        Returns:
            Tuple of (success, frame) where success is bool and frame is ndarray
        """
        return self.capture.read()
    
    def release(self):
        """Release video capture resources."""
        self.capture.release()
    
    def get(self, prop_id: int):
        """Get video property.
        
        Args:
            prop_id: OpenCV property ID
            
        Returns:
            Property value
        """
        return self.capture.get(prop_id)
    
    def set(self, prop_id: int, value: float):
        """Set video property.
        
        Args:
            prop_id: OpenCV property ID
            value: Property value
        """
        return self.capture.set(prop_id, value)


class VideoInputHandler:
    """Handles video file input and validation."""
    
    SUPPORTED_FORMATS = {'.mp4', '.avi', '.mov'}
    
    def open_video(self, file_path: str) -> VideoStream:
        """Open a video file and return a stream object.
        
        Args:
            file_path: Path to the video file
            
        Returns:
            VideoStream object for reading frames
            
        Raises:
            FileNotFoundError: If video file does not exist
            CorruptedVideoError: If video file cannot be opened or is corrupted
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(
                f"Video file not found",
                file_path=file_path
            )
        
        capture = cv2.VideoCapture(file_path)
        
        if not capture.isOpened():
            raise CorruptedVideoError(
                f"Failed to open video file. The file may be corrupted or in an unsupported format.",
                file_path=file_path
            )
        
        # Try to read first frame to verify video is readable
        ret, _ = capture.read()
        if not ret:
            capture.release()
            raise CorruptedVideoError(
                f"Video file appears to be corrupted. Unable to read frames from the video.",
                file_path=file_path,
                frame_number=0
            )
        
        # Reset to beginning
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        return VideoStream(capture, file_path)
    
    def validate_format(self, file_path: str) -> bool:
        """Check if the video format is supported.
        
        Args:
            file_path: Path to the video file
            
        Returns:
            True if format is supported (MP4, AVI, MOV), False otherwise
        """
        path = Path(file_path)
        return path.suffix.lower() in self.SUPPORTED_FORMATS
    
    def get_video_metadata(self, stream: VideoStream) -> VideoMetadata:
        """Extract metadata from video stream.
        
        Args:
            stream: VideoStream object
            
        Returns:
            VideoMetadata containing frame rate, resolution, duration, and frame count
        """
        frame_rate = stream.get(cv2.CAP_PROP_FPS)
        width = int(stream.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(stream.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Calculate duration from frame count and frame rate
        duration = total_frames / frame_rate if frame_rate > 0 else 0.0
        
        return VideoMetadata(
            frame_rate=frame_rate,
            width=width,
            height=height,
            duration=duration,
            total_frames=total_frames
        )
