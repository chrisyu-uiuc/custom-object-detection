"""Frame extraction from video streams."""

import time
from typing import Iterator
from bronze_detection.models import Frame, ProcessingMode
from bronze_detection.video_input import VideoStream
from bronze_detection.errors import FrameExtractionError


class FrameExtractor:
    """Extracts frames from video streams with timing information."""
    
    def extract_frames(
        self, 
        stream: VideoStream, 
        mode: ProcessingMode
    ) -> Iterator[Frame]:
        """Extract frames from video stream based on processing mode.
        
        In REALTIME mode, frames may be skipped if processing cannot keep up
        with the video frame rate. In BATCH mode, all frames are processed.
        
        Args:
            stream: VideoStream to extract frames from
            mode: Processing mode (REALTIME or BATCH)
            
        Yields:
            Frame objects with sequential IDs and monotonically increasing timestamps
        """
        frame_count = 0
        last_process_time = time.time()
        
        # Get video frame rate for timing calculations
        fps = stream.get(5)  # cv2.CAP_PROP_FPS = 5
        frame_duration = 1.0 / fps if fps > 0 else 0.0
        
        while True:
            ret, image_data = stream.read()
            
            if not ret:
                break
            
            # Calculate timestamp based on frame position
            timestamp = frame_count * frame_duration
            
            # Create frame object
            height, width = image_data.shape[:2]
            frame = Frame(
                frame_id=f"frame_{frame_count:06d}",
                timestamp=timestamp,
                image_data=image_data,
                width=width,
                height=height
            )
            
            # In REALTIME mode, skip frames if processing is lagging
            if mode == ProcessingMode.REALTIME:
                current_time = time.time()
                elapsed = current_time - last_process_time
                
                # If we're behind schedule, skip this frame
                if elapsed < frame_duration and frame_count > 0:
                    frame_count += 1
                    continue
                
                last_process_time = current_time
            
            yield frame
            frame_count += 1
    
    def get_frame_at_timestamp(
        self, 
        stream: VideoStream, 
        timestamp: float
    ) -> Frame:
        """Retrieve a specific frame by timestamp.
        
        Args:
            stream: VideoStream to extract frame from
            timestamp: Timestamp in seconds from video start
            
        Returns:
            Frame object at the specified timestamp
            
        Raises:
            FrameExtractionError: If timestamp is invalid or frame cannot be read
        """
        if timestamp < 0:
            raise FrameExtractionError(
                f"Timestamp must be non-negative",
                frame_number=None,
                video_path=stream.file_path
            )
        
        # Get video frame rate
        fps = stream.get(5)  # cv2.CAP_PROP_FPS = 5
        
        if fps <= 0:
            raise FrameExtractionError(
                "Invalid video frame rate",
                frame_number=None,
                video_path=stream.file_path
            )
        
        # Calculate frame number from timestamp
        frame_number = int(timestamp * fps)
        
        # Set video position to desired frame
        stream.set(1, frame_number)  # cv2.CAP_PROP_POS_FRAMES = 1
        
        # Read the frame
        ret, image_data = stream.read()
        
        if not ret:
            raise FrameExtractionError(
                f"Failed to read frame at timestamp {timestamp}s",
                frame_number=frame_number,
                video_path=stream.file_path
            )
        
        # Create and return frame object
        height, width = image_data.shape[:2]
        return Frame(
            frame_id=f"frame_{frame_number:06d}",
            timestamp=timestamp,
            image_data=image_data,
            width=width,
            height=height
        )
