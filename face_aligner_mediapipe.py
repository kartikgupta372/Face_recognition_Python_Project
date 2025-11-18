"""
FACE ALIGNMENT MODULE - MediaPipe Version
No dlib or CMake required!
"""

import cv2
import mediapipe as mp
import numpy as np
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


class FaceAlignerMediaPipe:
    """Aligns faces using MediaPipe 468 facial landmarks"""

    def __init__(self, face_width: int = 112, face_height: int = 112):
        try:
            # Initialize MediaPipe Face Mesh
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=10,
                min_detection_confidence=0.5
            )

            self.face_width = face_width
            self.face_height = face_height

            # Reference landmarks for ArcFace
            self.reference_landmarks = np.array([
                [38.2946, 51.6963],  # Left eye
                [73.5318, 51.5014],  # Right eye
                [56.0252, 71.7366],  # Nose
                [41.5493, 92.3655],  # Left mouth corner
                [70.7299, 92.2041],  # Right mouth corner
            ], dtype=np.float32)

            # Scale if needed
            if face_width != 112 or face_height != 112:
                scale_x = face_width / 112.0
                scale_y = face_height / 112.0
                self.reference_landmarks[:, 0] *= scale_x
                self.reference_landmarks[:, 1] *= scale_y

            logger.info(f"✓ FaceAlignerMediaPipe initialized ({face_width}x{face_height})")

        except Exception as e:
            logger.error(f"Failed to initialize: {str(e)}")
            raise

    def get_landmarks_from_face_bbox(self, image: np.ndarray,
                                     face_bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """Extract 5 key landmarks from face region"""
        try:
            x, y, w, h = face_bbox
            h_img, w_img, _ = image.shape

            # Validate and extract face region
            x = max(0, x)
            y = max(0, y)
            w = min(w, w_img - x)
            h = min(h, h_img - y)

            face_region = image[y:y + h, x:x + w]

            if face_region.size == 0:
                logger.warning("Invalid face bounding box")
                return None

            # Get landmarks from MediaPipe
            face_h, face_w, _ = face_region.shape
            image_rgb = cv2.cvtColor(face_region, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(image_rgb)

            if not results.multi_face_landmarks:
                logger.warning("No landmarks found")
                return None

            landmarks = results.multi_face_landmarks[0]

            # Extract 5 key landmarks (from 468 total)
            key_landmarks = np.array([
                [landmarks.landmark[33].x * face_w + x, landmarks.landmark[33].y * face_h + y],  # Left eye
                [landmarks.landmark[263].x * face_w + x, landmarks.landmark[263].y * face_h + y],  # Right eye
                [landmarks.landmark[1].x * face_w + x, landmarks.landmark[1].y * face_h + y],  # Nose
                [landmarks.landmark[61].x * face_w + x, landmarks.landmark[61].y * face_h + y],  # Left mouth
                [landmarks.landmark[291].x * face_w + x, landmarks.landmark[291].y * face_h + y],  # Right mouth
            ], dtype=np.float32)

            logger.debug(f"✓ Extracted 5 landmarks")
            return key_landmarks

        except Exception as e:
            logger.error(f"Failed to extract landmarks: {str(e)}")
            return None

    def align(self, image: np.ndarray,
              face_bbox: Tuple[int, int, int, int]) -> Tuple[Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray]]:
        """Complete alignment pipeline in one function"""
        logger.info(f"Aligning face...")

        try:
            # Step 1: Get landmarks
            landmarks = self.get_landmarks_from_face_bbox(image, face_bbox)
            if landmarks is None:
                return None, None, None

            # Step 2: Compute transformation
            M, inliers = cv2.estimateAffinePartial2D(
                landmarks,
                self.reference_landmarks,
                ransacReprojThreshold=100
            )

            if M is None:
                logger.warning("Failed to compute transformation")
                return None, None, None

            # Step 3: Apply alignment
            aligned_face = cv2.warpAffine(
                image,
                M,
                (self.face_width, self.face_height),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0)
            )

            logger.info(f" Face aligned successfully")
            return aligned_face, landmarks, M

        except Exception as e:
            logger.error(f"Alignment error: {str(e)}")
            return None, None, None
