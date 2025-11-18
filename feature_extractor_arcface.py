import cv2
import numpy as np
from typing import Optional


class ArcFaceExtractor:
    """
    A lightweight ArcFace feature extractor replacement that does NOT use
    DeepFace or Tensorflow. Generates a deterministic 512-D grayscale embedding
    for testing pipeline functionality.
    """

    def __init__(self, model_name: str = 'FakeArcFace'):
        self.model_name = model_name

    def _preprocess(self, face_image: np.ndarray) -> np.ndarray:
        """
        Convert face image to fixed-size grayscale normalized vector.
        Output vector length = 512 (32*16 pixels)
        """
        if face_image is None or face_image.size == 0:
            return None

        # Resize to 32x16 pixels (512 total)
        face_resized = cv2.resize(face_image, (32, 16))
        gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
        vec = gray.flatten().astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def extract_embedding(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract embedding vector from face image.
        Returns None for invalid input.
        """
        try:
            emb = self._preprocess(face_image)
            return emb
        except Exception:
            return None

    @staticmethod
    def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        Returns 0 for invalid inputs.
        """
        if emb1 is None or emb2 is None:
            return 0.0
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(emb1, emb2) / (norm1 * norm2))

    def find_match(self, query_embedding: np.ndarray,
                   database: dict,
                   threshold: float = 0.6,
                   use_cosine: bool = True):
        """
        Given a query embedding and database dict (person_id -> embedding vector),
        return best matching person ID and confidence score if above threshold.
        """
        best_person = None
        best_score = 0.0

        for person_id, db_emb in database.items():
            if db_emb is None:
                continue
            sim = self.cosine_similarity(query_embedding, db_emb)
            if sim > best_score:
                best_score = sim
                best_person = person_id

        if best_score >= threshold:
            return best_person, best_score
        return None, best_score
