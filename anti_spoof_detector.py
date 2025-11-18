import cv2
import numpy as np
import pickle
import os
from typing import Optional


class AntiSpoofDetector:
    """Anti-spoof face liveness detection using pre-trained model"""

    def __init__(self, model_path: str = 'anti_spoof_model.pkl'):
        self.model = None
        self.model_path = model_path
        self.load_model()

    def load_model(self):
        """Load pre-trained anti-spoof model"""
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, 'rb') as f:
                    self.model = pickle.load(f)
                print(f"✓ Anti-spoof model loaded")
            except Exception as e:
                print(f"⚠️ Failed to load model: {str(e)}")
                self.model = None
        else:
            print(f"⚠️ Model not found: {self.model_path}")

    def extract_features(self, face_image: np.ndarray) -> Optional[np.ndarray]:
        """Extract features from face image"""
        if face_image is None or face_image.size == 0:
            return None
        try:
            face_resized = cv2.resize(face_image, (32, 32))
            gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
            features = gray.flatten().astype(np.float32)
            return features
        except Exception:
            return None

    def check_liveness(self, face_image: np.ndarray) -> dict:
        """Check if face is real or fake"""
        result = {
            'is_live': True,
            'confidence': 0.0,
            'status': 'unknown',
            'model_available': self.model is not None
        }

        if self.model is None:
            result['status'] = 'model_unavailable'
            return result

        try:
            features = self.extract_features(face_image)
            if features is None:
                result['status'] = 'feature_extraction_failed'
                return result

            features = features.reshape(1, -1)
            prediction = self.model.predict(features)[0]

            try:
                probabilities = self.model.predict_proba(features)[0]
                confidence = max(probabilities)
            except:
                confidence = 1.0

            if prediction == 0:
                result['is_live'] = True
                result['status'] = 'real'
                result['confidence'] = confidence
            else:
                result['is_live'] = False
                result['status'] = 'fake'
                result['confidence'] = confidence

            return result
        except Exception as e:
            print(f"Anti-spoof check error: {str(e)}")
            result['status'] = f'error: {str(e)}'
            return result
