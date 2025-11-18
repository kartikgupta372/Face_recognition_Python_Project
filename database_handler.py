import numpy as np
import pickle
import os
import json
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

EMBEDDINGS_DB_FILE = 'face_embeddings_database.pkl'
METADATA_DB_FILE = 'face_database_metadata.json'
ENROLLMENT_LOG_FILE = 'enrollment_log.txt'


class DatabaseHandler:
    def __init__(self, db_name='face_embeddings_database.pkl', metadata_name='face_database_metadata.json'):
        self.db_file = db_name
        self.metadata_file = metadata_name
        self.embeddings = {}
        self.metadata = {}
        self.load_database()
        logger.info(f"✓ DatabaseHandler initialized")

    def save_database(self):
        try:
            with open(self.db_file, 'wb') as f:
                pickle.dump(self.embeddings, f)
            with open(self.metadata_file, 'w') as f:
                json.dump(self.metadata, f, indent=4, default=str)
            logger.info(f"✓ Database saved ({len(self.embeddings)} persons)")
            return True
        except Exception as e:
            logger.error(f"Failed to save database: {str(e)}")
            return False

    def load_database(self):
        try:
            if os.path.exists(self.db_file):
                with open(self.db_file, 'rb') as f:
                    self.embeddings = pickle.load(f)
                logger.info(f"✓ Database loaded ({len(self.embeddings)} persons)")
            else:
                self.embeddings = {}

            if os.path.exists(self.metadata_file):
                with open(self.metadata_file, 'r') as f:
                    self.metadata = json.load(f)
            else:
                self.metadata = {}
        except Exception as e:
            logger.error(f"Failed to load database: {str(e)}")
            self.embeddings = {}
            self.metadata = {}

    def enroll_person(self, person_id: str, embedding: np.ndarray, additional_info: dict = None):
        try:
            if embedding is None or len(embedding) != 512:
                logger.error(f"Invalid embedding for {person_id}")
                return False

            self.embeddings[person_id] = embedding.astype(np.float32)
            self.metadata[person_id] = {
                'enrolled_at': datetime.now().isoformat(),
                'info': additional_info or {}
            }

            logger.info(f"✓ Enrolled: {person_id}")
            self.save_database()
            self._log_enrollment(person_id, 'enrolled')
            return True
        except Exception as e:
            logger.error(f"Failed to enroll {person_id}: {str(e)}")
            return False

    def get_embedding(self, person_id: str) -> np.ndarray:
        if person_id in self.embeddings:
            return self.embeddings[person_id]
        return None

    def get_all_embeddings(self) -> dict:
        return self.embeddings.copy()

    def get_person_info(self, person_id: str) -> dict:
        if person_id in self.metadata:
            return self.metadata[person_id]
        return None

    def remove_person(self, person_id: str):
        try:
            if person_id in self.embeddings:
                del self.embeddings[person_id]
                del self.metadata[person_id]
                logger.info(f"✓ Removed: {person_id}")
                self.save_database()
                self._log_enrollment(person_id, 'removed')
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to remove {person_id}: {str(e)}")
            return False

    def list_all_persons(self):
        return list(self.embeddings.keys())

    def get_database_stats(self):
        return {
            'total_persons': len(self.embeddings),
            'persons': list(self.embeddings.keys()),
            'db_file': self.db_file,
            'metadata_file': self.metadata_file
        }

    def _log_enrollment(self, person_id: str, action: str):
        try:
            with open(ENROLLMENT_LOG_FILE, 'a') as f:
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"[{timestamp}] {action.upper()}: {person_id}\n")
        except:
            pass
