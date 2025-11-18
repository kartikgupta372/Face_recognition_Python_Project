import cv2
import numpy as np
import csv
import os
from datetime import datetime

from face_aligner_mediapipe import FaceAlignerMediaPipe
from feature_extractor_arcface import ArcFaceExtractor
from database_handler import DatabaseHandler
from anti_spoof_detector import AntiSpoofDetector


class CompleteAttendanceSystem:
    """
    Complete Attendance System with:
    - Face Detection (Haar Cascade)
    - Anti-Spoof Detection (Real/Fake classifier)
    - Face Alignment (MediaPipe)
    - Feature Extraction (ArcFace)
    - Face Recognition (Database matching)
    - Attendance Marking (CSV logging)
    """

    def __init__(self, anti_spoof_model_path='anti_spoof_model.pkl',
                 attendance_log_file='attendance_log.csv'):
        """Initialize complete system"""

        print("\n" + "=" * 70)
        print("COMPLETE ATTENDANCE SYSTEM - INITIALIZATION")
        print("=" * 70)

        # Load Haar Cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

        if self.face_cascade.empty():
            print("❌ ERROR: Could not load Haar Cascade")
            raise RuntimeError("Haar Cascade not found")

        print("✓ Haar Cascade loaded")

        # Initialize face alignment
        self.aligner = FaceAlignerMediaPipe()
        print("✓ Face Aligner initialized")

        # Initialize feature extraction
        self.extractor = ArcFaceExtractor(model_name='ArcFace')
        print("✓ Feature Extractor initialized")

        # Initialize face recognition database
        self.db = DatabaseHandler(
            db_name='face_embeddings_database.pkl',
            metadata_name='face_database_metadata.json'
        )
        print(f"✓ Database loaded ({len(self.db.list_all_persons())} persons)")

        # Initialize anti-spoof detector
        self.anti_spoof = AntiSpoofDetector(anti_spoof_model_path)
        print("✓ Anti-Spoof Detector initialized")

        # Initialize attendance log
        self.attendance_log = attendance_log_file
        if not os.path.exists(self.attendance_log):
            self.create_csv_header()

        print(f"✓ Attendance Log: {self.attendance_log}")
        print("=" * 70 + "\n")

    def create_csv_header(self):
        """Create attendance CSV with headers"""
        with open(self.attendance_log, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Date', 'Time', 'Person_ID', 'Confidence',
                'Spoof_Status', 'Attendance_Status'
            ])

    def mark_attendance(self, person_id: str, confidence: float, spoof_status: str):
        """Mark attendance in CSV"""

        now = datetime.now()
        date = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")
        attendance_status = "Present"

        try:
            with open(self.attendance_log, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    date, time_str, person_id,
                    f"{confidence:.4f}",
                    spoof_status, attendance_status
                ])
            return True
        except Exception as e:
            print(f"❌ Error marking attendance: {str(e)}")
            return False

    def is_already_marked_today(self, person_id: str) -> bool:
        """Check if person already marked attendance today"""

        today = datetime.now().strftime("%Y-%m-%d")

        try:
            with open(self.attendance_log, 'r') as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) >= 3 and row[0] == today and row[2] == person_id:
                        return True
            return False
        except:
            return False

    def process_frame(self, frame, similarity_threshold=0.6):
        """
        Complete processing pipeline:
        Detection → Anti-Spoof → Alignment → Extraction → Recognition

        Returns:
            {
                'person_id': recognized person or None,
                'confidence': recognition confidence,
                'face_bbox': bounding box,
                'is_live': True/False,
                'spoof_status': 'real'/'fake'/'unknown',
                'spoof_confidence': spoof detection confidence,
                'aligned_face': aligned face image,
                'status': current status message
            }
        """

        result = {
            'person_id': None,
            'confidence': 0.0,
            'face_bbox': None,
            'is_live': None,
            'spoof_status': 'unknown',
            'spoof_confidence': 0.0,
            'aligned_face': None,
            'status': 'processing'
        }

        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # STAGE 1: Detection
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(30, 30))

            if len(faces) == 0:
                result['status'] = 'no_face_detected'
                return result

            # Get largest face
            faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
            x, y, w, h = faces[0]
            result['face_bbox'] = (x, y, w, h)

            # Extract face ROI for anti-spoof check
            face_roi = frame[y:y + h, x:x + w].copy()

            # STAGE 2: Anti-Spoof Check (CRITICAL - Uses your trained model)
            spoof_result = self.anti_spoof.check_liveness(face_roi)
            result['is_live'] = spoof_result['is_live']
            result['spoof_status'] = spoof_result['status']
            result['spoof_confidence'] = spoof_result['confidence']

            # If fake face detected, stop here (don't proceed with recognition)
            if not spoof_result['is_live'] and spoof_result['model_available']:
                result['status'] = 'fake_face_detected'
                return result

            # STAGE 3: Alignment
            aligned_face, _, _ = self.aligner.align(frame, (x, y, w, h))

            if aligned_face is None:
                result['status'] = 'alignment_failed'
                return result

            result['aligned_face'] = aligned_face

            # STAGE 4: Feature Extraction
            embedding = self.extractor.extract_embedding(aligned_face)

            if embedding is None:
                result['status'] = 'embedding_extraction_failed'
                return result

            # STAGE 5: Recognition
            database = self.db.get_all_embeddings()

            if len(database) == 0:
                result['status'] = 'empty_database'
                return result

            person_id, confidence = self.extractor.find_match(
                embedding,
                database,
                threshold=similarity_threshold,
                use_cosine=True
            )

            result['person_id'] = person_id
            result['confidence'] = confidence
            result['status'] = 'recognized' if person_id else 'unknown_person'

            return result

        except Exception as e:
            result['status'] = f'error: {str(e)}'
            return result

    def process_video_with_anti_spoof(self, camera_id=0, similarity_threshold=0.6,
                                      cooldown_seconds=5):
        """
        Real-time video with:
        - Anti-Spoof Detection
        - Face Recognition
        - Attendance Marking
        """

        print("\n" + "=" * 70)
        print("COMPLETE ATTENDANCE SYSTEM - LIVE MODE")
        print("Detection + Anti-Spoof + Recognition + Attendance")
        print("=" * 70)
        print("Keys: 'q' = quit, 's' = save face\n")

        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            print("❌ Could not open camera")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        frame_count = 0
        attendance_count = 0
        fake_count = 0
        last_marked = {}

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # COMPLETE PROCESSING
                result = self.process_frame(frame, similarity_threshold=similarity_threshold)

                # Draw on frame
                display_frame = frame.copy()

                if result['face_bbox'] is not None:
                    x, y, w, h = result['face_bbox']

                    # Determine color and status based on detection
                    if result['spoof_status'] == 'fake':
                        color = (0, 0, 255)  # RED = FAKE
                        fake_count += 1
                        label = f"FAKE FACE ({result['spoof_confidence']:.2f})"
                        cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 3)
                        cv2.putText(display_frame, label, (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
                        print(f"⚠️ FAKE FACE DETECTED (confidence: {result['spoof_confidence']:.4f})")

                    elif result['person_id']:
                        color = (0, 255, 0)  # GREEN = RECOGNIZED REAL
                        label = f"{result['person_id']} ({result['confidence']:.2f})"
                        cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
                        cv2.putText(display_frame, label, (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                        # Try to mark attendance
                        now = datetime.now()
                        person_id = result['person_id']

                        if person_id not in last_marked or \
                                (now - last_marked[person_id]).total_seconds() > cooldown_seconds:

                            if not self.is_already_marked_today(person_id):
                                marked = self.mark_attendance(
                                    person_id, result['confidence'], 'real'
                                )

                                if marked:
                                    attendance_count += 1
                                    last_marked[person_id] = now
                                    cv2.putText(display_frame, "✓ MARKED", (x, y + h + 25),
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                                    print(
                                        f"✓ Attendance: {person_id} | Status: REAL | Conf: {result['confidence']:.4f}")
                            else:
                                cv2.putText(display_frame, "Already marked today", (x, y + h + 25),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)

                    else:
                        color = (255, 165, 0)  # ORANGE = UNKNOWN REAL
                        label = f"Unknown ({result['confidence']:.2f})"
                        cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
                        cv2.putText(display_frame, label, (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Stats overlay
                stats = f"Frame: {frame_count} | Marked: {attendance_count} | Fake: {fake_count} | {result['status']}"
                cv2.putText(display_frame, stats, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

                cv2.imshow('Complete Attendance System', display_frame)

                # Controls
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n✓ Quitting...")
                    break
                elif key == ord('s') and result['aligned_face'] is not None:
                    cv2.imwrite(f"attendance_face_{frame_count}.jpg", result['aligned_face'])
                    print(f"Saved: attendance_face_{frame_count}.jpg")

        finally:
            cap.release()
            cv2.destroyAllWindows()

            print(f"\n" + "=" * 70)
            print("SESSION SUMMARY")
            print("=" * 70)
            print(f"Total frames: {frame_count}")
            print(f"Attendance marked: {attendance_count}")
            print(f"Fake faces detected: {fake_count}")
            print(f"Log file: {self.attendance_log}")
            print("=" * 70 + "\n")

            self.show_today_attendance()

    def show_today_attendance(self):
        """Show attendance marked today"""

        today = datetime.now().strftime("%Y-%m-%d")

        print("=" * 70)
        print(f"TODAY'S ATTENDANCE SUMMARY ({today})")
        print("=" * 70)

        try:
            marked_persons = {}
            fake_attempts = []

            with open(self.attendance_log, 'r') as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) >= 6 and row[0] == today:
                        person_id = row[2]
                        spoof_status = row[4]

                        if spoof_status == 'fake':
                            fake_attempts.append(person_id)
                        else:
                            marked_persons[person_id] = row[3]

            if marked_persons:
                print(f"\n✓ REAL PERSONS MARKED ({len(marked_persons)}):")
                for person in sorted(marked_persons.keys()):
                    print(f"    {person} (confidence: {marked_persons[person]})")

            if fake_attempts:
                print(f"\n⚠️ FAKE FACE ATTEMPTS ({len(fake_attempts)}):")
                for attempt in fake_attempts:
                    print(f"    {attempt}")

        except Exception as e:
            print(f"Error: {str(e)}")

        print("=" * 70 + "\n")


if __name__ == "__main__":
    system = CompleteAttendanceSystem(
        anti_spoof_model_path='anti_spoof_model.pkl',
        attendance_log_file='attendance_log.csv'
    )

    system.process_video_with_anti_spoof(
        camera_id=0,
        similarity_threshold=0.6,
        cooldown_seconds=5
    )
