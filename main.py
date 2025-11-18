import cv2
import numpy as np
from face_aligner_mediapipe import FaceAlignerMediaPipe
from feature_extractor_arcface import ArcFaceExtractor
from database_handler import DatabaseHandler


class AttendanceSystem:
    """Complete pipeline: Detection → Alignment → Feature Extraction → Recognition"""

    def __init__(self):
        """Initialize attendance system"""

        # Load Haar Cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

        if self.face_cascade.empty():
            print("❌ ERROR: Could not load Haar Cascade")
            raise RuntimeError("Haar Cascade not found")

        # Initialize components
        self.aligner = FaceAlignerMediaPipe()
        self.extractor = ArcFaceExtractor(model_name='ArcFace')
        self.db = DatabaseHandler(
            db_name='face_embeddings_database.pkl',
            metadata_name='face_database_metadata.json'
        )

        print("✓ Attendance System initialized")
        print(f"  Database: {len(self.db.list_all_persons())} persons")

    def process_frame(self, frame, similarity_threshold=0.6):
        """Process single frame"""

        result = {
            'person_id': None,
            'confidence': 0.0,
            'face_bbox': None,
            'aligned_face': None,
            'status': 'processing'
        }

        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # STAGE 1: Detect
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(30, 30))

            if len(faces) == 0:
                result['status'] = 'no_face_detected'
                return result

            # Get largest face
            faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
            x, y, w, h = faces[0]
            result['face_bbox'] = (x, y, w, h)

            # STAGE 2: Align
            aligned_face, _, _ = self.aligner.align(frame, (x, y, w, h))

            if aligned_face is None:
                result['status'] = 'alignment_failed'
                return result

            result['aligned_face'] = aligned_face

            # STAGE 3: Extract embedding
            embedding = self.extractor.extract_embedding(aligned_face)

            if embedding is None:
                result['status'] = 'embedding_extraction_failed'
                return result

            # STAGE 4: Recognize
            database = self.db.get_all_embeddings()

            if len(database) == 0:
                result['status'] = 'empty_database'
                return result

            # Find match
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

    def process_video(self, camera_id=0, similarity_threshold=0.6):
        """Real-time video processing"""

        print("\n" + "=" * 70)
        print("ATTENDANCE SYSTEM - LIVE RECOGNITION")
        print("=" * 70)
        print("Keys: 'q' = quit, 's' = save face")
        print("=" * 70 + "\n")

        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            print("❌ Could not open camera")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        frame_count = 0
        recognized_count = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Process
                result = self.process_frame(frame, similarity_threshold=similarity_threshold)

                # Display
                display_frame = frame.copy()

                if result['face_bbox'] is not None:
                    x, y, w, h = result['face_bbox']

                    # Draw box
                    if result['person_id']:
                        color = (0, 255, 0)  # Green = recognized
                        recognized_count += 1
                    else:
                        color = (0, 0, 255)  # Red = unknown

                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)

                    # Label
                    if result['person_id']:
                        label = f"{result['person_id']} ({result['confidence']:.2f})"
                    else:
                        label = f"Unknown ({result['confidence']:.2f})"

                    cv2.putText(display_frame, label, (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                # Stats
                stats = f"Frame: {frame_count} | Recognized: {recognized_count} | Status: {result['status']}"
                cv2.putText(display_frame, stats, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

                cv2.imshow('Attendance System', display_frame)

                # Controls
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n✓ Quitting...")
                    break
                elif key == ord('s') and result['aligned_face'] is not None:
                    cv2.imwrite(f"face_{frame_count}.jpg", result['aligned_face'])
                    print(f"Saved: face_{frame_count}.jpg")

        finally:
            cap.release()
            cv2.destroyAllWindows()
            print(f"\nProcessed {frame_count} frames")
            print(f"Recognized: {recognized_count} times")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("FACE RECOGNITION ATTENDANCE SYSTEM")
    print("=" * 70 + "\n")

    system = AttendanceSystem()

    print("\n" + "-" * 70)
    print("MODES:")
    print("-" * 70)
    print("1. Real-time video (webcam)")
    print("2. Test recognition system")
    print("-" * 70)

    choice = input("\nEnter choice (1 or 2): ").strip()

    if choice == "1":
        system.process_video(camera_id=0, similarity_threshold=0.6)
    elif choice == "2":
        print("\nTesting system...")
        print("Database persons:", system.db.list_all_persons())
    else:
        print("Invalid choice")

    print("\n" + "=" * 70 + "\n")
