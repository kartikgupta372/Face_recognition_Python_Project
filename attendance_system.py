import cv2
import numpy as np
import csv
import os
from datetime import datetime
from face_recognition_system import FaceRecognitionSystem


class AttendanceSystem:
    def __init__(self, attendance_log_file='attendance_log.csv'):
        """Initialize attendance system"""

        self.attendance_log = attendance_log_file
        self.recognition_system = FaceRecognitionSystem()

        # Create CSV if not exists
        if not os.path.exists(self.attendance_log):
            self.create_csv_header()

        # Track recognized persons in current session
        self.recognized_in_session = {}

        print("✓ Attendance System initialized")
        print(f"  Log file: {self.attendance_log}")

    def create_csv_header(self):
        """Create attendance CSV with headers"""
        with open(self.attendance_log, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Date', 'Time', 'Person_ID', 'Confidence', 'Status'])

    def mark_attendance(self, person_id, confidence):
        """Mark attendance for recognized person"""

        now = datetime.now()
        date = now.strftime("%Y-%m-%d")
        time = now.strftime("%H:%M:%S")
        status = "Present"

        try:
            with open(self.attendance_log, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([date, time, person_id, f"{confidence:.4f}", status])

            return True
        except Exception as e:
            print(f"❌ Error marking attendance: {str(e)}")
            return False

    def is_already_marked(self, person_id):
        """Check if person already marked today"""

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

    def process_video_with_attendance(self, camera_id=0, similarity_threshold=0.6,
                                      cooldown_seconds=5):
        """
        Real-time video with automatic attendance marking

        Args:
            cooldown_seconds: Wait before marking same person again
        """

        print("\n" + "=" * 70)
        print("ATTENDANCE MARKING SYSTEM")
        print("=" * 70)
        print("Keys: 'q' = quit, 's' = save aligned face")
        print("=" * 70 + "\n")

        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            print("❌ Could not open camera")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        frame_count = 0
        attendance_count = 0
        last_marked = {}

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Recognize
                result = self.recognition_system.recognize_face(
                    frame,
                    similarity_threshold=similarity_threshold
                )

                # Draw on frame
                display_frame = frame.copy()

                if result['person_id'] is not None:
                    x, y, w, h = result['face_bbox']

                    # GREEN box for recognized
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                    label = f"{result['person_id']} ({result['confidence']:.2f})"
                    cv2.putText(display_frame, label, (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    # Try to mark attendance
                    now = datetime.now()
                    person_id = result['person_id']

                    # Check cooldown (don't mark same person too frequently)
                    if person_id not in last_marked or \
                            (now - last_marked[person_id]).total_seconds() > cooldown_seconds:

                        # Check if already marked today
                        if not self.is_already_marked(person_id):
                            marked = self.mark_attendance(person_id, result['confidence'])

                            if marked:
                                attendance_count += 1
                                last_marked[person_id] = now

                                # Show notification
                                cv2.putText(display_frame, "✓ MARKED", (x, y + h + 25),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                                print(f"✓ Attendance marked: {person_id} ({result['confidence']:.4f})")
                        else:
                            cv2.putText(display_frame, "Already marked today", (x, y + h + 25),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)

                else:
                    # RED box for unknown
                    if result['face_bbox'] is not None:
                        x, y, w, h = result['face_bbox']
                        cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                        cv2.putText(display_frame, "Unknown", (x, y - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                # Stats
                stats = f"Frame: {frame_count} | Marked: {attendance_count} | Status: {result['status']}"
                cv2.putText(display_frame, stats, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

                cv2.imshow('Attendance System', display_frame)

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
            print(f"\nProcessed {frame_count} frames")
            print(f"Attendance marked: {attendance_count} times")
            print(f"Log saved: {self.attendance_log}")

            # Show summary
            self.show_today_attendance()

    def show_today_attendance(self):
        """Show attendance marked today"""

        today = datetime.now().strftime("%Y-%m-%d")

        print("\n" + "=" * 70)
        print(f"TODAY'S ATTENDANCE ({today})")
        print("=" * 70)

        try:
            marked_persons = set()

            with open(self.attendance_log, 'r') as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) >= 3 and row[0] == today:
                        marked_persons.add(row[2])

            if marked_persons:
                print(f"Total marked: {len(marked_persons)}")
                for person in sorted(marked_persons):
                    print(f"  ✓ {person}")
            else:
                print("No attendance marked today")

        except Exception as e:
            print(f"Error: {str(e)}")

        print("=" * 70 + "\n")


if __name__ == "__main__":
    system = AttendanceSystem(attendance_log_file='attendance_log.csv')
    system.process_video_with_attendance(camera_id=0, similarity_threshold=0.6, cooldown_seconds=5)
