import cv2
import numpy as np
import os
from face_aligner_mediapipe import FaceAlignerMediaPipe
from feature_extractor_arcface import ArcFaceExtractor
from database_handler import DatabaseHandler


def enroll_from_images(person_id: str, image_folder: str, db: DatabaseHandler):
    print(f"\n Enrolling: {person_id}")
    print(f"   Image folder: {image_folder}")
    print("-" * 70)

    aligner = FaceAlignerMediaPipe()
    extractor = ArcFaceExtractor(model_name='ArcFace')
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    embeddings = []
    face_count = 0

    for image_file in os.listdir(image_folder):
        if not image_file.lower().endswith(('.jpg', '.png', '.jpeg')):
            continue

        image_path = os.path.join(image_folder, image_file)
        print(f"  Processing: {image_file}...", end=" ")

        try:
            image = cv2.imread(image_path)
            if image is None:
                print(" Failed to load")
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.3, 5, minSize=(30, 30))

            if len(faces) == 0:
                print(" No face detected")
                continue

            x, y, w, h = faces[0]
            aligned_face, _, _ = aligner.align(image, (x, y, w, h))

            if aligned_face is None:
                print(" Alignment failed")
                continue

            embedding = extractor.extract_embedding(aligned_face)

            if embedding is None:
                print(" Embedding extraction failed")
                continue

            embeddings.append(embedding)
            face_count += 1
            print(f"✓ ({face_count})")

        except Exception as e:
            print(f" Error: {str(e)}")

    if len(embeddings) == 0:
        print("\n No embeddings extracted!")
        return False

    avg_embedding = np.mean(embeddings, axis=0)
    print(f"\n✓ Extracted {len(embeddings)} embeddings")

    success = db.enroll_person(
        person_id=person_id,
        embedding=avg_embedding,
        additional_info={
            'name': person_id,
            'images_used': face_count,
            'enrolled_from': 'enrollment_script'
        }
    )

    if success:
        print(f"✓ {person_id} enrolled successfully!\n")
        return True
    else:
        print(f" Failed to enroll {person_id}\n")
        return False


def enroll_from_single_image(person_id: str, image_path: str, db: DatabaseHandler):
    print(f"\n📝 Enrolling: {person_id}")
    print(f"   Image: {image_path}")
    print("-" * 70)

    aligner = FaceAlignerMediaPipe()
    extractor = ArcFaceExtractor(model_name='ArcFace')
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    try:
        image = cv2.imread(image_path)
        if image is None:
            print("Failed to load image")
            return False

        print("  Detecting face...", end=" ")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.3, 6, minSize=(20, 20))

        if len(faces) == 0:
            print(" No face detected")
            return False

        print("✓")

        print("  Aligning face...", end=" ")
        x, y, w, h = faces[0]
        aligned_face, _, _ = aligner.align(image, (x, y, w, h))

        if aligned_face is None:
            print(" Alignment failed")
            return False

        print("✓")

        print("  Extracting embedding...", end=" ")
        embedding = extractor.extract_embedding(aligned_face)

        if embedding is None:
            print(" Extraction failed")
            return False

        print("✓")

        print("  Storing in database...", end=" ")
        success = db.enroll_person(
            person_id=person_id,
            embedding=embedding,
            additional_info={'name': person_id, 'enrolled_from': 'single_image'}
        )

        if success:
            print("✓")
            print(f"\n✓ {person_id} enrolled successfully!\n")
            return True
        else:
            print("")
            return False

    except Exception as e:
        print(f"\n Error: {str(e)}")
        return False


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("FACE ENROLLMENT SYSTEM")
    print("=" * 70)

    db = DatabaseHandler(
        db_name='face_embeddings_database.pkl',
        metadata_name='face_database_metadata.json'
    )

    print("\nCurrent enrolled persons:", db.list_all_persons())

    print("\n" + "-" * 70)
    print("ENROLLMENT OPTIONS:")
    print("-" * 70)
    print("1. Enroll from folder (multiple images)")
    print("2. Enroll from single image")
    print("3. List all enrolled persons")
    print("4. Remove a person")
    print("5. View database stats")
    print("-" * 70)

    choice = input("\nEnter choice (1-5): ").strip()

    if choice == "1":
        person_id = input("Enter person ID (e.g., Abey): ").strip()
        folder = input("Enter folder path with images: ").strip()

        if os.path.isdir(folder):
            enroll_from_images(person_id, folder, db)
        else:
            print(" Folder not found")

    elif choice == "2":
        person_id = input("Enter person ID (e.g., ujjwal): ").strip()
        image_path = input("Enter image path: ").strip()

        if os.path.isfile(image_path):
            enroll_from_single_image(person_id, image_path, db)
        else:
            print(" File not found")

    elif choice == "3":
        persons = db.list_all_persons()
        print(f"\n✓ Enrolled persons ({len(persons)}):")
        for person in persons:
            info = db.get_person_info(person)
            print(f"  - {person}")
            if info:
                print(f"      Enrolled: {info.get('enrolled_at', 'N/A')}")

    elif choice == "4":
        person_id = input("Enter person ID to remove: ").strip()
        db.remove_person(person_id)

    elif choice == "5":
        stats = db.get_database_stats()
        print(f"\n✓ Database Statistics:")
        print(f"  Total persons: {stats['total_persons']}")
        print(f"  Database file: {stats['db_file']}")
        print(f"  Metadata file: {stats['metadata_file']}")
        print(f"  Persons: {stats['persons']}")

    else:
        print(" Invalid choice")

    print("\n" + "=" * 70 + "\n")
