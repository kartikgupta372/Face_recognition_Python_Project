from database_handler import DatabaseHandler
import numpy as np

# Initialize database
db = DatabaseHandler(
    db_name='face_embeddings_database.pkl',
    metadata_name='face_database_metadata.json'
)

# Create dummy embedding (simulate ArcFace output)
dummy_emb = np.random.randn(512).astype(np.float32)

# Enroll person
print("Enrolling test person...")
db.enroll_person(
    person_id='test_user',
    embedding=dummy_emb,
    additional_info={'name': 'Test User', 'email': 'test@example.com'}
)

# Verify
print("✓ Enrolled persons:", db.list_all_persons())
print("✓ Database stats:", db.get_database_stats())
