# test_setup.py
import cv2
import numpy as np

try:
    # Try dlib
    import dlib
    print("✓ dlib imported")
except:
    print("✗ dlib not available")

try:
    # Try mediapipe
    import mediapipe
    print("✓ mediapipe imported")
except:
    print("✗ mediapipe not available")

print(f"✓ opencv: {cv2.__version__}")
print(f"✓ numpy: {np.__version__}")
