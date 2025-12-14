import numpy as np
import cv2
import os

# Define image parameters
IMG_SIZE = 64
NUM_SAMPLES = 10 # 10 samples per class is enough for a minimal test run

# Create the base data directory if it doesn't exist
if not os.path.exists("data"):
    os.makedirs("data")

def create_synthetic_image(label, index):
    """Generates a simple synthetic image for a given label."""
    img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8) # Black background
    center = IMG_SIZE // 2
    
    if label == 'A':
        # Simple circle for 'A'
        cv2.circle(img, (center, center), 20, 255, -1)
    elif label == 'B':
        # Simple square for 'B'
        cv2.rectangle(img, (center - 15, center - 15), (center + 15, center + 15), 255, -1)
    elif label == 'C':
        # Simple half-circle/arc for 'C'
        cv2.ellipse(img, (center, center), (25, 25), 0, 45, 315, 255, -1)
    
    # Add some random noise to simulate real-world variation
    noise = np.random.randint(-10, 10, (IMG_SIZE, IMG_SIZE), dtype=np.int16)
    img = cv2.add(img, noise.astype(np.uint8))
    
    # Ensure directory exists and save
    dir_path = f"data/{label}"
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
        
    file_path = os.path.join(dir_path, f"{index}.jpg")
    cv2.imwrite(file_path, img)

print(f"Generating {NUM_SAMPLES} synthetic images for A, B, and C...")
for label in ['A', 'B', 'C']:
    for i in range(NUM_SAMPLES):
        create_synthetic_image(label, i)

print("Synthetic data generation complete.")
