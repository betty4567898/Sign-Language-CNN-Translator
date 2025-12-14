import numpy as np
import os

# Define image parameters
IMG_SIZE = 64
NUM_SAMPLES = 10 # 10 samples per class for a minimal test run
NUM_CLASSES = 3
LABELS = ['A', 'B', 'C']

# Create the base data directory if it doesn't exist
if not os.path.exists("data"):
    os.makedirs("data")

def create_synthetic_data():
    """Generates a minimal synthetic dataset of black and white squares/circles."""
    data = []
    labels = []
    
    for i, label in enumerate(LABELS):
        for j in range(NUM_SAMPLES):
            img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8) # Black background
            center = IMG_SIZE // 2
            
            # Create a simple pattern based on the label
            if label == 'A':
                # Circle
                y, x = np.ogrid[-center:IMG_SIZE-center, -center:IMG_SIZE-center]
                mask = x*x + y*y <= 15**2
                img[mask] = 255
            elif label == 'B':
                # Square
                img[center-15:center+15, center-15:center+15] = 255
            elif label == 'C':
                # Half-circle/Arc (simulated)
                y, x = np.ogrid[-center:IMG_SIZE-center, -center:IMG_SIZE-center]
                mask = (x*x + y*y <= 15**2) & (x > 0)
                img[mask] = 255
            
            # Add some random noise
            noise = np.random.randint(-10, 10, (IMG_SIZE, IMG_SIZE), dtype=np.int16)
            img = np.clip(img + noise, 0, 255).astype(np.uint8)
            
            data.append(img)
            labels.append(i)

    data = np.array(data)
    labels = np.array(labels)
    
    # Save the data and labels as numpy files
    np.save('data/synthetic_data.npy', data)
    np.save('data/synthetic_labels.npy', labels)
    print(f"Generated {len(data)} samples and saved to data/synthetic_data.npy and data/synthetic_labels.npy")

if __name__ == "__main__":
    create_synthetic_data()
