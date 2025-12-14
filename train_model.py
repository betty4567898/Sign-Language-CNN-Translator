import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import numpy as np
import os
from sklearn.model_selection import train_test_split

# 1. Load Data (Modified to load synthetic .npy files)
print("Loading synthetic data...")
try:
    data = np.load('data/synthetic_data.npy')
    labels = np.load('data/synthetic_labels.npy')
except FileNotFoundError:
    print("Synthetic data not found. Please run generate_minimal_data.py first.")
    exit()

label_map = {'A': 0, 'B': 1, 'C': 2} # For reference, not used for loading
num_classes = len(np.unique(labels))

data = data / 255.0  # Normalize pixel values
data = data.reshape(-1, 64, 64, 1) # Reshape for CNN (batch, height, width, channels)
labels = to_categorical(labels, num_classes=num_classes)

X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)

# 2. Build CNN
model = Sequential()

# Convolutional Block 1
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 1)))
model.add(MaxPooling2D((2, 2)))

# Convolutional Block 2
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))

# Convolutional Block 3
model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D((2, 2)))

model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5)) # Prevents overfitting
model.add(Dense(num_classes, activation='softmax')) # Output layer

# 3. Compile and Train
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("Training model...")
# Use a small batch size and more epochs for minimal data
model.fit(X_train, y_train, epochs=20, batch_size=4, validation_data=(X_test, y_test), verbose=0)

# 4. Save
model.save('sign_cnn_model.h5')
print("Model saved as sign_cnn_model.h5")
