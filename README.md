# Sign Language to English Translator (CNN-based)

This project implements a real-time American Sign Language (ASL) alphabet translator using a Convolutional Neural Network (CNN) and OpenCV for camera input. The system is designed to detect hand signs, translate them to English letters, and provide both audio feedback (Text-to-Speech) and on-screen subtitles.

**Note:** Due to the nature of the sandbox environment, the `sign_cnn_model.h5` file included is a placeholder. You must train the model on your local machine before running `main.py`.

## 🚀 Project Structure

```
SignLanguageCNN/
├── data/                       # Folder to store your collected sign images (A, B, C, etc.)
│   ├── A/
│   ├── B/
│   └── C/
├── collect_data.py             # Script to capture images of your hand signs
├── train_model.py              # Script to build, train, and save the CNN model
├── main.py                     # The main real-time translation application
├── requirements.txt            # List of required Python libraries
├── sign_cnn_model.h5           # **PLACEHOLDER** for the trained CNN model (must be generated)
├── generate_minimal_data.py    # (Optional) Script to generate minimal synthetic data for testing `train_model.py`
└── README.md                   # This file
```

## 🛠️ Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone [YOUR_GITHUB_REPO_URL]
    cd SignLanguageCNN
    ```

2.  **Install Dependencies:**
    You must have Python installed. Install the required libraries using `pip`:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: `pyttsx3` may require additional system dependencies depending on your OS (e.g., `espeak` on Linux).*

## 📝 How to Run the Project

The project follows a three-step workflow: **Collect Data**, **Train Model**, and **Translate**.

### Step 1: Collect Your Data

The included scripts are set up to recognize the letters 'A', 'B', and 'C'.

1.  Run the data collection script:
    ```bash
    python collect_data.py
    ```
2.  A camera window will open. Place your hand in the white square (Region of Interest).
3.  Press the corresponding key ('a', 'b', or 'c') repeatedly to capture images of your hand sign.
    *   **Recommendation:** Capture 100-200 images for each sign, slightly varying your hand position, angle, and distance to make the model robust.
4.  Press 'q' to quit. The images will be saved in the `data/A`, `data/B`, and `data/C` folders.

### Step 2: Train the CNN Model

1.  Run the training script:
    ```bash
    python train_model.py
    ```
2.  This script will load the images from your `data/` folder, build the CNN architecture, train it, and save the final model as `sign_cnn_model.h5`.
    *   **Note:** The `train_model.py` file has been modified to first check for the synthetic data files (`synthetic_data.npy`, `synthetic_labels.npy`) which you can generate using `python generate_minimal_data.py` if you want to test the training pipeline without a camera.

### Step 3: Real-Time Translation

1.  Ensure you have successfully completed Step 2 and the `sign_cnn_model.h5` file exists.
2.  Run the main application:
    ```bash
    python main.py
    ```
3.  The camera window will open. When you show a recognized sign ('A', 'B', or 'C') in the white square, the system will:
    *   Display the translated letter as a subtitle.
    *   Speak the translated letter aloud using Text-to-Speech.

## 💡 Extending the Project

*   **Add More Signs:** To add a new sign (e.g., 'D'), create a new folder `data/D`, modify `collect_data.py` to include a key for 'D', and update the `label_map` dictionaries in both `train_model.py` and `main.py`.
*   **Improve Accuracy:** Collect more training data, use a larger pre-trained model (Transfer Learning), or experiment with different CNN architectures.
*   **Word Translation:** Instead of single letters, you could train the model on full words (e.g., "Hello", "Thank You") and modify the logic in `main.py` to sequence predictions into a full sentence.
