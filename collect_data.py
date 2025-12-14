import cv2
import os

# Create directories if they don't exist
labels = ['A', 'B', 'C']
for label in labels:
    if not os.path.exists(f"data/{label}"):
        os.makedirs(f"data/{label}")

cap = cv2.VideoCapture(0)
print("Press 'a', 'b', or 'c' to save images. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Flip frame for mirror view
    frame = cv2.flip(frame, 1)
    
    # Define Region of Interest (ROI) box
    # This is where you place your hand
    cv2.rectangle(frame, (100, 100), (400, 400), (255, 255, 255), 2)
    
    # Extract the ROI
    roi = frame[100:400, 100:400]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi_gray = cv2.resize(roi_gray, (64, 64)) # Resize for CNN
    
    cv2.imshow("Frame", frame)
    cv2.imshow("ROI", roi_gray) # Show what the CNN sees
    
    key = cv2.waitKey(1)
    
    if key == ord('a'):
        count = len(os.listdir("data/A"))
        cv2.imwrite(f"data/A/{count}.jpg", roi_gray)
        print(f"Saved A image {count}")
        
    elif key == ord('b'):
        count = len(os.listdir("data/B"))
        cv2.imwrite(f"data/B/{count}.jpg", roi_gray)
        print(f"Saved B image {count}")
        
    elif key == ord('c'):
        count = len(os.listdir("data/C"))
        cv2.imwrite(f"data/C/{count}.jpg", roi_gray)
        print(f"Saved C image {count}")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
