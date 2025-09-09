from ultralytics import YOLO
import cv2
import cvzone
import math

print("PPE Detection System Initializing...")

# Webcam Setup
cap = cv2.VideoCapture(0)
cap.set(3, 1280)  # Width
cap.set(4, 720)   # Height 

# Load Custom YOLO Model
model_path = r"C:\Users\gerar\Desktop\ppe_robo\models\version1\best.pt"
model = YOLO(model_path)

# Class Names (Must Match data.yaml)
classNames = [
    'Gloves', 
    'Hardhat', 
    'No gloves', 
    'No hardhat', 
    'No safety boots', 
    'No safety vest', 
    'Person', 
    'Safety boots', 
    'Safety vest'
]

# Color Coding for PPE Compliance
compliance_colors = {
    'Gloves': (0, 255, 0),
    'Hardhat': (0, 255, 0),
    'No gloves': (0, 0, 255),
    'No hardhat': (0, 0 , 255),
    'No safety boots': (0, 0, 255),
    'No safety vest': (0, 0, 255),
    'Person': (255, 0, 0),
    'Safety boots': (0, 255, 0),
    'Safety vest': (0, 255, 0)
}

CONFIDENCE_THRESHOLD = 0.45

print("Starting detection loop...")
while True:
    success, frame = cap.read()
    if not success:
        print("Webcam feed unavailable.")
        break

    results = model.predict(frame, stream=True, device=0, verbose=True)


    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = math.ceil(box.conf[0] * 100) / 100
            class_id = int(box.cls[0])
            
            try:
                class_name = classNames[class_id]
            except IndexError:
                class_name = "Unknown"

            if confidence > CONFIDENCE_THRESHOLD:
                color = compliance_colors.get(class_name, (255, 255, 255))
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                
                # Corrected cvzone.putTextRect call
                cvzone.putTextRect(
                    frame, 
                    f"{class_name} {confidence:.2f}",
                    (max(0, x1), max(35, y1)),
                    scale=1, 
                    thickness=1,
                    colorB=color,
                    colorT=(255, 255, 255),
                    colorR=color,
                    offset=5
                )

    cv2.imshow("PPE Compliance Monitor", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("System shutdown complete")