from pathlib import Path
from ultralytics import YOLO
import cv2

def run_image_inference():

    # Models
    model_sign_path = Path(r"runs\detect\traffic_sign_project\yolo26n_baseline\weights\best.pt")
    model_light_path = Path(r"runs\detect\traffic_light_project\yolo26n_baseline\weights\best.pt")

    # Image
    image_path = Path(r"test\test1.jpeg")

    # Check files
    if not model_light_path.exists() or not model_sign_path.exists():
        print("Error: Model weights not found.")
        return

    if not image_path.exists():
        print("Error: Image not found.")
        return
    
    # Load models
    model_sign = YOLO(str(model_sign_path))
    model_light = YOLO(str(model_light_path))

    # Run inference
    results_sign = model_sign.predict(
        source=str(image_path),
        imgsz=920,
        conf=0.5
    )
    results_light = model_light.predict(
        source=str(image_path),
        imgsz=1280,
        conf=0.5
    )

    # Read original image
    image = cv2.imread(str(image_path))

    # =========================
    # Draw traffic sign results
    # =========================
    for box in results_sign[0].boxes:

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        conf = float(box.conf[0])
        cls = int(box.cls[0])

        label = model_sign.names[cls]

        # Green color for signs
        color = (0, 255, 0)

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            image,
            f"{label} {conf:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    # ==========================
    # Draw traffic light results
    # ==========================
    for box in results_light[0].boxes:

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        conf = float(box.conf[0])
        cls = int(box.cls[0])

        label = model_light.names[cls]

        # Red color for lights
        color = (0, 0, 255)

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            image,
            f"{label} {conf:.2f}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )
    # Show final image
    resize = cv2.resize(image, (1280, 720))
    cv2.imshow("Detection", resize)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_image_inference()