import cv2
from pathlib import Path
from ultralytics import YOLO

def run_video_inference():
    # OS-agnostic pathing replaces hardcoded Windows slashes
    model_path = Path(r"runs\detect\traffic_signs_project\yolo11s_baseline\weights\best.pt")
    video_path = Path(r"test\vid4.mp4")

    # Safety check to prevent silent failures
    if not model_path.exists() or not video_path.exists():
        print("Error: Model weights or video file not found. Verify your paths.")
        return

    # Load the trained model
    model = YOLO(str(model_path))
    class_names = model.names

    cap = cv2.VideoCapture(str(video_path))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Inference: using stream=True for generator-based memory efficiency
        # Inference size matches training size (1024)
        results = model.predict(frame, imgsz=1024, conf=0.7, stream=True)

        for r in results:
            annotated_frame = r.plot()

            # Extracting and printing results cleanly
            if r.boxes is not None:
                for box in r.boxes:
                    conf = float(box.conf[0])
                    if conf > 0.5:
                        cls_id = int(box.cls[0])
                        label = class_names[cls_id]
                        print(f"Detected: {label} | Confidence: {conf:.2f}")

            # Display the stream
            cv2.imshow("YOLO26n Real-Time Inference", annotated_frame)

        # 1ms wait is standard for maximum processing speed loops
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_video_inference()