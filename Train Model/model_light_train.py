from pathlib import Path
from ultralytics import YOLO

def main():
    # Load the pretrained YOLO model
    model = YOLO("yolo26n.pt")

    # Resolve dataset.yaml path to an absolute path (avoids path issues)
    data_yaml = Path(r"data\data_traffic_light\data.yaml").resolve()

    # Start training with custom configuration
    model.train(
        # ===== Dataset =====
        data=str(data_yaml),               # dataset configuration file
        project="traffic_light_project",   # folder to save training results
        name="yolo26n_baseline",           # experiment name

        #  ===== Training =====
        epochs=100,                        # number of training epochs
        warmup_epochs=3,                   # gradual training start
        imgsz=1024,                        # input image size
        batch=8,                           # images per batch
        workers=4,                         # number of CPU workers
        device=0,                          # use GPU 0
        patience=20,                       # stop early if no improvement
        amp=True,                          # enable mixed precision training

        #  ===== Optimization =====
        optimizer="AdamW",                 # optimizer for training
        lr0=0.001,                         # starting learning rate
        weight_decay=0.0005,               # reduce overfitting
        cos_lr=True,                       # cosine learning rate schedule
    )

    # Run validation after training to evaluate model performance
    metrics = model.val()
    print(f"Final Validation mAP50-95: {metrics.box.map:.4f}") # Print final mean Average Precision (mAP 50-95)

if __name__ == "__main__":
    main()