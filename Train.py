from ultralytics import YOLO

if __name__ == "__main__":
    # Fine-tune the current model. The dataset now also contains empty-label
    # background frames of the room (room_20261229_f*.jpg in train/ and valid/)
    model = YOLO("best.pt")

    model.train(
        data="data.yaml",
        epochs=20,
        imgsz=640,
        batch=16,
        device=0,
        workers=2,           # default 8 can run out of Windows page file (WinError 1455)
        optimizer="AdamW",   # set explicitly: "auto" would ignore lr0
        lr0=0.0005,          # low learning rate, so it keeps what it already knows
        warmup_epochs=1,
        project="drone_tracker",
        name="yolo26n_drone_room"
    )
    # New weights: runs/detect/drone_tracker/yolo26n_drone_room/weights/best.pt
