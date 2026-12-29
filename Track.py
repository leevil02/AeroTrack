import atexit
import os
import time
import cv2
import serial
from ultralytics import YOLO

TARGET_CLASS = 0          
SERIAL_PORT = "COM3" 
BAUD_RATE = 115200
DEADZONE_PX = 25          # To avoid jittering

# Recording of the shown window
RECORD_DIR = "recordings"
RECORD_FPS = 30

# PID gains
KP_PAN, KI_PAN, KD_PAN = 0.015, 0.0, 0.005
KP_TILT, KI_TILT, KD_TILT = 0.015, 0.0, 0.005

class PID:
    def __init__(self, kp, ki, kd):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.prev_error = 0.0
        self.integral = 0.0
        self.prev_time = time.time()

    def update(self, error):
        now = time.time()
        dt = max(now - self.prev_time, 1e-3)
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)
        self.prev_error = error
        self.prev_time = now
        return output

#Initialize Hardware and Model 
ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.05)
time.sleep(2)

model = YOLO("bestroom.pt")
cap = cv2.VideoCapture(0)

pan_angle, tilt_angle = 90.0, 90.0  # Start with servos centered at 90 degrees
pan_pid = PID(KP_PAN, KI_PAN, KD_PAN)
tilt_pid = PID(KP_TILT, KI_TILT, KD_TILT)
locked_id = None

writer = None
record_start = 0.0
frames_written = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    frame_cx, frame_cy = w // 2, h // 2


    results = model.track(
        frame,
        classes=[0],
        tracker="botsort.yaml",
        persist=True,
        verbose=False,
        conf=0.40,
        device="cuda" 
    )

    boxes = results[0].boxes
    target_box = None

    if boxes is not None and boxes.id is not None:
        ids = boxes.id.int().cpu().tolist()
        xyxys = boxes.xyxy.cpu().numpy()

        # Lock onto the first valid object seen, and stick to its track_id
        if locked_id not in ids:
            locked_id = ids[0]

        idx = ids.index(locked_id)
        target_box = xyxys[idx]

    if target_box is not None:
        x1, y1, x2, y2 = target_box
        obj_cx = int((x1 + x2) / 2)
        obj_cy = int((y1 + y2) / 2)

        # Calculate pixel error from frame center
        err_x = frame_cx - obj_cx
        err_y = frame_cy - obj_cy

        # Apply deadzone
        if abs(err_x) > DEADZONE_PX:
            pan_angle -= pan_pid.update(err_x)
        if abs(err_y) > DEADZONE_PX:
            tilt_angle -= tilt_pid.update(err_y)  

        # Set servo limits
        pan_angle = max(10.0, min(170.0, pan_angle))
        tilt_angle = max(20.0, min(160.0, tilt_angle))

        # Send angles to Arduino
        ser.write(f"{pan_angle:.1f},{tilt_angle:.1f}\n".encode())

        # Visual feedback
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.circle(frame, (obj_cx, obj_cy), 5, (0, 0, 255), -1)
        cv2.putText(frame, f"ID {locked_id} | Pan:{pan_angle:.1f} Tilt:{tilt_angle:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        # Reset PID integral when target is lost so it doesn't wind up
        pan_pid.integral = 0.0
        tilt_pid.integral = 0.0

    # Draw center crosshair
    cv2.drawMarker(frame, (frame_cx, frame_cy), (255, 255, 0), cv2.MARKER_CROSS, 20, 1)
    cv2.imshow("Pan-Tilt Tracker", frame)

    # Save the shown frame
    if writer is None:
        os.makedirs(RECORD_DIR, exist_ok=True)
        record_path = os.path.join(RECORD_DIR, time.strftime("track_%Y%m%d_%H%M%S.mp4"))
        writer = cv2.VideoWriter(record_path, cv2.VideoWriter_fourcc(*"mp4v"), RECORD_FPS, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open {record_path} for writing")
        atexit.register(writer.release)  # keeps the file playable after Ctrl+C or an error
        record_start = time.time()
        print(f"Recording to {record_path}")

    # Repeat or skip frames to match real time, so playback speed is correct
    frames_due = int((time.time() - record_start) * RECORD_FPS) + 1
    while frames_written < frames_due:
        writer.write(frame)
        frames_written += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    
ser.close()
cap.release()
cv2.destroyAllWindows()
