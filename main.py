import cv2
import winsound
import os
import csv
from datetime import datetime
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open video
cap = cv2.VideoCapture("videos/sample.mp4")

if not cap.isOpened():
    print("Video not found!")
    exit()

ret, frame = cap.read()

if not ret:
    print("Cannot read video!")
    cap.release()
    exit()

print("Draw your boundary over the walking path.")

# Select restricted area
roi = cv2.selectROI("Select Boundary", frame, False)
cv2.destroyWindow("Select Boundary")

x, y, w, h = map(int, roi)

if w == 0 or h == 0:
    print("Invalid boundary!")
    cap.release()
    exit()

# Create evidence folders
os.makedirs("evidence/screenshots", exist_ok=True)
os.makedirs("evidence/frames", exist_ok=True)

csv_file = "evidence/crossing_log.csv"

# Create CSV file with headings
if not os.path.exists(csv_file):
    with open(csv_file, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Person ID",
            "Event",
            "Date and Time",
            "Screenshot"
        ])

# Tracking states
previous_state = {}
candidate_state = {}
candidate_count = {}

# Alert settings
alert_frames = 0
alert_message = ""

# Frame counter
frame_number = 0

print("Boundary:", x, y, w, h)
print("Alert system started!")

while True:

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=0.15,
        verbose=False
    )

    result = results[0]
    output = frame.copy()

    # Events detected in this frame
    new_events = []

    # Draw restricted boundary
    cv2.rectangle(
        output,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        3
    )

    if result.boxes.id is not None:

        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, ids):

            x1, y1, x2, y2 = map(int, box)

            # Bottom-centre point
            cx = (x1 + x2) // 2
            cy = y2

            inside = (
                x <= cx <= x + w and
                y <= cy <= y + h
            )

            # First detection
            if track_id not in previous_state:

                previous_state[track_id] = inside
                candidate_state[track_id] = inside
                candidate_count[track_id] = 0

            else:

                if inside != previous_state[track_id]:

                    if inside != candidate_state[track_id]:
                        candidate_state[track_id] = inside
                        candidate_count[track_id] = 1
                    else:
                        candidate_count[track_id] += 1

                    # Confirm crossing after 3 frames
                    if candidate_count[track_id] >= 3:

                        if inside:
                            event_type = "ENTRY"
                        else:
                            event_type = "EXIT"

                        alert_message = (
                            f"{event_type} ALERT! Person ID {track_id}"
                        )

                        print(alert_message)

                        winsound.Beep(1000, 300)

                        timestamp = datetime.now()
                        time_text = timestamp.strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )

                        new_events.append((
                            track_id,
                            event_type,
                            time_text,
                            timestamp.strftime("%Y%m%d_%H%M%S_%f")
                        ))

                        previous_state[track_id] = inside
                        candidate_count[track_id] = 0
                        alert_frames = 45

                else:
                    candidate_state[track_id] = inside
                    candidate_count[track_id] = 0

            # Display current state
            state = (
                "INSIDE"
                if previous_state[track_id]
                else "OUTSIDE"
            )

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                2
            )

            cv2.circle(
                output,
                (cx, cy),
                5,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                output,
                f"ID {track_id}: {state}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                2
            )

    # Display red alert banner
    if alert_frames > 0:

        cv2.rectangle(
            output,
            (0, 0),
            (output.shape[1], 55),
            (0, 0, 255),
            -1
        )

        cv2.putText(
            output,
            alert_message,
            (15, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        alert_frames -= 1

    # Save screenshot and CSV record for every crossing
    for track_id, event_type, time_text, file_time in new_events:

        filename = (
            f"{event_type}_ID{track_id}_{file_time}.jpg"
        )

        screenshot_path = os.path.join(
            "evidence",
            "screenshots",
            filename
        )

        screenshot = output.copy()

        cv2.putText(
            screenshot,
            f"{event_type} - {time_text}",
            (15, screenshot.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

        cv2.imwrite(screenshot_path, screenshot)

        with open(csv_file, "a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                track_id,
                event_type,
                time_text,
                filename
            ])

        print("Screenshot saved:", screenshot_path)
        print("Crossing recorded:", time_text)

    # Save EVERY processed video frame
    frame_number += 1

    frame_filename = f"frame_{frame_number:06d}.jpg"

    frame_path = os.path.join(
        "evidence",
        "frames",
        frame_filename
    )

    cv2.imwrite(frame_path, output)

    # Display video
    cv2.imshow("Boundary Crossing Alert System", output)

    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

    ret, frame = cap.read()

    if not ret:
        break

cap.release()
cv2.destroyAllWindows()

print("Alert system stopped!")
print("Total frames saved:", frame_number)
print("Frame folder: evidence/frames")
print("Crossing log:", csv_file)
