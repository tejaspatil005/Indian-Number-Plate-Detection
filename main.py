import cv2
import sqlite3
import argparse
from ultralytics import YOLO
from paddleocr import PaddleOCR

def process(input_file, model_path, mode):
    model = YOLO(model_path)
    ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)

    conn = sqlite3.connect("number_plates.db")
    conn.execute("""CREATE TABLE IF NOT EXISTS detections
        (id INTEGER PRIMARY KEY AUTOINCREMENT,
         plate_text TEXT,
         detection_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")

    def detect(frame):
        results = model(frame)
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                text = ocr.ocr(crop, cls=True)
                if text and text[0]:
                    plate = text[0][0][1][0]
                    conn.execute(
                        "INSERT INTO detections (plate_text) VALUES (?)",
                        (plate,))
                    cv2.putText(frame, plate, (x1, max(y1-10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (0,255,0), 2)
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
        return frame

    if mode == "image":
        frame = cv2.imread(input_file)
        if frame is None:
            raise FileNotFoundError(input_file)
        output = detect(frame)
        cv2.imwrite("image_output.jpg", output)
        print("Saved image_output.jpg")

    else:
        cap = cv2.VideoCapture(input_file)
        if not cap.isOpened():
            raise FileNotFoundError(input_file)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        writer = cv2.VideoWriter(
            "video_output.mp4",
            cv2.VideoWriter_fourcc(*"mp4v"), fps, (width,height))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(detect(frame))
        cap.release()
        writer.release()
        print("Saved video_output.mp4")

    conn.commit()
    conn.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["image","video"], required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", default="best.pt")
    args = parser.parse_args()
    process(args.input, args.model, args.mode)
