from ultralytics import YOLO
import config

class UrineDetector:
    def __init__(self):
        print("Loading YOLO model...")
        self.model = YOLO(config.YOLO_MODEL_PATH)
        print("YOLO model loaded. Labels:", self.model.names)

    def detect(self, frame, conf=0.35):
        results = self.model.predict(source=frame, conf=conf, verbose=False)
        dets = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                conf_score = float(box.conf)
                cls_id = int(box.cls)
                label = self.model.names[cls_id]
                dets.append({
                    'label': label,
                    'bbox': (xyxy[0], xyxy[1], xyxy[2]-xyxy[0], xyxy[3]-xyxy[1]),
                    'conf': conf_score
                })
        return dets