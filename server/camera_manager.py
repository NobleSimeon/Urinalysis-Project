import time
import numpy as np
import os
import cv2

# Try importing Picamera2
try:
    from libcamera import controls
    from picamera2 import Picamera2
    HAS_LIB_CAMERA = True
except ImportError:
    print("Warning: 'picamera2' module not found. CSI Camera features disabled.")
    HAS_LIB_CAMERA = False
    
class CameraManager:
    def __init__(self, use_usb=False):
        self.camera = None
        self.use_usb = use_usb
        
        if self.use_usb:
            print("Initializing USB Camera (opencv)...")
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                raise RuntimeError("Failed to open USB Camera")
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            print("USB Camera Ready.")
            
        else:
            if not HAS_LIB_CAMERA:
                raise RuntimeError("Libcamera not available for CSI camera")
                
            print("Initializing Camera Module 1 (OV5647)...")
            self.picam2 = Picamera2()
            
            # Configure: High Res (RGB) for analysis, Low Res (YUV) for stream
            config = self.picam2.create_still_configuration(
                main={"size": (2592, 1944), "format": "RGB888"},
                lores={"size": (640, 480), "format": "YUV420"}
            )
            self.picam2.configure(config)
            self.picam2.start()
            
            time.sleep(2)
            print("CSI Camera Ready.")

    def get_streaming_frame(self):
        if self.use_usb:
            ret, frame = self.cap.read()
            if not ret: return b''
            frame = cv2.resize(frame, (640, 480))
            ret, buffer = cv2.imencode('.jpg', frame)
            return buffer.tobytes()
        else:
            # Capture from 'lores', convert YUV -> BGR
            frame = self.picam2.capture_array("lores")
            frame = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_I420)
            ret, buffer = cv2.imencode('.jpg', frame)
            return buffer.tobytes()

    def capture_high_res(self):
        print(f"Capturing High-Res Image...")
        if self.use_usb:
            ret, frame = self.cap.read()
            if not ret: raise RuntimeError("Failed to capture from USB")
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            # Capture from 'main' (RGB888)
            return self.picam2.capture_array("main")

    def close(self):
        if self.use_usb:
            if self.cap: self.cap.release()
        else:
            if self.picam2:
                self.picam2.stop()
                self.picam2.close()

