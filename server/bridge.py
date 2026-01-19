import sys
import os
import time
import cv2
import base64
import eventlet
import uuid  # Added for unique filenames
import subprocess # Added for system commands

import numpy as np
from flask import Flask, Response, request, jsonify, send_from_directory
from flask_socketio import SocketIO, emit

# --- 1. PATH SETUP ---
# Get the current directory (server/)
current_dir = os.path.dirname(os.path.abspath(__file__))
# Get the parent directory (project root) where pi_adapter is
parent_dir = os.path.dirname(current_dir)
# Add parent directory to system path so we can import 'pi_adapter'
sys.path.append(parent_dir)

# Import Custom Modules
from camera_manager import CameraManager
from pi_adapter import UrineAnalysisEngine

# Import New Modules for Database & Config
import config
from database import Database

# --- 2. SERVER SETUP ---
app = Flask(__name__)
# Max upload size: 16MB
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='eventlet')

# Initialize DB
db = Database()

# Ensure Upload Folder Exists
if not os.path.exists(config.UPLOAD_FOLDER):
    os.makedirs(config.UPLOAD_FOLDER)

# --- 3. INITIALIZATION ---
print("--- SYSTEM STARTUP ---")

# FIX 1: Define camera as None globally first so the code doesn't crash if init fails
camera = None

# Initialize Camera
try:
    print("Initializing Camera...")
    # CameraManager is now copied to server/ but if it fails we check parent imports
    camera = CameraManager()
    print("âœ“ Camera Initialized")
except Exception as e:
    print(f"X Camera Failed: {e}")
    # Camera stays None

# Initialize AI Engine
try:
    print("Loading AI Engine (this may take 5 seconds)...")
    ai_engine = UrineAnalysisEngine()
    print("âœ“ AI Engine Loaded")
except Exception as e:
    print(f"X AI Engine Failed: {e}")
    ai_engine = None

print("--- SYSTEM READY ---")

# --- 4. HELPER FUNCTIONS ---

def save_base64_image(b64_string, prefix="img"):
    """Decodes Base64 and saves to static/uploads/"""
    try:
        if not b64_string: return None
        
        # Clean header if present (data:image/jpeg;base64,...)
        if ',' in b64_string:
            b64_string = b64_string.split(',')[1]
            
        img_data = base64.b64decode(b64_string)
        filename = f"{prefix}_{uuid.uuid4().hex}.jpg"
        filepath = os.path.join(config.UPLOAD_FOLDER, filename)
        
        with open(filepath, 'wb') as f:
            f.write(img_data)
            
        return filename
    except Exception as e:
        print(f"Error saving image: {e}")
        return None

def update_hostapd_config(ssid, password):
    """Updates the AP Hotspot settings using a temp file and sudo mv"""
    config_file = "/etc/hostapd/hostapd.conf"
    temp_file = "/tmp/hostapd.conf.tmp"
    
    # 1. Check if config exists
    if not os.path.exists(config_file):
        print(f"Config file not found: {config_file}")
        return False

    try:
        # 2. Read the current configuration
        with open(config_file, 'r') as f:
            lines = f.readlines()

        new_lines = []
        found_ssid = False
        found_pass = False

        for line in lines:
            if line.startswith("ssid="):
                new_lines.append(f"ssid={ssid}\n")
                found_ssid = True
            elif line.startswith("wpa_passphrase="):
                new_lines.append(f"wpa_passphrase={password}\n")
                found_pass = True
            else:
                new_lines.append(line)
        
        # Safety: If keys were missing in original file, append them
        if not found_ssid: new_lines.append(f"ssid={ssid}\n")
        if not found_pass: new_lines.append(f"wpa_passphrase={password}\n")

        # 3. Write to a TEMPORARY file (User 'pi' has permission here)
        with open(temp_file, 'w') as f:
            f.writelines(new_lines)

        # 4. Use SUDO to move the file to the protected /etc/ folder
        # This works because the 'pi' user is allowed to use sudo without password
        move_cmd = f"sudo mv {temp_file} {config_file}"
        perm_cmd = f"sudo chown root:root {config_file}" # Ensure root owns it
        
        os.system(move_cmd)
        os.system(perm_cmd)
            
        print(f"Wi-Fi Config Updated: SSID={ssid}")
        return True

    except Exception as e:
        print(f"Failed to update Wi-Fi config: {e}")
        return False
    
# --- 5. WEB ROUTES ---

@app.route('/')
def index():
    return """
    <html>
        <head><title>Urinalysis Hub</title></head>
        <body style="text-align:center; font-family:Arial; padding-top:50px;">
            <h1 style="color:green;">System Online (AP Mode)</h1>
            <p><a href='/video_feed'>View Live Camera Feed</a></p>
        </body>
    </html>
    """

# --- Serve Images ---
@app.route('/uploads/<filename>')
def serve_image(filename):
    """Serves images to the phone app"""
    return send_from_directory(config.UPLOAD_FOLDER, filename)

# --- Save Analysis Record ---
@app.route('/save_record', methods=['POST'])
def save_record_endpoint():
    """Receives result from phone, saves image to disk, saves data to DB"""
    try:
        data = request.json
        if not data: return jsonify({"error": "No data"}), 400

        # 1. Save Images to Disk
        img_filename = save_base64_image(data.get('image'), "sample")
        ref_filename = save_base64_image(data.get('reference_chart'), "ref")

        # 2. Save Metadata to DB
        db.save_record(data, img_filename, ref_filename)

        return jsonify({"success": True, "message": "Saved to Pi"})
    except Exception as e:
        print(f"Save Error: {e}")
        return jsonify({"error": str(e)}), 500

# --- Get History ---
@app.route('/get_history/<role>', methods=['GET'])
def get_history_endpoint(role):
    """Fetches history list from DB"""
    try:
        records = db.get_history(role)
        return jsonify(records)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --- NEW: Get Profile ---
@app.route('/get_profile', methods=['GET'])
def get_profile_endpoint():
    """Fetches current User Name and Avatar"""
    try:
        profile = db.get_profile()
        return jsonify(profile)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --- NEW: Update Profile ---
@app.route('/update_profile', methods=['POST'])
def update_profile_endpoint():
    """Updates Name and replaces Avatar"""
    try:
        data = request.json
        name = data.get('name')
        image_b64 = data.get('image') # Optional

        # 1. Handle Wi-Fi Updates (If provided)
        wifi_ssid = data.get('wifiSSID')
        wifi_pass = data.get('wifiPass')
        wifi_updated = False
        
        if wifi_ssid and wifi_pass:
            if len(wifi_pass) >= 8:
                success = update_hostapd_config(wifi_ssid, wifi_pass)
                if success: wifi_updated = True
            else:
                print("Wi-Fi Password too short, skipping update.")
        
        new_avatar_filename = None
        
        # If a new image is provided, handle file cleanup
        if image_b64:
            # 1. Get old profile to delete old image
            old_profile = db.get_profile()
            if old_profile['avatar']:
                old_path = os.path.join(config.UPLOAD_FOLDER, old_profile['avatar'])
                if os.path.exists(old_path):
                    try:
                        os.remove(old_path)
                        print(f"Deleted old avatar: {old_path}")
                    except Exception as del_err:
                        print(f"Failed to delete old avatar: {del_err}")

            # 2. Save new image
            new_avatar_filename = save_base64_image(image_b64, "avatar")
            
        # 3. Update DB
        db.update_profile(name, new_avatar_filename)
        
        return jsonify({
            "success": True, 
            "avatar": new_avatar_filename,
            "wifi_updated": wifi_updated
        })
    except Exception as e:
        print(f"Profile Update Error: {e}")
        return jsonify({"error": str(e)}), 500


def gen_frames():
    # FIX 2: Safety check. If camera didn't load, stop here.
    if not camera:
        return
        
    while True:
        try:
            frame_bytes = camera.get_streaming_frame()
            if frame_bytes:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            eventlet.sleep(0.05) 
        except Exception as e:
            print(f"Stream error: {e}")
            eventlet.sleep(0.5)

@app.route('/video_feed')
def video_feed():
    if not camera: return "No Camera Available", 503
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


# --- 6. SOCKET LOGIC ---

@socketio.on('connect')
def handle_connect():
    print("Client (Phone) Connected!")
    emit('status', {'msg': 'Connected to Urinalysis Hub'})
    # Send immediate status so app knows if camera is there
    emit('HARDWARE_STATUS', {
        'camera_detected': camera is not None,
        'camera_type': 'CSI' if camera else None
    })

@socketio.on('CHECK_HARDWARE')
def handle_hardware_check(data=None):
    print("App requested status check...")
    emit('HARDWARE_STATUS', {
        'camera_detected': camera is not None,
        'camera_type': 'CSI' if camera else None
    })

@socketio.on('TRIGGER_CAPTURE')
def handle_capture(data):
    if not camera:
        emit('ERROR', {'msg': 'No Camera Hardware Available'})
        return

    print("\n--- CAPTURE REQUEST RECEIVED ---")
    
    # 1. Capture High-Res Image
    try:
        raw_image = camera.capture_high_res()
        
        # --- FIX 3: REMOVED COLOR CONVERSION ---
        # Removing this line fixes the Blue Tint.
        # raw_image = cv2.cvtColor(raw_image, cv2.COLOR_RGB2BGR)

        # --- FIX 4: SHARPNESS BOOST ---
        kernel = np.array([[0, -1, 0],
                           [-1, 5,-1],
                           [0, -1, 0]])
        raw_image = cv2.filter2D(raw_image, -1, kernel)
        
        print("Image Captured & Sharpened.")
        
    except Exception as e:
        print(f"Camera Capture Error: {e}")
        return

    # 2. Run AI Analysis
    try:
        if ai_engine:
            print("Running AI Analysis...")
            data = ai_engine.process_image(raw_image)
            
            if "error" in data:
                print(f"Analysis Error: {data['error']}")
                response_diag = {
                    "leukocytes": "-", "nitrites": "-",
                    "advice_medical": "Analysis Failed.", 
                    "advice_layman": data['error']
                }
                full_results = {}
                ref_chart_img = ""
            else:
                print("Analysis Successful!")
                response_diag = {
                    "leukocytes": data["results"].get("Leukocytes", "?"),
                    "nitrites": data["results"].get("Nitrites", "?"),
                    "advice_medical": data.get("diagnosis_med", "No data"),
                    "advice_layman": data.get("diagnosis_lay", "No data")
                }
                full_results = data.get("results", {})
                ref_chart_img = data.get("ref_chart_image", "")
        else:
            print("AI Engine not loaded.")
            response_diag = {"advice_layman": "AI System Error"}
            full_results = {}
            ref_chart_img = ""

    except Exception as e:
        print(f"CRITICAL AI CRASH: {e}")
        response_diag = {"advice_layman": "System Error during analysis"}
        full_results = {}
        ref_chart_img = ""

    # 3. Send Response to Phone
    # Encode processed image (now with Green Box) to Base64
    _, buffer = cv2.imencode('.jpg', raw_image)
    img_b64 = base64.b64encode(buffer).decode('utf-8')
    
    print("Sending Results to Phone...")
    emit('ANALYSIS_COMPLETE', {
        "diagnosis": response_diag,
        "image": img_b64,
        "full_results": full_results,
        "reference_chart": ref_chart_img
    })
    print("--- REQUEST COMPLETE ---\n")

@app.route('/analyze_external', methods=['POST'])
def analyze_external():
    if not ai_engine: return jsonify({"error": "AI Engine not ready"}), 500
    try:
        data = request.json
        if 'image' not in data: return jsonify({"error": "No image data"}), 400
        
        img_data = base64.b64decode(data['image'])
        nparr = np.frombuffer(img_data, np.uint8)
        raw_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if raw_image is None: return jsonify({"error": "Bad image"}), 400
        
        print("Processing External Image...")
        results = ai_engine.process_image(raw_image)
        
        response = {
            "diagnosis": {
                "advice_medical": results.get("diagnosis_med", "Error"),
                "advice_layman": results.get("diagnosis_lay", "Error")
            },
            "full_results": results.get("results", {}),
            "image": data['image'], 
            "reference_chart": results.get("ref_chart_image", "")
        }
        
        _, buffer = cv2.imencode('.jpg', raw_image)
        response['image'] = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify(response)
    except Exception as e:
        print(f"Analysis Failed: {e}")
        return jsonify({"error": str(e)}), 500

@socketio.on('SHUTDOWN_PI')
def handle_shutdown(data=None):
    print("\n!!! SHUTDOWN SEQUENCE INITIATED !!!")
    emit('status', {'msg': 'Raspberry Pi is shutting down...'})
    time.sleep(1)
    try:
        print("Executing: sudo shutdown -h now")
        os.system("sudo shutdown -h now")
    except Exception as e:
        print(f"Error shutting down: {e}")
        emit('status', {'msg': 'Shutdown Failed: Permission Error'})

# --- 7. MAIN ---
if __name__ == '__main__':
    try:
        print("Starting Web Server on port 5000...")
        # Use config host/port if available, otherwise default
        socketio.run(app, host=config.HOST, port=config.PORT)
    except Exception as e:
        print(f"CRITICAL ERROR STARTING SERVER: {e}")

