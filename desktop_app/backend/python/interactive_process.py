import os
import sys
import json
import argparse
import time
import threading
import queue
import base64
import requests

try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    print(f"DEBUG: MediaPipe path: {mp.__file__}", flush=True)
except Exception as e:
    print(f"DEBUG: MediaPipe import failed: {e}", flush=True)

# Stdin Queue for non-blocking commands
input_queue = queue.Queue()
def stdin_listener():
    print(json.dumps({"type": "LOG", "msg": "DEBUG: Stdin listener thread started."}), flush=True)
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
            input_queue.put(data)
        except Exception as e:
            print(json.dumps({"type": "LOG", "msg": f"Stdin JSON Error: {e} for line: {line}"}), flush=True)

# Parse quickly without waiting for torch so we can emit initial JSON hook
parser = argparse.ArgumentParser()
parser.add_argument("--video", required=True)
parser.add_argument("--context", required=False, default="Industrial assembly line worker performing standard operating procedure.")
args = parser.parse_args()
VIDEO_PATH = args.video
VIDEO_CONTEXT = args.context

print(json.dumps({"type": "PROGRESS", "stage": "Scanning Libraries...", "percentage": 2}), flush=True)

import re
import cv2
import time
import warnings

print(json.dumps({"type": "LOG", "msg": "Importing PyTorch (this takes 10s)..."}), flush=True)
import torch

print(json.dumps({"type": "LOG", "msg": "Importing Transformers (this takes 10s)..."}), flush=True)
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

print(json.dumps({"type": "LOG", "msg": "Importing YOLO..."}), flush=True)
from ultralytics import YOLO
warnings.filterwarnings("ignore")


def free_gpu():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ── FULL-FRAME ACTION ANALYSIS via LLaVA ──────────────────────────────────────
def ask_action(full_frame, hand_bbox, context, timestamp):
    """
    Analyzes the wide area around the hand to identify the tool/equipment.
    Uses 50% extra padding to see the context.
    """
    h, w = full_frame.shape[:2]
    # Convert pct bbox to pixels
    x1, y1, x2, y2 = [int(v * (w if i % 2 == 0 else h) / 100) for i, v in enumerate(hand_bbox)]
    
    # [FIX] WIDE CONTEXT: Add 50% padding to see the WHOLE TOOL + PART
    pad_w, pad_h = int((x2-x1)*0.5), int((y2-y1)*0.5)
    crop = full_frame[max(0, y1-pad_h):min(h, y2+pad_h), max(0, x1-pad_w):min(w, x2+pad_w)]
    
    if crop.size == 0: 
        crop = full_frame
    else:
        # RESIZE for speed - smaller image = faster LLaVA inference
        max_dim = 480 # Slightly larger for context
        ch, cw = crop.shape[:2]
        if cw > max_dim or ch > max_dim:
            scale = max_dim / max(cw, ch)
            crop = cv2.resize(crop, (int(cw*scale), int(ch*scale)))

    _, buffer = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 75])
    crop_b64 = base64.b64encode(buffer).decode('utf-8')

    prompt = (
        f"Context: {context}\n"
        "TASK: Identify ONLY the industrial tool or engine part being held or touched by these hands.\n"
        "GUIDELINES:\n"
        "1. Identify the name of the equipment (e.g., 'Zero-Arm', 'Bolt', 'Crankshaft Shell').\n"
        "2. If you cannot identify the specific equipment, output exactly the word 'Tool'.\n"
        "3. Focus on what is INSIDE the worker's grip or at their fingertips.\n"
        "4. DO NOT mention the hand itself. DO NOT use 'Holding' or 'Touching' in the start.\n"
        "5. NO filler words. NO introductory phrases."
    )
    
    # Retry loop with Expert-in-the-loop learning
    for attempt in range(3):
        try:
            payload = {
                "model": "llava:latest",
                "prompt": prompt,
                "images": [crop_b64],
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 40}
            }
            res = requests.post("http://localhost:11434/api/generate", json=payload, timeout=90)
            if res.status_code == 200:
                answer = res.json().get("response", "").strip()
                # Clean prefix hallucinations
                answer = re.sub(r'^(Sure|Certainly|In this image|I see|The image shows|Based on|The tool is)[,!.]?\s*', '', answer, flags=re.IGNORECASE)
                answer = answer.split('\n')[0].strip()
                
                # [STRICT] Check if it's broad or specific
                uncertain_keywords = ["tool", "machine", "something", "part", "component", "object", "unknown", "thing"]
                is_unidentified = any(k == answer.lower() for k in uncertain_keywords) or len(answer) < 3

                # If identified correctly or is a generic Tool, we go to handle_discovery for stable IDs
                return ("DISCOVERY", answer) if not is_unidentified else ("DISCOVERY", "Tool")

        except Exception as e:
            if attempt == 2:
                print(json.dumps({"type": "LOG", "msg": f"AI Inference Error: {e}"}), flush=True)
            time.sleep(1)
            
    return "Unknown interaction"


# ── YOLO: only for tool/part DETECTION overlay, not labelling ─────────────────
# We keep YOLO just to draw bounding boxes on the frontend overlay.
# Labels are intentionally generic — LLaVA handles actual identification.
# YOLO Classes for Highlighting & Human-in-the-loop selection
TOOL_CLASSES = {
    "scissors", "knife", "bottle", "cup", "bowl",
    "cell phone", "laptop", "book", "clock",
    # Tools/Parts to highlight for user
    "wrench", "bolt", "screwdriver", "hammer", "pliers", "tool"
}


# Global memory for confirmed labels (Action/Part Learning)
GLOBAL_MEMORY = {}
TOOL_ID_COUNTER = 1

def handle_discovery(visual_desc, frame_b64=None):
    global TOOL_ID_COUNTER
    
    # 1. Standardize Visual Label
    clean_desc = visual_desc.lower().strip()
    
    # 2. Check if we've seen this EXACT name before in memory
    for known_desc, assigned_label in GLOBAL_MEMORY.items():
        # If it's a specific tool name (not generic "tool"), match accurately
        if clean_desc != "tool" and clean_desc in known_desc.lower():
            return assigned_label
            
    # 3. New discovery!
    new_label = f"Tool {TOOL_ID_COUNTER}"
    # Use the counter label as the primary ID
    GLOBAL_MEMORY[visual_desc] = new_label
    
    # Emit a visual confirmation log to the UI ONLY for new numbers
    print(json.dumps({
        "type": "LOG", 
        "msg": f"✨ DISCOVERY: New Equipment Found -> {new_label} ({visual_desc})",
        "image": frame_b64 
    }), flush=True)
    
    TOOL_ID_COUNTER += 1
    return new_label

def main():
    if not os.path.exists(VIDEO_PATH):
        print(json.dumps({"type": "PROGRESS", "stage": "Error: Video not found", "percentage": 100}), flush=True)
        return

    print(json.dumps({"type": "PROGRESS", "stage": "Loading BLIP Scene Captioner...", "percentage": 5}), flush=True)
    device = torch.device("cpu")
    blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    blip_model     = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)

    print(json.dumps({"type": "PROGRESS", "stage": "Loading YOLO Nano (Ultra-fast CPU Detection)...", "percentage": 10}), flush=True)
    yolo_model = YOLO("yolo11n.pt")
    yolo_model.to("cpu")

    print(json.dumps({"type": "PROGRESS", "stage": "Loading Mediapipe Tasks (Hands)...", "percentage": 12}), flush=True)
    hands_detector = None
    try:
        model_path = os.path.join(os.path.dirname(__file__), 'hand_landmarker_new.task')
        base_options = python.BaseOptions(model_asset_path=model_path)
        # LOWER CONFIDENCE TO 0.20 to catch hands more easily
        options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=4, min_hand_detection_confidence=0.20)
        hands_detector = vision.HandLandmarker.create_from_options(options)
        print(json.dumps({"type": "LOG", "msg": "HIGH-FREQUENCY MediaPipe Tasks initialized."}), flush=True)
    except Exception as e:
        print(json.dumps({"type": "LOG", "msg": f"MediaPipe Tasks Init Error: {str(e)}"}), flush=True)

    threading.Thread(target=stdin_listener, daemon=True).start()



    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(json.dumps({"type": "PROGRESS", "stage": "Error: Cannot open video", "percentage": 100}), flush=True)
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    fast_sample  = max(1, int(fps / 15))  # High frequency! ~15 check per second for testing hands

    print(json.dumps({"type": "PROGRESS", "stage": f"Video opened — {total_frames} frames @ {fps:.1f}fps", "percentage": 15}), flush=True)

    frame_idx   = 0
    report_lines = []

    # ── Architecture: Step Segmentation Variables ──
    prev_gray = None
    motion_threshold = 8.0  # Average pixel difference threshold to trigger "action"
    is_active = False
    cooldown_frames = 0
    max_cooldown = 3        # Buffer to prevent over-segmentation on tiny pauses
    current_step_frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        if frame_idx % fast_sample != 0:
            continue

        pct       = 15 + int((frame_idx / total_frames) * 75)
        timestamp = float(frame_idx / fps)
        height, width = frame.shape[:2]

        # ── 1. Pipeline Signal Control ──
        while not input_queue.empty():
            msg = input_queue.get()
            mtype = msg.get("type")
            if mtype == "PAUSE":
                print(json.dumps({"type": "PROGRESS", "stage": "Paused by user", "percentage": pct}), flush=True)
                paused = True
                while paused:
                    time.sleep(0.1)
                    while not input_queue.empty():
                        inner = input_queue.get()
                        if inner.get("type") == "RESUME":
                            print(json.dumps({"type": "PROGRESS", "stage": "Resuming...", "percentage": pct}), flush=True)
                            paused = False
                            break
            elif mtype == "RESUME":
                 # In case a resume signal was sent while not explicitly in a pause loop
                 pass

        # ── 2. Step Segmentation (Difference Calculation) ──
        # Resize aggressively to compute fast difference
        small_f = cv2.resize(frame, (160, 120))
        gray = cv2.cvtColor(small_f, cv2.COLOR_BGR2GRAY)
        
        if prev_gray is None:
            prev_gray = gray
            continue
            
        diff_score = cv2.absdiff(gray, prev_gray).mean()
        prev_gray = gray

        # ── OBJECT PIPELINE OVERLAY ──
        detection_list = []

        # ── YOLO TOOL/PART HIGHLIGHTING (High Confidence) ──
        for res in yolo_model(frame, verbose=False):
            if res.boxes is None: continue
            names = res.names
            for det in res.boxes.data.cpu().numpy():
                x1, y1, x2, y2, conf, cls = det
                lbl = names.get(int(cls), "unknown")
                if float(conf) < 0.25: continue # Low threshold to show possibilities
                if lbl not in TOOL_CLASSES: continue

                bbox_pct = [
                    round(float(x1 / width  * 100), 2),
                    round(float(y1 / height * 100), 2),
                    round(float(x2 / width  * 100), 2),
                    round(float(y2 / height * 100), 2),
                ]
                detection_list.append({"label": lbl, "conf": round(float(conf), 2), "bbox": bbox_pct})

        # ── INDUSTRIAL INTERACTION TRACKING (Proxy for Black-Gloved Hands) ──
        interaction_found = False
        
        # 1. Try MediaPipe first (Modern Tasks API)
        if hands_detector:
            try:
                # Ensure it's RGB for MP
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                hand_landmarker_result = hands_detector.detect(mp_image)
                
                if hand_landmarker_result.hand_landmarks:
                    interaction_found = True
                    for landmarks in hand_landmarker_result.hand_landmarks:
                        hx_min, hy_min = width, height
                        hx_max, hy_max = 0, 0
                        for lm in landmarks:
                            lx, ly = int(lm.x * width), int(lm.y * height)
                            hx_min, hy_min = min(hx_min, lx), min(hy_min, ly)
                            hx_max, hy_max = max(hx_max, lx), max(hy_max, ly)
                        
                        pad = 40
                        bbox_pct = [
                            round(float((hx_min - pad) / width  * 100), 2),
                            round(float((hy_min - pad) / height * 100), 2),
                            round(float((hx_max + pad) / width  * 100), 2),
                            round(float((hy_max + pad) / height * 100), 2),
                        ]
                        detection_list.append({"label": "hand", "conf": 0.99, "bbox": bbox_pct})
            except Exception as e:
                pass

        # 2. PROXY: If MediaPipe misses (likely due to black gloves), use Motion Tracking
        if not interaction_found and prev_gray is not None:
            small_curr = cv2.resize(frame, (320, 240))
            gray_curr = cv2.cvtColor(small_curr, cv2.COLOR_BGR2GRAY)
            # Use the higher-res motion check specifically for the bounding box
            if hasattr(main, 'last_gray_high'):
                diff = cv2.absdiff(gray_curr, main.last_gray_high)
                _, thr = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(largest) > 400:
                        mx, my, mw, mh = cv2.boundingRect(largest)
                        # Scaling back to original size
                        scale_x = width / 320
                        scale_y = height / 240
                        bbox_pct = [
                            round(float((mx * scale_x) / width * 100), 2),
                            round(float((my * scale_y) / height * 100), 2),
                            round(float(((mx+mw) * scale_x) / width * 100), 2),
                            round(float(((my+mh) * scale_y) / height * 100), 2),
                        ]
                        detection_list.append({"label": "hand", "conf": 0.80, "bbox": bbox_pct})
            main.last_gray_high = gray_curr

        if detection_list:
            print(json.dumps({"type": "DETECTIONS", "timestamp": timestamp, "objects": detection_list}), flush=True)

        # ── 3. Step Boundary Detection & Grouping ──
        if diff_score > motion_threshold:
            if not is_active:
                print(json.dumps({"type": "PROGRESS", "stage": f"Action Started (Motion Spike)", "percentage": pct, "timestamp": timestamp}), flush=True)
            is_active = True
            cooldown_frames = 0
            current_step_frames.append({"frame": frame.copy(), "ts": timestamp, "score": diff_score})
        elif is_active:
            cooldown_frames += 1
            current_step_frames.append({"frame": frame.copy(), "ts": timestamp, "score": diff_score})

        # ── 3.5 Force Step Finalization (End of Action OR Max Length Reached) ──
        if is_active and (cooldown_frames >= max_cooldown or len(current_step_frames) > 20):
            is_active = False
            
            # 4. Step Finalization (Ignore micro-jitters under ~0.5s)
            if len(current_step_frames) >= 3:
                print(json.dumps({"type": "PROGRESS", "stage": f"Action Finished -> Analyzing Peak Frame...", "percentage": pct, "timestamp": timestamp}), flush=True)
                
                # Feature Extraction -> extract mathematically highest-motion peak keyframe
                peak_data = max(current_step_frames, key=lambda x: x["score"])
                peak_frame = peak_data["frame"]
                peak_ts = peak_data["ts"]
                
                _, buffer = cv2.imencode('.jpg', peak_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                frame_b64 = base64.b64encode(buffer).decode('utf-8')
                
                # ── ZOOM-AND-ANALYZE (Focus on Held Object) ──
                # Find the best hand bbox to zoom in on
                target_hand_bbox = [25, 25, 75, 75] # default center
                for d in detection_list:
                    if d["label"] == "hand":
                        target_hand_bbox = d["bbox"]
                        break

                result = ask_action(peak_frame, target_hand_bbox, VIDEO_CONTEXT, peak_ts)
                
                # Process Discovery Logic
                if isinstance(result, tuple) and result[0] == "DISCOVERY":
                    action_desc = handle_discovery(result[1], frame_b64)
                else:
                    action_desc = result

                print(json.dumps({"type": "LOG", "msg": f"Action Detected: {action_desc}"}), flush=True)
                
                # BLIP Fallback
                pil_img = Image.fromarray(cv2.cvtColor(peak_frame, cv2.COLOR_BGR2RGB))
                inputs  = blip_processor(pil_img, return_tensors="pt").to(device)
                try:
                    ids     = blip_model.generate(**inputs, max_length=60, min_length=15, num_beams=5)
                    caption = blip_processor.decode(ids[0], skip_special_tokens=True)
                    caption = re.sub(r'\b(\w+)( \1){2,}', r'\1', caption).strip()
                except: caption = ""
                
                # Build Output
                ts_str = time.strftime('%H:%M:%S', time.gmtime(int(peak_ts)))
                if action_desc:
                    report_lines.append(f"Time {ts_str}: ACTION: {action_desc} | SCENE: {caption}")
                elif caption:
                    report_lines.append(f"Time {ts_str}: SCENE: {caption}")
                    
            # Reset buffer for next step
            current_step_frames = []

    # Final sweep in case video ended mid-action
    if current_step_frames and len(current_step_frames) >= 3:
        peak_data = max(current_step_frames, key=lambda x: x["score"])
        _, buffer = cv2.imencode('.jpg', peak_data["frame"], [cv2.IMWRITE_JPEG_QUALITY, 75])
        frame_b64 = base64.b64encode(buffer).decode('utf-8')
        action_desc = ask_action(frame_b64, VIDEO_CONTEXT, peak_data["ts"])
        if action_desc:
            ts_str = time.strftime('%H:%M:%S', time.gmtime(int(peak_data["ts"])))
            report_lines.append(f"Time {ts_str}: ACTION: {action_desc} | SCENE: (eof)")

    cap.release()
    free_gpu()

    print(json.dumps({"type": "PROGRESS", "stage": "Writing analysis report...", "percentage": 92}), flush=True)

    os.makedirs(r"d:\ashok\gen", exist_ok=True)
    report_path = r"d:\ashok\gen\chunk_00_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(json.dumps({"type": "PROGRESS", "stage": "Generating SOP from analysis...", "percentage": 95}), flush=True)
    time.sleep(1)

    sys_cmd = r"d:\ashok\gen\venv\Scripts\python.exe d:\ashok\sop-system\backend\python\sop_direct.py"
    os.system(sys_cmd)

    print(json.dumps({
        "type": "COMPLETE",
        "code": 0,
        "sopPath": r"d:\ashok\gen\subway_sop.txt"
    }), flush=True)


if __name__ == "__main__":
    main()
