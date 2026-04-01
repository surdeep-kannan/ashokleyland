import sys
import json
import argparse
import os
from pathlib import Path

# Fix path to import src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import warnings
import logging
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

try:
    from src.pipeline.pipeline import VideoSOPPipeline
except ImportError as e:
    print(json.dumps({"type": "LOG", "msg": f"Import Error: {e}"}), flush=True)
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--context", required=False, default="Industrial assembly line procedure.")
    args = parser.parse_args()

    print(json.dumps({"type": "PROGRESS", "stage": "Booting 6-Stage AI Pipeline...", "percentage": 5}), flush=True)

    def ui_callback(msg, pct):
        # Clip pct for Electron
        p = max(0, min(100, int(pct)))
        print(json.dumps({"type": "PROGRESS", "stage": f"[ashokley] {msg}", "percentage": p}), flush=True)

    try:
        # Check for hand landmarker
        lib_path = Path("hand_landmarker.task")
        if not lib_path.exists():
             # Fallback to shared location if any
             shared_path = Path("d:/ashok/sop-system/backend/hand_landmarker.task")
             if shared_path.exists(): lib_path = shared_path

        pipeline = VideoSOPPipeline(
            hand_model_path=str(lib_path) if lib_path.exists() else "",
            output_dir="./output",
            save_intermediate=True
        )

        print(json.dumps({"type": "LOG", "msg": "Starting video analysis loop..."}), flush=True)
        result = pipeline.run(args.video, progress_callback=ui_callback)

        # Write final SOP as expected by the web application logic
        sop_out = Path("d:/ashok/gen/sop.txt")
        sop_out.parent.mkdir(parents=True, exist_ok=True)
        with open(sop_out, "w", encoding="utf-8") as f:
            f.write(result.sop_text)
            # Add a small separator
            f.write("\n\n--- [DETAILED EVENTS] ---\n")
            f.write(json.dumps(result.events, indent=2))

        print(json.dumps({"type": "PROGRESS", "stage": "Analysis Perfected.", "percentage": 100}), flush=True)
        print(json.dumps({"type": "COMPLETE", "code": 0}), flush=True)

    except Exception as e:
        print(json.dumps({"type": "LOG", "msg": f"CRITICAL PIPELINE ERROR: {str(e)}"}), flush=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
