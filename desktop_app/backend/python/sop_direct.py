# sop_direct.py — refined to be mission-critical
import re, os, time, json
import pandas as pd
import requests

# ── CONFIG ──
REPORT = r"d:\ashok\gen\chunk_00_report.txt"
OUT_TXT = r"d:\ashok\gen\sop.txt"
OUT_XLS = r"d:\ashok\gen\sop_report.xlsx"

def ask_ollama_to_refine(raw_steps):
    print(f"[REFINING] Sending {len(raw_steps)} chars to Ollama Llama3...")
    prompt = (
        "You are an Industrial SOP Writer. Transform these timestamps and actions into a professional numbered SOP.\n\n"
        f"DATA:\n{raw_steps}\n\n"
        "OUTPUT ONLY THE SOP STEPS."
    )
    try:
        res = requests.post("http://localhost:11434/api/generate", json={
            "model": "llama3:latest",
            "prompt": prompt,
            "stream": False
        }, timeout=50)
        if res.status_code == 200:
            return res.json().get("response", "").strip()
    except Exception as e:
        print(f"[REFINING ERROR] {e}")
    return raw_steps # Fallback to raw if Ollama is down

if __name__ == "__main__":
    print(f"[SOP] Processing {REPORT}...")
    if not os.path.exists(REPORT):
        print(f"[CRITICAL] {REPORT} NOT FOUND!")
        exit(1)

    try:
        with open(REPORT, "r", encoding="utf-8-sig") as f:
            lines = f.readlines()
        
        frames = []
        raw_text_for_ai = ""

        for line in lines:
            line = line.strip()
            if "ACTION:" not in line: continue
            
            m = re.match(r"Time (\d+:\d+:\d+):\s*ACTION:\s*(.*?)(?:\s*\|\s*SCENE:\s*(.*))?$", line)
            if m:
                ts, action, scene = m.groups()
                frames.append({"Timestamp": ts, "Analyzed Interaction": action, "Scene Context": scene or ""})
                raw_text_for_ai += f"[{ts}] {action}\n"

        print(f"[SOP] Extracted {len(frames)} log entries.")
        if not frames:
            print("[CRITICAL] NO ACTIONS EXTRACTED! Check log format.")
            exit(1)

        refined_sop = ask_ollama_to_refine(raw_text_for_ai)

        with open(OUT_TXT, "w", encoding="utf-8") as f:
            f.write(refined_sop)
        
        df = pd.DataFrame(frames)
        with pd.ExcelWriter(OUT_XLS, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Action Log')
            pd.DataFrame({"Instructions": refined_sop.split('\n')}).to_excel(writer, index=False, sheet_name='SOP Steps')

        print(f"[SUCCESS] SOP Generated: {OUT_TXT}")
        print(f"[SUCCESS] Excel Report: {OUT_XLS}")

    except Exception as e:
        print(f"[SOP GENERATION CRASH] {e}")
        import traceback
        traceback.print_exc()
