"""
Test du POC Doublage Chatterbox sur RunPod avec 1211(1).mp4 (ou sa version déjà nettoyée).
Usage :
  ..\gomclip-poc\.venv\Scripts\python.exe test_dub_runpod.py <ENDPOINT_ID_DUB> [target_lang]
"""

import base64
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    load_dotenv(root / "gomclip-web" / ".env.local")
    api_key = os.getenv("RUNPOD_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")

    endpoint_id = sys.argv[1] if len(sys.argv) > 1 else os.getenv("RUNPOD_DUB_ENDPOINT_ID")
    target_lang = sys.argv[2] if len(sys.argv) > 2 else "en"

    if not api_key or not endpoint_id:
        print("Usage: python test_dub_runpod.py <RUNPOD_DUB_ENDPOINT_ID> [en|es|fr]")
        sys.exit(1)

    vid = root / "gomclip-poc" / "output" / "1211(1)_runpod_clean.mp4"
    if not vid.exists():
        vid = root / "gomclip-web" / "public" / "samples" / "demo-after.mp4"

    print(f"Envoi de {vid.name} vers RunPod Dub POC ({endpoint_id}) -> langue={target_lang}...")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "input": {
            "video_base64": base64.b64encode(vid.read_bytes()).decode("ascii"),
            "target_lang": target_lang,
            "gemini_api_key": gemini_key,
            "max_seconds": 15,
        }
    }

    t0 = time.time()
    r = requests.post(f"https://api.runpod.ai/v2/{endpoint_id}/run", json=payload, headers=headers, timeout=60)
    r.raise_for_status()
    job_id = r.json()["id"]
    print(f"Job lancé : {job_id} — attente GPU...")

    while True:
        st = requests.get(f"https://api.runpod.ai/v2/{endpoint_id}/status/{job_id}", headers=headers, timeout=30)
        st.raise_for_status()
        data = st.json()
        status = data.get("status")
        if status == "COMPLETED":
            out = data["output"]
            exec_s = data.get("executionTime", 0) / 1000.0
            out_file = root / "gomclip-poc" / "output" / f"1211_dubbed_{target_lang}_chatterbox.mp4"
            out_file.write_bytes(base64.b64decode(out["video_base64"]))
            print("\n" + "=" * 55)
            print(f"[SUCCÈS DOUBLAGE] Vidéo sauvée : {out_file}")
            print(f"  Langue source : {out.get('source_lang')} -> {out.get('target_lang')}")
            print(f"  Temps GPU     : {exec_s:.1f}s (attente totale : {time.time() - t0:.1f}s)")
            print(f"  Étapes        : {out.get('timings')}")
            print(f"  Coût réel     : ~{exec_s * 0.00025 * 605:.1f} FCFA")
            print("=" * 55)
            for s in out.get("segments", []):
                print(f"  [{s['start']:.1f}s-{s['end']:.1f}s] {s['orig']}  ==>  {s['dub']}")
            break
        if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            print("[ÉCHEC]", data)
            sys.exit(1)
        time.sleep(3)


if __name__ == "__main__":
    main()
