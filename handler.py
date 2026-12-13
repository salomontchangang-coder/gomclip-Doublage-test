"""
GomClip — POC Doublage IA (Chatterbox Multilingual + Clonage vocal + Demucs + Faster-Whisper + Calage Timeline exact)
Dépôt isolé pour tester la qualité de doublage sans toucher au worker de gommage en production.
"""

import base64
import json
import subprocess
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import requests
import runpod
import torch
import torchaudio as ta
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from faster_whisper import WhisperModel

warnings.filterwarnings("ignore")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WHISPER_MODEL = WhisperModel(
    "small",
    device=DEVICE,
    compute_type="float16" if DEVICE == "cuda" else "int8",
)
CHATTERBOX_MODEL = ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)
print(f"[GomClip Dub POC] Prêt | device={DEVICE} | sr={CHATTERBOX_MODEL.sr}", flush=True)


def _run_cmd(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Commande échouée ({cmd[0]}): {res.stderr[-500:]}")


def _pick_best_voice_reference(vocals_wav: Path, segments: list[dict], out_ref: Path) -> Path:
    """Extrait automatiquement 6 à 9s de voix nette depuis la piste vocale isolée pour le clonage."""
    wav, sr = ta.load(str(vocals_wav))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    total_sec = wav.shape[1] / float(sr)

    # Cherche le plus long segment continu (ou couple de segments) entre 5s et 10s
    best_start, best_end = 0.0, min(8.0, total_sec)
    if segments:
        best_seg = max(segments, key=lambda s: float(s["end"]) - float(s["start"]))
        best_start = max(0.0, float(best_seg["start"]))
        best_end = min(total_sec, max(best_start + 7.5, float(best_seg["end"])))
        if best_end - best_start < 4.5 and total_sec >= 6.0:
            best_start = 0.0
            best_end = min(total_sec, 8.0)

    s_idx = int(best_start * sr)
    e_idx = min(wav.shape[1], int(best_end * sr))
    ta.save(str(out_ref), wav[:, s_idx:e_idx], sr)
    return out_ref


def _translate_segments_gemini(segments: list[dict], target_lang: str, api_key: str) -> list[str]:
    lang_names = {
        "fr": "French",
        "en": "English",
        "es": "Spanish",
        "pt": "Portuguese (Brazil)",
        "ar": "Arabic",
    }
    lang_name = lang_names.get(target_lang, target_lang)
    payload_segs = [
        {
            "i": i,
            "text": s["text"],
            "seconds": round(float(s["end"]) - float(s["start"]), 2),
        }
        for i, s in enumerate(segments)
    ]

    prompt = (
        f"You dub a viral short-form video into natural spoken {lang_name}.\n"
        f"Translate each segment so a voice actor can speak it comfortably within 'seconds' "
        f"(keep it punchy, conversational, and similar in syllable count to the original).\n"
        f"Return ONLY JSON: {{\"segments\":[{{\"i\":0,\"text\":\"...\"}}]}}.\n\n"
        f"Segments:\n{json.dumps(payload_segs, ensure_ascii=False)}"
    )

    r = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent",
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        json={
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.4},
        },
        timeout=30,
    )
    r.raise_for_status()
    raw = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    parsed = json.loads(raw)

    out = [s["text"] for s in segments]
    for item in parsed.get("segments", []):
        idx = item.get("i")
        if isinstance(idx, int) and 0 <= idx < len(out) and item.get("text"):
            out[idx] = str(item["text"]).strip()
    return out


def _fit_wav_to_slot(in_wav: Path, out_wav: Path, max_dur_sec: float, target_sr: int) -> np.ndarray:
    """Ajuste la vitesse proprement (sans changer la tonalité) si la réplique dépasse son créneau."""
    wav, sr = ta.load(str(in_wav))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    dur = wav.shape[1] / float(sr)

    if dur > max_dur_sec and max_dur_sec > 0.35:
        ratio = min(1.38, dur / max_dur_sec)
        # Chaînage propre atempo (FFmpeg atempo accepte [0.5, 2.0])
        _run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(in_wav),
            "-af", f"atempo={ratio:.3f},aresample={target_sr}",
            "-ac", "1",
            str(out_wav),
        ])
    else:
        _run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(in_wav),
            "-af", f"aresample={target_sr}",
            "-ac", "1",
            str(out_wav),
        ])

    fitted, _ = ta.load(str(out_wav))
    arr = fitted[0].numpy().astype(np.float32)
    max_samples = int(max_dur_sec * target_sr)
    if len(arr) > max_samples > 0:
        arr = arr[:max_samples]
    return arr


def handler(job: dict) -> dict:
    t0 = time.time()
    timings: dict[str, float] = {}
    inp = job.get("input", {})

    video_url = inp.get("video_url")
    video_b64 = inp.get("video_base64")
    target_lang = str(inp.get("target_lang", "en")).lower()
    gemini_api_key = inp.get("gemini_api_key")
    custom_segments = inp.get("segments")
    max_seconds = int(inp.get("max_seconds", 60))

    if not video_url and not video_b64:
        return {"error": "video_url ou video_base64 requis."}

    with tempfile.TemporaryDirectory(prefix="gomclip_dub_") as tmp:
        work = Path(tmp)
        in_vid = work / "input.mp4"
        if video_url:
            resp = requests.get(video_url, timeout=180)
            resp.raise_for_status()
            in_vid.write_bytes(resp.content)
        else:
            in_vid.write_bytes(base64.b64decode(video_b64))

        # 1. Extraction audio + découpe vidéo à max_seconds
        clip_vid = work / "clip.mp4"
        audio_wav = work / "audio.wav"
        _run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(in_vid), "-t", str(max_seconds),
            "-c", "copy", str(clip_vid),
        ])
        _run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(clip_vid), "-vn", "-ac", "2", "-ar", "44100",
            str(audio_wav),
        ])

        # 2. Séparation Voix / Musique-Bruitages via Demucs
        t_sep = time.time()
        sep_dir = work / "demucs"
        _run_cmd([
            "python", "-m", "demucs",
            "--two-stems=vocals",
            "-n", "htdemucs",
            "-d", DEVICE,
            "-o", str(sep_dir),
            str(audio_wav),
        ])
        stem_dir = sep_dir / "htdemucs" / "audio"
        vocals_wav = stem_dir / "vocals.wav"
        bg_wav = stem_dir / "no_vocals.wav"
        timings["demucs_s"] = round(time.time() - t_sep, 2)

        # 3. Transcription & timestamps exacts via Faster-Whisper
        t_asr = time.time()
        raw_segs, info = WHISPER_MODEL.transcribe(
            str(vocals_wav),
            vad_filter=True,
            word_timestamps=False,
        )
        segments = [
            {"start": float(s.start), "end": float(s.end), "text": s.text.strip()}
            for s in raw_segs
            if s.text.strip()
        ]
        timings["whisper_s"] = round(time.time() - t_asr, 2)

        if not segments:
            return {"error": "Aucune parole détectée dans cette vidéo."}

        # 4. Extraction de la voix de référence pour clonage Chatterbox
        ref_voice = _pick_best_voice_reference(vocals_wav, segments, work / "ref_voice.wav")

        # 5. Traduction calibrée
        t_tr = time.time()
        if isinstance(custom_segments, list) and len(custom_segments) == len(segments):
            translated_texts = [str(x) for x in custom_segments]
        elif gemini_api_key:
            translated_texts = _translate_segments_gemini(segments, target_lang, gemini_api_key)
        else:
            translated_texts = [s["text"] for s in segments]
        timings["translate_s"] = round(time.time() - t_tr, 2)

        # 6. Synthèse vocale clonée Chatterbox + calage exact sur la timeline
        t_tts = time.time()
        bg_tensor, bg_sr = ta.load(str(bg_wav))
        if bg_tensor.shape[0] > 1:
            bg_mono = bg_tensor.mean(dim=0).numpy().astype(np.float32)
        else:
            bg_mono = bg_tensor[0].numpy().astype(np.float32)

        dub_track = np.zeros_like(bg_mono, dtype=np.float32)
        total_dur_s = len(bg_mono) / float(bg_sr)

        for i, (seg, tr_text) in enumerate(zip(segments, translated_texts)):
            if not tr_text:
                continue
            start_s = float(seg["start"])
            next_start_s = float(segments[i + 1]["start"]) - 0.06 if i + 1 < len(segments) else total_dur_s
            slot_dur = max(0.4, min(next_start_s - start_s, (float(seg["end"]) - start_s) * 1.25))

            raw_tts_wav = work / f"tts_{i:03d}.wav"
            fit_tts_wav = work / f"fit_{i:03d}.wav"
            wav_out = CHATTERBOX_MODEL.generate(
                tr_text,
                language_id=target_lang,
                audio_prompt_path=str(ref_voice),
            )
            ta.save(str(raw_tts_wav), wav_out.cpu(), CHATTERBOX_MODEL.sr)

            arr = _fit_wav_to_slot(raw_tts_wav, fit_tts_wav, slot_dur, bg_sr)
            idx0 = int(start_s * bg_sr)
            end_idx = min(len(dub_track), idx0 + len(arr))
            if end_idx > idx0:
                dub_track[idx0:end_idx] += arr[: end_idx - idx0]
        timings["chatterbox_s"] = round(time.time() - t_tts, 2)

        # 7. Mixage doux musique (-3.5dB) + voix doublée normalisée -> MP4 final
        mixed = np.clip(bg_mono * 0.65 + dub_track * 1.05, -0.98, 0.98)
        mixed_wav = work / "dub_mixed.wav"
        ta.save(str(mixed_wav), torch.from_numpy(mixed).unsqueeze(0), bg_sr)

        out_mp4 = work / "dubbed_final.mp4"
        _run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(clip_vid), "-i", str(mixed_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(out_mp4),
        ])

        elapsed = round(time.time() - t0, 2)
        return {
            "status": "ok",
            "source_lang": getattr(info, "language", None),
            "target_lang": target_lang,
            "segments": [
                {"start": s["start"], "end": s["end"], "orig": s["text"], "dub": t}
                for s, t in zip(segments, translated_texts)
            ],
            "elapsed_sec": elapsed,
            "timings": timings,
            "video_base64": base64.b64encode(out_mp4.read_bytes()).decode("ascii"),
        }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
