"""
GomClip — Worker Doublage IA Hybride (RunPod Serverless)
- Storytelling / Voix-off solo -> Chatterbox Multilingual (clonage voix + rythme, 0 frais API TTS)
- Séries / Animés / Dialogues multi-voix -> Gemini TTS via OpenRouter (ou Google direct)
  (distingue anime_cartoon vs serious_drama + voix fixes Puck/Charon/Fenrir/Kore/Aoede, avec fallback Edge-TTS)
- Supporte upload_url (PUT direct B2 / Supabase Storage) pour les vidéos jusqu'à 3 minutes.
"""

import asyncio
import base64
import json
import subprocess
import tempfile
import threading
import time
import warnings
import wave
from pathlib import Path

import edge_tts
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
print(f"[GomClip Dub Hybride] Prêt | device={DEVICE} | sr={CHATTERBOX_MODEL.sr}", flush=True)


def _run_cmd(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Commande échouée ({cmd[0]}): {res.stderr[-500:]}")


def _estimate_pitch_hz(vocals_wav: Path, start_s: float, end_s: float) -> int:
    """Estime la hauteur moyenne (Hz) d'une réplique pour aider à distinguer voix grave/aiguë."""
    try:
        wav, sr = ta.load(str(vocals_wav))
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        i0 = max(0, int(start_s * sr))
        i1 = min(wav.shape[1], int(end_s * sr))
        seg = wav[0, i0:i1].numpy()
        if len(seg) < sr * 0.25:
            return 150
        mid = seg[len(seg) // 4 : (3 * len(seg)) // 4]
        if len(mid) < int(sr * 0.08):
            mid = seg
        win = mid[: min(len(mid), int(sr * 0.15))]
        win = win - np.mean(win)
        corr = np.correlate(win, win, mode="full")[len(win) - 1 :]
        min_lag = max(1, int(sr / 320))
        max_lag = min(len(corr) - 1, int(sr / 75))
        if max_lag <= min_lag:
            return 150
        lag = min_lag + int(np.argmax(corr[min_lag:max_lag]))
        return int(sr / max(1, lag))
    except Exception:
        return 150


def _pick_best_voice_reference(vocals_wav: Path, segments: list[dict], out_ref: Path) -> Path:
    wav, sr = ta.load(str(vocals_wav))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    total_sec = wav.shape[1] / float(sr)

    best_start, best_end = 0.0, min(8.0, total_sec)
    if segments:
        best_seg = max(segments, key=lambda s: float(s["end"]) - float(s["start"]))
        best_start = max(0.0, float(best_seg["start"]))
        best_end = min(total_sec, max(best_start + 7.5, float(best_seg["end"])))
        if best_end - best_start < 4.5 and total_sec >= 6.0:
            best_start = 0.0
            best_end = min(total_sec, 8.0)

    ta.save(str(out_ref), wav[:, int(best_start * sr) : min(wav.shape[1], int(best_end * sr))], sr)
    return out_ref


def _analyze_and_translate_gemini(
    segments: list[dict],
    target_lang: str,
    dub_mode: str,
    api_key: str | None = None,
    openrouter_api_key: str | None = None,
) -> dict:
    """
    1 seul appel Gemini (via OpenRouter en priorité, ou Google direct en secours) :
    - Déduit si la vidéo est un récit solo (storytelling) ou une série/dialogue multi-personnages
    - Déduit le genre (anime_cartoon vs serious_drama)
    - Traduit chaque réplique à la durée exacte + attribue une voix fixe (Puck, Charon, Fenrir, Kore, Aoede)
    """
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
            "pitch_hz": s.get("pitch_hz", 150),
        }
        for i, s in enumerate(segments)
    ]

    prompt = (
        f"You are a dubbing director translating a short viral video into natural spoken {lang_name}.\n"
        f"Analyze the script and pitch_hz hints (<160 Hz usually male, >175 Hz usually female/child):\n"
        f"1. Determine 'content_type': 'storytelling' (single narrator telling a story) or 'series' (multi-character dialogue, anime/series).\n"
        f"2. Determine 'genre': 'anime_cartoon' (animated, powers, action, comedy, Roblox/manga) or 'serious_drama' (live action, serious story, documentary).\n"
        f"3. Translate each segment so it fits comfortably within 'seconds' when spoken naturally.\n"
        f"4. For each segment, assign a consistent studio voice from: "
        f"Puck (young dynamic male), Charon (deep/villain/serious male), Fenrir (energetic hero male), Kore (clear female), Aoede (calm/warm female), "
        f"and a short acting direction in {lang_name} matching 'genre'.\n"
        f"Requested mode hint: {dub_mode}.\n"
        f"Return ONLY JSON: "
        f"{{\"content_type\":\"storytelling|series\",\"genre\":\"anime_cartoon|serious_drama\","
        f"\"segments\":[{{\"i\":0,\"text\":\"...\",\"voice\":\"Puck\",\"tone\":\"...\",\"gender\":\"M|F\"}}]}}\n\n"
        f"Segments:\n{json.dumps(payload_segs, ensure_ascii=False)}"
    )

    raw_text = ""
    if openrouter_api_key:
        try:
            r = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {openrouter_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "google/gemini-2.5-flash",
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                    "temperature": 0.4,
                },
                timeout=35,
            )
            r.raise_for_status()
            raw_text = r.json()["choices"][0]["message"]["content"]
        except Exception:
            if not api_key:
                raise

    if not raw_text and api_key:
        r = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent",
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            json={
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.4},
            },
            timeout=35,
        )
        r.raise_for_status()
        raw_text = r.json()["candidates"][0]["content"]["parts"][0]["text"]

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    parsed = json.loads(cleaned)

    result_segs = [
        {"text": s["text"], "voice": "Puck", "tone": "naturel et dynamique", "gender": "M"}
        for s in segments
    ]
    for item in parsed.get("segments", []):
        idx = item.get("i")
        if isinstance(idx, int) and 0 <= idx < len(result_segs):
            result_segs[idx] = {
                "text": str(item.get("text") or result_segs[idx]["text"]).strip(),
                "voice": str(item.get("voice") or "Puck"),
                "tone": str(item.get("tone") or "naturel et dynamique"),
                "gender": str(item.get("gender") or "M"),
            }
    return {
        "content_type": parsed.get("content_type", "storytelling"),
        "genre": parsed.get("genre", "anime_cartoon"),
        "segments": result_segs,
    }


def _synth_gemini_tts(
    text: str,
    voice: str,
    tone: str,
    target_lang: str,
    out_wav: Path,
    api_key: str | None = None,
    openrouter_api_key: str | None = None,
) -> None:
    lang_map = {"fr": "français", "en": "anglais", "es": "espagnol", "pt": "portugais", "ar": "arabe"}
    lang_label = lang_map.get(target_lang, target_lang)
    prompt = f"Parle en {lang_label} natif ({tone}) : {text}"

    if openrouter_api_key:
        try:
            r = requests.post(
                "https://openrouter.ai/api/v1/audio/speech",
                headers={
                    "Authorization": f"Bearer {openrouter_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "google/gemini-3.1-flash-tts-preview",
                    "input": prompt,
                    "voice": voice,
                    "response_format": "wav",
                },
                timeout=45,
            )
            r.raise_for_status()
            out_wav.write_bytes(r.content)
            return
        except Exception:
            if not api_key:
                raise

    if not api_key:
        raise RuntimeError("Aucune clé Gemini / OpenRouter disponible pour TTS.")

    r = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-tts:generateContent",
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        json={
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
            },
        },
        timeout=45,
    )
    r.raise_for_status()
    pcm = base64.b64decode(r.json()["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm)


async def _synth_edge_tts(text: str, target_lang: str, gender: str, out_mp3: Path) -> None:
    voice_map = {
        "fr": ("fr-FR-VivienneMultilingualNeural" if gender == "F" else "fr-FR-RemyMultilingualNeural"),
        "en": ("en-US-AvaMultilingualNeural" if gender == "F" else "en-US-AndrewMultilingualNeural"),
        "es": ("es-ES-XimenaNeural" if gender == "F" else "es-ES-AlvaroNeural"),
        "pt": ("pt-BR-FranciscaNeural" if gender == "F" else "pt-BR-AntonioNeural"),
        "ar": ("ar-SA-ZariyahNeural" if gender == "F" else "ar-SA-HamedNeural"),
    }
    voice = voice_map.get(target_lang, "fr-FR-RemyMultilingualNeural")
    comm = edge_tts.Communicate(text, voice, rate="+6%")
    await comm.save(str(out_mp3))


def _run_edge_tts_sync(text: str, target_lang: str, gender: str, out_mp3: Path) -> None:
    err: list[Exception] = []

    def _runner() -> None:
        try:
            asyncio.run(_synth_edge_tts(text, target_lang, gender, out_mp3))
        except Exception as e:
            err.append(e)

    t = threading.Thread(target=_runner)
    t.start()
    t.join()
    if err:
        raise err[0]


def _fit_wav_to_slot(in_audio: Path, out_wav: Path, max_dur_sec: float, target_sr: int) -> np.ndarray:
    probe_wav = in_audio.with_suffix(".probe.wav")
    _run_cmd([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(in_audio), "-ar", str(target_sr), "-ac", "1", str(probe_wav),
    ])
    wav, sr = ta.load(str(probe_wav))
    dur = wav.shape[1] / float(sr)

    if dur > max_dur_sec and max_dur_sec > 0.35:
        ratio = min(1.38, dur / max_dur_sec)
        _run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(probe_wav),
            "-af", f"atempo={ratio:.3f},aresample={target_sr}",
            "-ac", "1", str(out_wav),
        ])
        fitted, _ = ta.load(str(out_wav))
    else:
        fitted = wav

    arr = fitted[0].numpy().astype(np.float32)
    max_samples = int(max_dur_sec * target_sr)
    return arr[:max_samples] if len(arr) > max_samples > 0 else arr


def handler(job: dict) -> dict:
    t0 = time.time()
    timings: dict[str, float] = {}
    inp = job.get("input", {})

    video_url = inp.get("video_url")
    video_b64 = inp.get("video_base64")
    upload_url = inp.get("upload_url")
    target_lang = str(inp.get("target_lang", "fr")).lower()
    dub_mode = str(inp.get("dub_mode", "auto")).lower()  # auto | storytelling | series
    gemini_api_key = inp.get("gemini_api_key")
    openrouter_api_key = inp.get("openrouter_api_key")
    has_ai_key = bool(openrouter_api_key or gemini_api_key)
    max_seconds = int(inp.get("max_seconds", 180))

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

        clip_vid = work / "clip.mp4"
        audio_wav = work / "audio.wav"
        _run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(in_vid), "-t", str(max_seconds), "-c", "copy", str(clip_vid),
        ])
        _run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(clip_vid), "-vn", "-ac", "2", "-ar", "44100", str(audio_wav),
        ])

        # 1. Séparation Voix / Musique-Bruitages via Demucs
        t_sep = time.time()
        sep_dir = work / "demucs"
        _run_cmd([
            "python", "-m", "demucs", "--two-stems=vocals",
            "-n", "htdemucs", "-d", DEVICE, "-o", str(sep_dir), str(audio_wav),
        ])
        stem_dir = sep_dir / "htdemucs" / "audio"
        vocals_wav = stem_dir / "vocals.wav"
        bg_wav = stem_dir / "no_vocals.wav"
        timings["demucs_s"] = round(time.time() - t_sep, 2)

        # 2. Transcription + estimation pitch par réplique
        t_asr = time.time()
        raw_segs, info = WHISPER_MODEL.transcribe(str(vocals_wav), vad_filter=True, word_timestamps=False)
        segments = [
            {
                "start": float(s.start),
                "end": float(s.end),
                "text": s.text.strip(),
                "pitch_hz": _estimate_pitch_hz(vocals_wav, float(s.start), float(s.end)),
            }
            for s in raw_segs
            if s.text.strip()
        ]
        timings["whisper_s"] = round(time.time() - t_asr, 2)
        if not segments:
            return {"error": "Aucune parole détectée dans cette vidéo."}

        ref_voice = _pick_best_voice_reference(vocals_wav, segments, work / "ref_voice.wav")

        # 3. Traduction & direction artistique via Gemini (OpenRouter en priorité)
        t_tr = time.time()
        if has_ai_key:
            directed = _analyze_and_translate_gemini(
                segments, target_lang, dub_mode, gemini_api_key, openrouter_api_key
            )
        else:
            directed = {
                "content_type": "storytelling",
                "genre": "anime_cartoon",
                "segments": [{"text": s["text"], "voice": "Puck", "tone": "naturel", "gender": "M"} for s in segments],
            }
        timings["translate_s"] = round(time.time() - t_tr, 2)

        # Routage hybride : Storytelling solo -> Chatterbox | Séries/Dialogues -> Gemini TTS (fallback Edge-TTS)
        use_gemini_tts = False
        if dub_mode == "series":
            use_gemini_tts = has_ai_key
        elif dub_mode == "auto":
            use_gemini_tts = has_ai_key and directed["content_type"] == "series"

        # 4. Synthèse vocale + calage exact timeline
        t_tts = time.time()
        bg_tensor, bg_sr = ta.load(str(bg_wav))
        bg_mono = (bg_tensor.mean(dim=0) if bg_tensor.shape[0] > 1 else bg_tensor[0]).numpy().astype(np.float32)
        dub_track = np.zeros_like(bg_mono, dtype=np.float32)
        total_dur_s = len(bg_mono) / float(bg_sr)
        engine_used = "chatterbox"

        for i, (seg, dseg) in enumerate(zip(segments, directed["segments"])):
            txt = dseg["text"]
            if not txt:
                continue
            start_s = float(seg["start"])
            next_start_s = float(segments[i + 1]["start"]) - 0.06 if i + 1 < len(segments) else total_dur_s
            slot_dur = max(0.4, min(next_start_s - start_s, (float(seg["end"]) - start_s) * 1.25))

            raw_audio = work / f"tts_{i:03d}.wav"
            fit_wav = work / f"fit_{i:03d}.wav"

            if use_gemini_tts and has_ai_key:
                try:
                    _synth_gemini_tts(
                        txt, dseg["voice"], dseg["tone"], target_lang, raw_audio, gemini_api_key, openrouter_api_key
                    )
                    engine_used = "gemini_tts_openrouter" if openrouter_api_key else "gemini_tts"
                except Exception:
                    raw_mp3 = work / f"edge_{i:03d}.mp3"
                    _run_edge_tts_sync(txt, target_lang, dseg["gender"], raw_mp3)
                    raw_audio = raw_mp3
                    engine_used = "edge_tts_fallback"
            else:
                wav_out = CHATTERBOX_MODEL.generate(
                    txt,
                    language_id=target_lang,
                    audio_prompt_path=str(ref_voice),
                )
                ta.save(str(raw_audio), wav_out.cpu(), CHATTERBOX_MODEL.sr)
                engine_used = "chatterbox"

            arr = _fit_wav_to_slot(raw_audio, fit_wav, slot_dur, bg_sr)
            idx0 = int(start_s * bg_sr)
            end_idx = min(len(dub_track), idx0 + len(arr))
            if end_idx > idx0:
                dub_track[idx0:end_idx] += arr[: end_idx - idx0]
        timings["tts_s"] = round(time.time() - t_tts, 2)

        # 5. Mixage musique (-3.5dB) + voix doublée -> MP4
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
        final_bytes = out_mp4.read_bytes()

        if upload_url:
            put_res = requests.put(
                upload_url, data=final_bytes, headers={"Content-Type": "video/mp4"}, timeout=180
            )
            put_res.raise_for_status()
            return {
                "status": "ok",
                "uploaded": True,
                "engine": engine_used,
                "content_type": directed["content_type"],
                "genre": directed["genre"],
                "source_lang": getattr(info, "language", None),
                "target_lang": target_lang,
                "elapsed_sec": elapsed,
                "timings": timings,
            }

        return {
            "status": "ok",
            "engine": engine_used,
            "content_type": directed["content_type"],
            "genre": directed["genre"],
            "source_lang": getattr(info, "language", None),
            "target_lang": target_lang,
            "elapsed_sec": elapsed,
            "timings": timings,
            "video_base64": base64.b64encode(final_bytes).decode("ascii"),
        }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
