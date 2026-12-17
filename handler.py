"""
GomClip — Worker Doublage IA Hybride (RunPod Serverless) - v3.2 Voix Verrouillées par Personnage
- Reset PTS strict (-avoid_negative_ts make_zero) pour 0 décalage vidéo/audio
- Calage sur l'onde vocale réelle (vocals.wav) + trim silence agressif (-26 dB) -> jamais en avance
- Empreinte vocale MFCC + Pitch : chaque personnage (SPK_1, SPK_2...) garde sa voix fixe sur toute la vidéo
- Ducking 100 % sur no_vocals.wav : bruits/musiques préservés, 0 fuite de voix d'origine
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
print(f"[GomClip Dub Hybride v3.2] Prêt | device={DEVICE} | sr={CHATTERBOX_MODEL.sr}", flush=True)


def _run_cmd(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Commande échouée ({cmd[0]}): {res.stderr[-500:]}")


def _snap_to_vocal_onset(
    vocals_mono: np.ndarray, sr: int, start_s: float, end_s: float
) -> tuple[float, float]:
    """Cale start_s et end_s sur la vraie présence vocale dans vocals.wav (évite les voix en avance)."""
    i0 = max(0, int(start_s * sr))
    i1 = min(len(vocals_mono), int(end_s * sr))
    if i1 - i0 < int(0.12 * sr):
        return start_s, end_s

    seg = np.abs(vocals_mono[i0:i1])
    peak = float(np.max(seg))
    if peak < 0.01:
        return start_s, end_s

    win = max(1, int(0.025 * sr))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    env = np.convolve(seg, kernel, mode="same")
    thresh = max(peak * 0.09, 0.012)
    active = np.where(env >= thresh)[0]
    if len(active) == 0:
        return start_s, end_s

    new_start = start_s + (float(active[0]) / float(sr))
    new_end = start_s + (float(active[-1]) / float(sr))
    new_start = min(new_start, max(start_s, end_s - 0.25))
    new_end = max(new_end, new_start + 0.25)
    return new_start, new_end


def _estimate_pitch_hz(vocals_wav: Path, start_s: float, end_s: float) -> int:
    """Estime la fréquence fondamentale médiane (Hz) sur plusieurs trames voisées (anti-erreur d'octave)."""
    try:
        wav, sr = ta.load(str(vocals_wav))
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        i0 = max(0, int(start_s * sr))
        i1 = min(wav.shape[1], int(end_s * sr))
        seg = wav[0, i0:i1].numpy()
        if len(seg) < int(sr * 0.15):
            return 150

        win_len = int(sr * 0.045)
        hop = int(sr * 0.025)
        min_lag = max(1, int(sr / 330))
        max_lag = min(win_len - 1, int(sr / 75))
        if max_lag <= min_lag:
            return 150

        pitches = []
        rms_global = float(np.sqrt(np.mean(seg ** 2)) + 1e-8)
        for pos in range(0, max(1, len(seg) - win_len), hop):
            frame = seg[pos : pos + win_len]
            if float(np.sqrt(np.mean(frame ** 2))) < rms_global * 0.35:
                continue
            frame = frame - np.mean(frame)
            energy = float(np.sum(frame ** 2))
            if energy < 1e-7:
                continue
            corr = np.correlate(frame, frame, mode="full")[len(frame) - 1 :] / energy
            sub = corr[min_lag:max_lag]
            peak_idx = int(np.argmax(sub))
            peak_val = float(sub[peak_idx])
            if peak_val < 0.45:
                continue
            lag = min_lag + peak_idx
            if lag * 2 < max_lag and corr[lag * 2] > peak_val * 0.88:
                lag = lag * 2
            pitches.append(sr / float(lag))

        if not pitches:
            return 150
        return int(np.median(pitches))
    except Exception:
        return 150


def _assign_speakers(vocals_mono: np.ndarray, sr: int, segments: list[dict]) -> None:
    """Regroupe les répliques par personnage (SPK_1..SPK_5) via timbre MFCC + pitch."""
    try:
        mfcc_tf = ta.transforms.MFCC(
            sample_rate=sr,
            n_mfcc=20,
            melkwargs={"n_fft": 1024, "hop_length": 256, "n_mels": 40},
        )
    except Exception:
        for s in segments:
            s["speaker"] = "SPK_1"
        return

    clusters: list[dict] = []
    last_spk = "SPK_1"

    for s in segments:
        i0 = max(0, int(float(s["start"]) * sr))
        i1 = min(len(vocals_mono), int(float(s["end"]) * sr))
        hz = int(s.get("pitch_hz", 150))

        if i1 - i0 < int(0.15 * sr):
            s["speaker"] = last_spk
            continue

        seg_t = torch.from_numpy(vocals_mono[i0:i1]).unsqueeze(0)
        with torch.no_grad():
            m = mfcc_tf(seg_t)[0, 1:, :].mean(dim=-1).numpy()
        norm = float(np.linalg.norm(m))
        if norm < 1e-6:
            s["speaker"] = last_spk
            continue
        emb = m / norm

        best_c = None
        best_sim = -1.0
        for c in clusters:
            med_hz = float(np.median(c["pitches"]))
            if abs(hz - med_hz) > 55:
                continue
            sim = float(np.dot(emb, c["centroid"]))
            if sim > best_sim:
                best_sim = sim
                best_c = c

        if best_c is not None and (best_sim >= 0.80 or len(clusters) >= 5):
            s["speaker"] = best_c["id"]
            n = best_c["count"]
            updated = (best_c["centroid"] * n + emb) / float(n + 1)
            best_c["centroid"] = updated / (float(np.linalg.norm(updated)) + 1e-8)
            best_c["pitches"].append(hz)
            best_c["count"] = n + 1
        elif len(clusters) < 5:
            spk_id = f"SPK_{len(clusters) + 1}"
            clusters.append({"id": spk_id, "centroid": emb, "pitches": [hz], "count": 1})
            s["speaker"] = spk_id
        else:
            # Fallback au plus proche même si l'écart de pitch est grand
            closest = max(clusters, key=lambda c: float(np.dot(emb, c["centroid"])))
            s["speaker"] = closest["id"]

        last_spk = s["speaker"]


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
    lang_names = {
        "fr": "French",
        "en": "English",
        "es": "Spanish",
        "pt": "Portuguese (Brazil)",
        "ar": "Arabic",
    }
    lang_name = lang_names.get(target_lang, target_lang)

    speaker_pitches: dict[str, list[int]] = {}
    payload_segs = []
    for i, s in enumerate(segments):
        sec = round(float(s["end"]) - float(s["start"]), 2)
        hz = int(s.get("pitch_hz", 150))
        spk = str(s.get("speaker", "SPK_1"))
        speaker_pitches.setdefault(spk, []).append(hz)
        payload_segs.append({
            "i": i,
            "speaker": spk,
            "text": s["text"],
            "seconds": sec,
            "max_words": max(2, int(round(sec * 2.4))),
        })

    speaker_summary = {
        spk: {
            "median_pitch_hz": int(np.median(hzs)),
            "hint": "deep_male" if np.median(hzs) < 150 else ("female_or_child" if np.median(hzs) > 180 else "check_context"),
        }
        for spk, hzs in speaker_pitches.items()
    }

    prompt = (
        f"You are an expert dubbing director translating a viral video into natural spoken {lang_name}.\n"
        f"Rules for STRICT timeline sync and FIXED character voices:\n"
        f"1. 'content_type': 'storytelling' (single narrator) or 'series' (multi-character dialogue, anime/series).\n"
        f"2. 'genre': 'anime_cartoon' or 'serious_drama'.\n"
        f"3. Translate each segment concisely so its spoken length fits within 'seconds' (stay close to 'max_words').\n"
        f"4. FIXED CHARACTER VOICES: Each 'speaker' (SPK_1, SPK_2...) is ONE character! Assign ONE unique studio voice to each speaker in 'speaker_voices' "
        f"using ONLY: Puck (young dynamic male), Charon (deep/serious male), Fenrir (energetic hero male), Kore (clear female), Aoede (calm/warm female). "
        f"Follow 'median_pitch_hz' and dialogue context so male characters get male voices and female characters get female voices.\n"
        f"5. STRICT LANGUAGE: Translate 100% of EVERY segment into {lang_name} ONLY. Never leave any source word untranslated.\n"
        f"Requested mode hint: {dub_mode}.\n"
        f"Speakers summary:\n{json.dumps(speaker_summary, ensure_ascii=False)}\n\n"
        f"Return ONLY JSON:\n"
        f"{{\"content_type\":\"storytelling|series\",\"genre\":\"anime_cartoon|serious_drama\","
        f"\"speaker_voices\":{{\"SPK_1\":{{\"voice\":\"Puck\",\"gender\":\"M\"}}}},"
        f"\"segments\":[{{\"i\":0,\"text\":\"...\",\"tone\":\"...\"}}]}}\n\n"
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
                    "temperature": 0.3,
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
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3},
            },
            timeout=35,
        )
        r.raise_for_status()
        raw_text = r.json()["candidates"][0]["content"]["parts"][0]["text"]

    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    parsed = json.loads(cleaned)

    valid_voices = {"Puck", "Charon", "Fenrir", "Kore", "Aoede"}
    fallback_pool = ["Puck", "Kore", "Charon", "Aoede", "Fenrir"]
    speaker_map: dict[str, tuple[str, str]] = {}
    raw_spk_voices = parsed.get("speaker_voices", {}) or {}
    for idx_spk, spk in enumerate(speaker_pitches.keys()):
        info = raw_spk_voices.get(spk, {}) if isinstance(raw_spk_voices, dict) else {}
        voice = str(info.get("voice") or "")
        if voice not in valid_voices:
            med_hz = float(np.median(speaker_pitches[spk]))
            voice = "Kore" if med_hz > 180 else fallback_pool[idx_spk % len(fallback_pool)]
        gender = "F" if voice in ("Kore", "Aoede") else "M"
        speaker_map[spk] = (voice, gender)

    result_segs = []
    for s in segments:
        v, g = speaker_map.get(str(s.get("speaker", "SPK_1")), ("Puck", "M"))
        result_segs.append({"text": s["text"], "voice": v, "tone": "naturel et dynamique", "gender": g})

    for item in parsed.get("segments", []):
        idx = item.get("i")
        if isinstance(idx, int) and 0 <= idx < len(result_segs):
            spk = str(segments[idx].get("speaker", "SPK_1"))
            v, g = speaker_map.get(spk, ("Puck", "M"))
            result_segs[idx] = {
                "text": str(item.get("text") or result_segs[idx]["text"]).strip(),
                "voice": v,  # Verrouillé strictement par personnage
                "tone": str(item.get("tone") or "naturel et dynamique"),
                "gender": g,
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
    prompt = f"[Speak strictly in {lang_label} only, {tone}, no pause at start] {text}"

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
    comm = edge_tts.Communicate(text, voice, rate="+8%")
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


def _trim_silence(arr: np.ndarray, sr: int, threshold_db: float = -26.0) -> np.ndarray:
    """Supprime agressivement les silences/souffles de début et fin ajoutés par les moteurs TTS."""
    if len(arr) == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-6:
        return arr
    thresh = peak * (10.0 ** (threshold_db / 20.0))
    idx = np.where(np.abs(arr) > thresh)[0]
    if len(idx) == 0:
        return arr
    pad = int(0.01 * sr)
    start = max(0, int(idx[0]) - pad)
    end = min(len(arr), int(idx[-1]) + pad)
    return arr[start:end]


def _fit_wav_to_slot(in_audio: Path, out_wav: Path, target_dur_sec: float, hard_max_sec: float, target_sr: int) -> np.ndarray:
    probe_wav = in_audio.with_suffix(".probe.wav")
    _run_cmd([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(in_audio), "-ar", str(target_sr), "-ac", "1", str(probe_wav),
    ])
    wav, sr = ta.load(str(probe_wav))
    arr = _trim_silence(wav[0].numpy().astype(np.float32), sr)
    dur = len(arr) / float(sr)

    if dur > target_dur_sec and target_dur_sec > 0.35:
        ratio = min(1.95, max(1.0, dur / target_dur_sec))
        trimmed_wav = in_audio.with_suffix(".trim.wav")
        ta.save(str(trimmed_wav), torch.from_numpy(arr).unsqueeze(0), sr)
        _run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(trimmed_wav),
            "-af", f"atempo={ratio:.3f},aresample={target_sr}",
            "-ac", "1", str(out_wav),
        ])
        fitted, _ = ta.load(str(out_wav))
        arr = fitted[0].numpy().astype(np.float32)

    max_samples = int(hard_max_sec * target_sr)
    if max_samples > 0 and len(arr) > max_samples:
        arr = arr[:max_samples].copy()
        fade = min(int(0.025 * target_sr), len(arr))
        arr[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return arr


def handler(job: dict) -> dict:
    t0 = time.time()
    timings: dict[str, float] = {}
    inp = job.get("input", {})

    video_url = inp.get("video_url")
    video_b64 = inp.get("video_base64")
    upload_url = inp.get("upload_url")
    target_lang = str(inp.get("target_lang", "fr")).lower()
    dub_mode = str(inp.get("dub_mode", "auto")).lower()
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
            "-fflags", "+genpts", "-i", str(in_vid),
            "-t", str(max_seconds), "-c", "copy", "-avoid_negative_ts", "make_zero",
            str(clip_vid),
        ])
        _run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(clip_vid), "-vn", "-ac", "2", "-ar", "44100", str(audio_wav),
        ])

        # 1. Séparation Voix / Bruits-Musique via Demucs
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

        vocals_tensor, vocals_sr = ta.load(str(vocals_wav))
        vocals_mono = (
            (vocals_tensor.mean(dim=0) if vocals_tensor.shape[0] > 1 else vocals_tensor[0])
            .numpy()
            .astype(np.float32)
        )

        # 2. Transcription précise au mot près + recalage sur l'onde vocale réelle
        t_asr = time.time()
        raw_segs, info = WHISPER_MODEL.transcribe(
            str(vocals_wav),
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 220, "speech_pad_ms": 20},
            word_timestamps=True,
        )
        segments = []
        for s in raw_segs:
            txt = s.text.strip()
            if not txt:
                continue
            words = getattr(s, "words", None) or []
            raw_start = float(words[0].start) if words else float(s.start)
            raw_end = float(words[-1].end) if words else float(s.end)
            if raw_end <= raw_start:
                raw_end = raw_start + 0.3
            real_start, real_end = _snap_to_vocal_onset(vocals_mono, vocals_sr, raw_start, raw_end)
            segments.append({
                "start": real_start,
                "end": real_end,
                "text": txt,
                "pitch_hz": _estimate_pitch_hz(vocals_wav, real_start, real_end),
            })
        timings["whisper_s"] = round(time.time() - t_asr, 2)
        if not segments:
            return {"error": "Aucune parole détectée dans cette vidéo."}

        # Regroupe les répliques par personnage (SPK_1, SPK_2...) via empreinte MFCC + pitch
        _assign_speakers(vocals_mono, vocals_sr, segments)
        ref_voice = _pick_best_voice_reference(vocals_wav, segments, work / "ref_voice.wav")

        # 3. Traduction & direction artistique avec voix verrouillée par personnage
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

        use_gemini_tts = False
        if dub_mode == "series":
            use_gemini_tts = has_ai_key
        elif dub_mode == "auto":
            use_gemini_tts = has_ai_key and directed["content_type"] == "series"

        # 4. Synthèse vocale + calage exact timeline + masque de ducking dynamique
        t_tts = time.time()
        bg_tensor, bg_sr = ta.load(str(bg_wav))
        bg_mono = (bg_tensor.mean(dim=0) if bg_tensor.shape[0] > 1 else bg_tensor[0]).numpy().astype(np.float32)

        dub_track = np.zeros_like(bg_mono, dtype=np.float32)
        speech_active = np.zeros_like(bg_mono, dtype=np.float32)
        total_dur_s = len(bg_mono) / float(bg_sr)
        engine_used = "chatterbox"

        for i, (seg, dseg) in enumerate(zip(segments, directed["segments"])):
            txt = dseg["text"]
            if not txt:
                continue
            start_s = float(seg["start"])
            end_s = float(seg["end"])
            next_start_s = float(segments[i + 1]["start"]) - 0.03 if i + 1 < len(segments) else total_dur_s
            hard_max = max(0.45, next_start_s - start_s)
            target_dur = max(0.35, min(hard_max, (end_s - start_s) * 0.98))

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

            arr = _fit_wav_to_slot(raw_audio, fit_wav, target_dur, hard_max, bg_sr)
            idx0 = int(start_s * bg_sr)
            end_idx = min(len(dub_track), idx0 + len(arr))
            if end_idx > idx0:
                dub_track[idx0:end_idx] += arr[: end_idx - idx0]
                speech_active[idx0:end_idx] = 1.0
        timings["tts_s"] = round(time.time() - t_tts, 2)

        # 5. Ducking dynamique 100 % sur no_vocals.wav : bruits/musiques intacts, 0 voix d'origine
        fade_samples = max(1, int(0.14 * bg_sr))
        kernel = np.ones(fade_samples, dtype=np.float32) / float(fade_samples)
        smooth_speech = np.clip(np.convolve(speech_active, kernel, mode="same"), 0.0, 1.0)
        bg_gain = 0.92 * (1.0 - smooth_speech) + 0.52 * smooth_speech
        mixed = np.clip(bg_mono * bg_gain + dub_track * 1.05, -0.98, 0.98)

        mixed_wav = work / "dub_mixed.wav"
        ta.save(str(mixed_wav), torch.from_numpy(mixed).unsqueeze(0), bg_sr)

        out_mp4 = work / "dubbed_final.mp4"
        _run_cmd([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-fflags", "+genpts", "-i", str(clip_vid), "-i", str(mixed_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-avoid_negative_ts", "make_zero", "-shortest",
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
