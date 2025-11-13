import os
import io
import time
import json
import base64
import re
import random
import string
from typing import Tuple, Optional, List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import requests
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    genai = None

# ---- Spectrogram deps ----
import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np

load_dotenv()
app = Flask(__name__)

# ================== ENV / CONFIG ==================
SUNO_API_KEY = (os.environ.get("SUNO_API_KEY") or "").strip()
SUNO_API_BASE = (os.environ.get("SUNO_API_BASE") or "https://api.sunoapi.org").rstrip("/")
SUNO_MODEL = (os.environ.get("SUNO_MODEL") or "V3_5").strip()
APP_PUBLIC_URL = (os.environ.get("APP_PUBLIC_URL") or "").rstrip("/")

# Gemini API Configuration
GEMINI_API_KEY = (os.environ.get("GEMINI_API_KEY") or "").strip()
if GEMINI_API_KEY and GEMINI_AVAILABLE:
    genai.configure(api_key=GEMINI_API_KEY)

# Models to compare - Focus on V3_5, V4_5PLUS, V5
SUNO_MODELS_RAW = os.environ.get("SUNO_MODELS") or "V3_5,V4_5PLUS,V5"
AVAILABLE_MODELS: List[str] = [
    m.strip()
    for m in SUNO_MODELS_RAW.split(",")
    if m.strip() and m.strip() in ["V3_5", "V4_5PLUS", "V5"]
]

GEN_ENDPOINT = f"{SUNO_API_BASE}/api/v1/generate"
INFO_ENDPOINT = f"{SUNO_API_BASE}/api/v1/generate/record-info"

HEADERS_JSON = {
    "Authorization": f"Bearer {SUNO_API_KEY}",
    "Content-Type": "application/json",
}

REQUEST_TIMEOUT = 60
POLL_INTERVAL = 2.0   # client & server polling (reduced from 3.0 for faster detection)
MAX_POLL_SEC = 900.0  # client-side loop time cap (15 minutes for song generation - increased for complex songs)

if not SUNO_API_KEY:
    print("CRITICAL: SUNO_API_KEY missing in .env")

# In-memory task store (simple dev demo for single-model mode)
TASKS: Dict[str, Dict[str, Any]] = {}  # taskId -> dict(status, style, title, model, audio_url, audio_src, image_url, created_at)

# ================== HELPERS ==================
def create_spectrogram(audio_bytes: bytes) -> Optional[str]:
    """Return data URL (PNG) of mel spectrogram, or None on error."""
    try:
        y, sr = librosa.load(io.BytesIO(audio_bytes), sr=None, res_type='kaiser_fast')
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
        S_db = librosa.power_to_db(S, ref=np.max)

        plt.figure(figsize=(10, 4))
        librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='mel', fmax=8000)
        plt.colorbar(format='%+2.0f dB')
        plt.title('Mel-Spectrogram')
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150)
        plt.close()
        buf.seek(0)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as e:
        print(f"[spectrogram] error: {e}")
        return None


def infer_mime_from_url(u: str) -> str:
    p = (u or "").lower()
    if p.endswith(".wav"):
        return "audio/wav"
    if p.endswith(".flac"):
        return "audio/flac"
    if p.endswith(".aac"):
        return "audio/aac"
    if p.endswith(".ogg"):
        return "audio/ogg"
    return "audio/mpeg"


def fetch_audio_bytes(url: str) -> Tuple[Optional[bytes], str]:
    if not url:
        return None, ""
    try:
        r = requests.get(url, timeout=REQUEST_TIMEOUT)
        if r.status_code == 200 and r.content:
            mime = (r.headers.get("content-type") or "").split(";")[0] or infer_mime_from_url(url)
            if not mime.startswith("audio/"):
                mime = infer_mime_from_url(url)
            return r.content, mime
        print(f"[audio fetch] non-200 or empty: {r.status_code}")
    except Exception as e:
        print(f"[audio fetch] error: {e}")
    return None, ""


def safe_title_from_lyrics(lyrics: str) -> str:
    if not lyrics:
        return "AI Track"
    for line in lyrics.splitlines():
        t = line.strip()
        if t:
            return (t[:40] if len(t) > 40 else t)
    return "AI Track"


def extract_track_from_payload(payload: dict) -> Tuple[Optional[str], Optional[str]]:
    """
    Try to find audio/cover URLs in a callback or info payload.
    Looks inside: data.response.sunoData[0].{audioUrl,streamAudioUrl,imageUrl}
    """
    if not isinstance(payload, dict):
        return None, None
    data = payload.get("data") or payload
    resp = data.get("response") if isinstance(data, dict) else None
    suno_data = (resp or {}).get("sunoData") if isinstance(resp, dict) else None
    if isinstance(suno_data, list) and suno_data:
        tr = suno_data[0]
        audio = tr.get("audioUrl") or tr.get("streamAudioUrl")
        cover = tr.get("imageUrl")
        if audio:
            return audio, cover
    # direct fields fallback
    audio = data.get("audioUrl") if isinstance(data, dict) else None
    cover = data.get("imageUrl") if isinstance(data, dict) else None
    return audio, cover


def ensure_public_base() -> str:
    # Prefer APP_PUBLIC_URL; fallback to request.url_root (may be localhost)
    if APP_PUBLIC_URL:
        return APP_PUBLIC_URL
    return (request.url_root or "").rstrip("/")


def create_suno_task(style: str, lyrics: str, title: str, model: str, callback_url: str) -> str:
    """
    Fire a generate request for a given model.
    Raises RuntimeError on API error; returns taskId on success.
    """
    payload = {
        "prompt": lyrics or style,
        "style": style,
        "title": title,
        "customMode": True,
        "instrumental": False,           # vocals + instruments
        "model": model,                  # e.g. V3_5, V4_5, V5
        "callBackUrl": callback_url,
    }

    print(f"[Suno] POST {GEN_ENDPOINT} (model={model}) ...")
    g = requests.post(GEN_ENDPOINT, headers=HEADERS_JSON, data=json.dumps(payload), timeout=REQUEST_TIMEOUT)

    try:
        gj = g.json()
    except Exception:
        gj = {}

    if g.status_code != 200 or gj.get("code") != 200:
        err = gj.get("msg") or gj.get("error") or (g.text or "Unknown error")
        print(f"[Suno] Generate error {g.status_code} (model={model}): {err[:200]}")
        raise RuntimeError(f"API Error (Status {g.status_code}): {err}")

    task_id = (gj.get("data") or {}).get("taskId")
    if not task_id:
        raise RuntimeError("API returned no taskId")
    return task_id


def poll_suno_audio(task_id: str, timeout_sec: float = MAX_POLL_SEC) -> Tuple[Optional[str], float, Optional[str]]:
    """
    Poll Suno record-info until audio is ready or timeout.
    Returns (audio_remote_url or None, elapsed_seconds, status_message).
    """
    start = time.time()
    audio_remote: Optional[str] = None
    last_status = None
    poll_count = 0

    while time.time() - start < timeout_sec:
        try:
            q = requests.get(
                INFO_ENDPOINT,
                headers={"Authorization": f"Bearer {SUNO_API_KEY}"},
                params={"taskId": task_id},
                timeout=REQUEST_TIMEOUT,
            )
            qj = q.json() if q.headers.get("content-type", "").startswith("application/json") else {}
            
            if q.status_code == 200 and qj.get("code") == 200:
                # Check for audio URL
                audio_remote, _ = extract_track_from_payload(qj)
                if audio_remote:
                    print(f"[poll] task {task_id} completed after {poll_count} polls")
                    break
                
                # Check task status in response
                data = qj.get("data") or qj
                response_data = data.get("response") if isinstance(data, dict) else {}
                suno_data = response_data.get("sunoData") if isinstance(response_data, dict) else []
                
                # Try to get status from the response
                if isinstance(suno_data, list) and suno_data:
                    task_info = suno_data[0] if suno_data else {}
                    status = task_info.get("status") or task_info.get("taskStatus")
                    if status and status != last_status:
                        last_status = status
                        print(f"[poll] task {task_id} status: {status}")
                
            elif q.status_code != 200:
                print(f"[poll] task {task_id} HTTP {q.status_code}: {qj.get('msg', 'Unknown error')}")
        except requests.exceptions.Timeout:
            print(f"[poll] task {task_id} request timeout")
        except Exception as e:
            print(f"[poll] task {task_id} error: {e}")
        
        poll_count += 1
        elapsed = time.time() - start
        
        # Log progress every 20 seconds (since POLL_INTERVAL is now 2.0, 10 polls = 20 seconds)
        if poll_count % 10 == 0:
            print(f"[poll] task {task_id} still polling... ({elapsed:.1f}s elapsed, {poll_count} checks)")
        
        # Use shorter sleep for faster detection
        time.sleep(POLL_INTERVAL)

    elapsed = time.time() - start
    status_msg = f"Completed after {elapsed:.1f}s" if audio_remote else f"Timeout after {elapsed:.1f}s"
    return audio_remote, elapsed, status_msg

# ================== GEMINI LYRICS GENERATION ==================
# List of Gemini models to try in order of preference
GEMINI_MODELS = [
    'gemini-1.5-pro',
    'gemini-1.5-flash',
    'gemini-pro',
    'models/gemini-1.5-pro',
    'models/gemini-1.5-flash',
    'models/gemini-pro'
]

# Cache for available models
_AVAILABLE_GEMINI_MODELS = None

def get_available_gemini_models():
    """Get list of available Gemini models that support generateContent."""
    global _AVAILABLE_GEMINI_MODELS
    
    if _AVAILABLE_GEMINI_MODELS is not None:
        return _AVAILABLE_GEMINI_MODELS
    
    if not GEMINI_API_KEY or not GEMINI_AVAILABLE:
        return []
    
    try:
        available_models = genai.list_models()
        model_list = []
        
        for model in available_models:
            # Check if model supports generateContent
            if hasattr(model, 'supported_generation_methods') and 'generateContent' in model.supported_generation_methods:
                # Get the model name (could be 'models/gemini-pro' or just 'gemini-pro')
                model_name = model.name
                # Remove 'models/' prefix if present for consistency
                if model_name.startswith('models/'):
                    model_name = model_name.replace('models/', '')
                model_list.append(model_name)
        
        _AVAILABLE_GEMINI_MODELS = model_list
        print(f"[Gemini] Found {len(model_list)} available models: {', '.join(model_list)}")
        return model_list
    except Exception as e:
        print(f"[Gemini] Error listing models: {e}")
        _AVAILABLE_GEMINI_MODELS = []
        return []

def get_available_gemini_model():
    """Get the best available Gemini model."""
    available = get_available_gemini_models()
    
    if not available:
        return None
    
    # Preferred order (newest first)
    preferred_order = [
        'gemini-1.5-pro',
        'gemini-1.5-flash',
        'gemini-pro',
        'gemini-1.0-pro'
    ]
    
    # Try to find a preferred model
    for preferred in preferred_order:
        for model in available:
            if preferred in model or model.endswith(preferred):
                print(f"[Gemini] Selected model: {model}")
                return model
    
    # If no preferred found, use first available
    print(f"[Gemini] Using first available model: {available[0]}")
    return available[0]

def generate_lyrics_with_gemini(prompt: str, language: str = "English") -> str:
    """Generate lyrics using Gemini API based on prompt and language."""
    if not GEMINI_API_KEY or not GEMINI_AVAILABLE:
        return ""
    
    # Get list of available models
    available_models = get_available_gemini_models()
    
    if not available_models:
        raise ValueError("No Gemini models available. Please check your API key and ensure you have access to Gemini models.")
    
    language_instruction = {
        "Gujarati": "Generate song lyrics in Gujarati language. Make it poetic and emotional.",
        "Hindi": "Generate song lyrics in Hindi language. Make it poetic and emotional.",
        "English": "Generate song lyrics in English language. Make it poetic and emotional.",
        "Hinglish": "Generate song lyrics in Hinglish (mix of Hindi and English). Make it poetic and emotional."
    }.get(language, "Generate song lyrics in English.")
    
    full_prompt = f"{language_instruction}\n\nPrompt: {prompt}\n\nGenerate complete song lyrics with verses and chorus. Format it properly with [Verse 1], [Chorus], etc."
    
    last_error = None
    for model_name in available_models:
        try:
            # Use the exact model name as returned by the API
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(full_prompt)
            lyrics = response.text.strip()
            
            if lyrics and len(lyrics) > 20:
                print(f"[Gemini] Successfully generated lyrics using model: {model_name}")
                return lyrics
            else:
                raise ValueError("Empty or too short response from Gemini API")
        except Exception as e:
            last_error = e
            print(f"[Gemini] Model {model_name} failed: {e}, trying next model...")
            continue
    
    # If all models failed
    error_msg = f"All available Gemini models failed. Last error: {last_error}. Available models were: {', '.join(available_models)}"
    raise ValueError(error_msg)

def extract_lyrics_from_url(url: str, language: str = "English") -> str:
    """Extract lyrics from a song URL using Gemini API."""
    if not GEMINI_API_KEY or not GEMINI_AVAILABLE:
        raise ValueError("Gemini API not available")
    
    # Get list of available models
    available_models = get_available_gemini_models()
    
    if not available_models:
        raise ValueError("No Gemini models available. Please check your API key and ensure you have access to Gemini models.")
    
    language_instruction = {
        "Gujarati": "Generate song lyrics in Gujarati language based on this song URL. Make it poetic and emotional.",
        "Hindi": "Generate song lyrics in Hindi language based on this song URL. Make it poetic and emotional.",
        "English": "Generate song lyrics in English language based on this song URL. Make it poetic and emotional.",
        "Hinglish": "Generate song lyrics in Hinglish (mix of Hindi and English) based on this song URL. Make it poetic and emotional."
    }.get(language, "Generate song lyrics in English.")
    
    prompt = f"""{language_instruction}

Song URL: {url}

Please generate complete song lyrics inspired by this song. The lyrics should:
- Be formatted with [Verse 1], [Verse 2], [Chorus], etc.
- Be creative and emotional
- Match the style that might be associated with this URL
- Be complete with multiple verses and a chorus

Generate the lyrics now:"""
    
    last_error = None
    for model_name in available_models:
        try:
            # Use the exact model name as returned by the API
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(prompt)
            lyrics = response.text.strip()
            
            if not lyrics:
                raise ValueError("Empty response from Gemini API")
            
            if len(lyrics) < 50:
                raise ValueError("Generated lyrics are too short")
            
            print(f"[Gemini] Successfully generated lyrics from URL using model: {model_name}")
            return lyrics
        except Exception as e:
            last_error = e
            print(f"[Gemini] Model {model_name} failed: {e}, trying next model...")
            continue
    
    # If all models failed
    error_msg = f"All available Gemini models failed. Last error: {last_error}. Available models were: {', '.join(available_models)}"
    raise ValueError(error_msg)

def calculate_model_score(model_result: Dict[str, Any]) -> Dict[str, Any]:
    """Calculate evaluation score for a model based on various factors."""
    score = 0
    factors = {}
    
    # Speed score (0-40 points) - faster is better
    if model_result.get("status") == "ready" and isinstance(model_result.get("duration_sec"), (int, float)):
        duration = model_result["duration_sec"]
        if duration < 30:
            speed_score = 40
        elif duration < 60:
            speed_score = 35
        elif duration < 90:
            speed_score = 30
        elif duration < 120:
            speed_score = 25
        else:
            speed_score = 20
        score += speed_score
        factors["speed"] = speed_score
    else:
        factors["speed"] = 0
    
    # Success score (0-30 points)
    if model_result.get("status") == "ready":
        success_score = 30
        factors["success"] = 30
    elif model_result.get("status") == "timeout":
        success_score = 10
        factors["success"] = 10
    else:
        success_score = 0
        factors["success"] = 0
    score += success_score
    
    # Audio quality proxy (0-30 points) - if audio exists, assume good quality
    if model_result.get("audio_src"):
        quality_score = 30
        factors["quality"] = 30
    else:
        quality_score = 0
        factors["quality"] = 0
    score += quality_score
    
    model_result["score"] = score
    model_result["score_breakdown"] = factors
    return model_result

# ================== USER MANAGEMENT ==================
# In-memory user store (in production, use a database)
USERS: Dict[str, Dict[str, Any]] = {}  # email -> {firstname, lastname, email, password_hash, created_at}
OTP_STORE: Dict[str, Dict[str, Any]] = {}  # email -> {otp, expires_at}
SONG_HISTORY: List[Dict[str, Any]] = []  # List of {email, taskId, style, lyrics, model, audio_src, created_at}

def generate_otp() -> str:
    """Generate a 6-digit OTP."""
    return ''.join(random.choices(string.digits, k=6))

def send_otp_email(email: str, otp: str) -> bool:
    """Simulate sending OTP email. In production, use actual email service."""
    print(f"[OTP] Sending OTP {otp} to {email}")
    # In production, integrate with email service (SendGrid, AWS SES, etc.)
    return True

@app.route("/api/send-otp", methods=["POST"])
def send_otp():
    """Send OTP to email for signup or login."""
    body = request.get_json(force=True, silent=True) or {}
    email = (body.get("email") or "").strip().lower()
    
    if not email or "@" not in email:
        return jsonify({"error": "Valid email is required"}), 400
    
    otp = generate_otp()
    expires_at = datetime.now() + timedelta(minutes=10)
    
    OTP_STORE[email] = {
        "otp": otp,
        "expires_at": expires_at.isoformat()
    }
    
    # Send OTP (simulated)
    send_otp_email(email, otp)
    
    return jsonify({
        "success": True,
        "message": f"OTP sent to {email}",
        "expires_in": 600  # 10 minutes
    })

@app.route("/api/verify-signup", methods=["POST"])
def verify_signup():
    """Verify OTP and create user account."""
    body = request.get_json(force=True, silent=True) or {}
    firstname = (body.get("firstname") or "").strip()
    lastname = (body.get("lastname") or "").strip()
    email = (body.get("email") or "").strip().lower()
    otp = (body.get("otp") or "").strip()
    
    if not all([firstname, lastname, email, otp]):
        return jsonify({"error": "All fields are required"}), 400
    
    if email in USERS:
        return jsonify({"error": "Email already registered"}), 400
    
    # Verify OTP
    stored_otp = OTP_STORE.get(email)
    if not stored_otp:
        return jsonify({"error": "OTP not found. Please request a new OTP."}), 400
    
    if datetime.now() > datetime.fromisoformat(stored_otp["expires_at"]):
        del OTP_STORE[email]
        return jsonify({"error": "OTP expired. Please request a new OTP."}), 400
    
    if stored_otp["otp"] != otp:
        return jsonify({"error": "Invalid OTP"}), 400
    
    # Create user
    USERS[email] = {
        "firstname": firstname,
        "lastname": lastname,
        "email": email,
        "created_at": datetime.now().isoformat()
    }
    
    # Clear OTP
    del OTP_STORE[email]
    
    return jsonify({
        "success": True,
        "message": "Account created successfully",
        "user": {
            "firstname": firstname,
            "lastname": lastname,
            "email": email
        }
    })

@app.route("/api/verify-login", methods=["POST"])
def verify_login():
    """Verify OTP for login."""
    body = request.get_json(force=True, silent=True) or {}
    email = (body.get("email") or "").strip().lower()
    otp = (body.get("otp") or "").strip()
    
    if not email or not otp:
        return jsonify({"error": "Email and OTP are required"}), 400
    
    if email not in USERS:
        return jsonify({"error": "Email not registered. Please sign up first."}), 400
    
    # Verify OTP
    stored_otp = OTP_STORE.get(email)
    if not stored_otp:
        return jsonify({"error": "OTP not found. Please request a new OTP."}), 400
    
    if datetime.now() > datetime.fromisoformat(stored_otp["expires_at"]):
        del OTP_STORE[email]
        return jsonify({"error": "OTP expired. Please request a new OTP."}), 400
    
    if stored_otp["otp"] != otp:
        return jsonify({"error": "Invalid OTP"}), 400
    
    # Clear OTP
    del OTP_STORE[email]
    
    user = USERS[email]
    return jsonify({
        "success": True,
        "message": "Login successful",
        "user": {
            "firstname": user["firstname"],
            "lastname": user["lastname"],
            "email": email
        }
    })

@app.route("/api/song-history", methods=["GET"])
def get_song_history():
    """Get song history for logged-in user."""
    email = request.args.get("email", "").strip().lower()
    
    if not email:
        return jsonify({"error": "Email is required"}), 400
    
    user_songs = [s for s in SONG_HISTORY if s.get("email") == email]
    user_songs.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    
    return jsonify({
        "success": True,
        "songs": user_songs,
        "count": len(user_songs)
    })

@app.route("/api/save-song", methods=["POST"])
def save_song():
    """Save generated song to user's history."""
    body = request.get_json(force=True, silent=True) or {}
    email = (body.get("email") or "").strip().lower()
    
    if not email:
        return jsonify({"error": "Email is required"}), 400
    
    song_data = {
        "email": email,
        "taskId": body.get("taskId"),
        "style": body.get("style"),
        "lyrics": body.get("lyrics"),
        "model": body.get("model"),
        "audio_src": body.get("audio_src"),
        "audio_url": body.get("audio_url"),
        "title": body.get("title"),
        "created_at": datetime.now().isoformat()
    }
    
    SONG_HISTORY.append(song_data)
    
    return jsonify({
        "success": True,
        "message": "Song saved to history"
    })

# ================== ROUTES ==================
@app.route("/")
def index():
    return render_template("dashboard.html")

@app.route("/home")
def home():
    return render_template("index.html", model_id=SUNO_MODEL, available_models=AVAILABLE_MODELS)

@app.route("/album")
def album():
    return render_template("album.html", available_models=AVAILABLE_MODELS)

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/generate", methods=["POST"])
def generate_song():
    """
    Dual-mode endpoint:
      - Normal mode: single model (SUNO_MODEL), using callback + /result polling.
      - Compare mode: generate for all AVAILABLE_MODELS synchronously and return timings + URLs.
    """
    if not SUNO_API_KEY:
        return jsonify({"error": "Server missing SUNO_API_KEY"}), 500

    body = request.get_json(force=True, silent=True) or {}
    style = (body.get("style") or "").strip()
    lyrics = (body.get("lyrics") or "").strip()
    compare = bool(body.get("compare"))

    if not style:
        return jsonify({"error": "Style is required"}), 400

    title = safe_title_from_lyrics(lyrics) if lyrics else "AI Track"
    callback_url = ensure_public_base() + "/suno/callback"  # required by provider

    # ====== COMPARE MODE (multi-model benchmark) ======
    if compare:
        results: List[Dict[str, Any]] = []
        
        def generate_single_model(model: str) -> Dict[str, Any]:
            """Generate song for a single model - runs in parallel thread."""
            start = time.time()
            task_id = None
            audio_remote = None
            status = "error"
            error_msg = None
            status_message = None

            try:
                print(f"[Compare] Starting generation for model: {model}")
                task_id = create_suno_task(style, lyrics, title, model, callback_url)
                print(f"[Compare] Task created for {model}: {task_id}")
                
                audio_remote, _poll_elapsed, status_message = poll_suno_audio(task_id, timeout_sec=MAX_POLL_SEC)
                
                if audio_remote:
                    status = "ready"
                    print(f"[Compare] {model} completed successfully in {_poll_elapsed:.1f}s")
                else:
                    status = "timeout"
                    error_msg = f"Timeout waiting for audio after {_poll_elapsed:.1f} seconds. Song generation may still be in progress."
                    print(f"[Compare] {model} timed out after {_poll_elapsed:.1f}s")
            except Exception as e:
                error_msg = str(e)
                status = "error"
                print(f"[Compare] {model} error: {e}")

            total_elapsed = time.time() - start
            return {
                "model": model,
                "status": status,
                "duration_sec": round(total_elapsed, 2),
                "taskId": task_id,
                "audio_src": audio_remote,
                "error": error_msg,
                "status_message": status_message,
            }
        
        # Generate all models in parallel using ThreadPoolExecutor
        print(f"[Compare] Starting parallel generation for {len(AVAILABLE_MODELS)} models...")
        overall_start = time.time()
        
        with ThreadPoolExecutor(max_workers=len(AVAILABLE_MODELS)) as executor:
            # Submit all tasks at once
            future_to_model = {
                executor.submit(generate_single_model, model): model 
                for model in AVAILABLE_MODELS
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_model):
                model = future_to_model[future]
                try:
                    result = future.result()
                    results.append(result)
                    print(f"[Compare] {model} finished, total results: {len(results)}/{len(AVAILABLE_MODELS)}")
                except Exception as e:
                    print(f"[Compare] {model} generated an exception: {e}")
                    results.append({
                        "model": model,
                        "status": "error",
                        "duration_sec": 0,
                        "taskId": None,
                        "audio_src": None,
                        "error": str(e),
                        "status_message": None,
                    })
        
        overall_elapsed = time.time() - overall_start
        print(f"[Compare] All models completed in {overall_elapsed:.1f}s (parallel execution)")
        
        # Sort results to maintain model order
        model_order = {model: idx for idx, model in enumerate(AVAILABLE_MODELS)}
        results.sort(key=lambda x: model_order.get(x["model"], 999))

        # Calculate scores for each model
        scored_results = [calculate_model_score(r) for r in results]
        
        # Build simple summary for user understanding
        ready_models = [r for r in scored_results if r["status"] == "ready" and isinstance(r.get("duration_sec"), (int, float))]
        if ready_models:
            fastest = min(ready_models, key=lambda r: r["duration_sec"])
            best_scored = max(ready_models, key=lambda r: r.get("score", 0))
            summary = {
                "fastest_model": fastest["model"],
                "fastest_duration_sec": fastest["duration_sec"],
                "best_model": best_scored["model"],
                "best_score": best_scored.get("score", 0),
                "ready_models": [r["model"] for r in ready_models],
                "error_models": [r["model"] for r in scored_results if r["status"] != "ready"],
                "explanation": "Fastest model is based on total generation time. Best model is based on combined score (speed + success + quality)."
            }
        else:
            summary = {
                "message": "No model produced audio. Check API key, credits or provider status.",
                "explanation": "If all models fail, there may be a rate limit or credit issue."
            }

        return jsonify({
            "compare": True,
            "style": style,
            "lyrics": lyrics,
            "models": scored_results,
            "summary": summary,
        })

    # ====== NORMAL MODE (single model, original flow) ======
    try:
        task_id = create_suno_task(style, lyrics, title, SUNO_MODEL, callback_url)

        # Initialize task cache
        TASKS[task_id] = {
            "status": "pending",
            "style": style,
            "title": title,
            "model": SUNO_MODEL,
            "audio_url": None,   # data: URL (if we manage to download)
            "audio_src": None,   # remote URL (stream)
            "image_url": None,
            "created_at": time.time(),
        }

        # Try an immediate info check (in case FIRST_SUCCESS arrives super fast)
        try:
            q = requests.get(
                INFO_ENDPOINT,
                headers={"Authorization": f"Bearer {SUNO_API_KEY}"},
                params={"taskId": task_id},
                timeout=REQUEST_TIMEOUT,
            )
            qj = q.json() if q.headers.get("content-type", "").startswith("application/json") else {}
            if q.status_code == 200 and qj.get("code") == 200:
                audio_remote, cover_remote = extract_track_from_payload(qj)
                if audio_remote:
                    # Prefetch audio to build data URL + spectrogram
                    audio_bytes, mime = fetch_audio_bytes(audio_remote)
                    if audio_bytes:
                        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                        TASKS[task_id]["audio_url"] = f"data:{mime};base64,{audio_b64}"
                        TASKS[task_id]["image_url"] = create_spectrogram(audio_bytes)
                        TASKS[task_id]["status"] = "ready"
                    else:
                        TASKS[task_id]["audio_src"] = audio_remote
                        TASKS[task_id]["image_url"] = None
                        TASKS[task_id]["status"] = "ready"
        except Exception as _:
            pass

        # Return taskId for client-side poll loop (UI unchanged otherwise)
        return jsonify({
            "message": "Task created",
            "taskId": task_id,
            "style": style,
            "model": SUNO_MODEL,
            "callbackUrl": callback_url
        })

    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"Network error: {str(e)}"}), 500
    except RuntimeError as e:
        # errors from create_suno_task
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        print(f"[server] unknown error: {e}")
        return jsonify({"error": f"An unknown error occurred: {str(e)}"}), 500


@app.route("/suno/callback", methods=["POST"])
def suno_callback():
    """
    Provider hits this URL with result JSON.
    We store the first track's URLs, and optionally prefetch bytes to build a data URL + spectrogram.
    Used only for single-model mode. Compare mode polls directly instead.
    """
    try:
        payload = request.get_json(force=True, silent=True) or {}
        task_id = None

        # taskId could be at root or inside data{}
        if isinstance(payload, dict):
            task_id = payload.get("taskId") or (payload.get("data") or {}).get("taskId")

        audio_remote, cover_remote = extract_track_from_payload(payload)

        if task_id:
            task = TASKS.setdefault(task_id, {
                "status": "pending",
                "style": "",
                "title": "",
                "model": SUNO_MODEL,
                "audio_url": None,
                "audio_src": None,
                "image_url": None,
                "created_at": time.time(),
            })

            if audio_remote:
                # Try to make a data: URL + spectrogram
                audio_bytes, mime = fetch_audio_bytes(audio_remote)
                if audio_bytes:
                    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                    task["audio_url"] = f"data:{mime};base64,{audio_b64}"
                    task["audio_src"] = audio_remote
                    task["image_url"] = create_spectrogram(audio_bytes)
                else:
                    task["audio_src"] = audio_remote
                task["status"] = "ready"
            else:
                # If callback arrived without audio yet, keep pending
                task["status"] = task.get("status", "pending")

        # Provider expects 200
        return "", 200
    except Exception as e:
        print("[callback] error:", e)
        return "", 200


@app.route("/result", methods=["GET"])
def result():
    """
    Client polls this endpoint with ?taskId=... until ready.
    Also acts as a fallback poller: if still pending, we query Suno record-info here.
    Single-model mode only.
    """
    task_id = request.args.get("taskId", "").strip()
    if not task_id:
        return jsonify({"error": "Missing taskId"}), 400

    task = TASKS.get(task_id)
    if not task:
        # Unknown task; try one info call before giving up
        try:
            q = requests.get(
                INFO_ENDPOINT,
                headers={"Authorization": f"Bearer {SUNO_API_KEY}"},
                params={"taskId": task_id},
                timeout=REQUEST_TIMEOUT,
            )
            qj = q.json() if q.headers.get("content-type", "").startswith("application/json") else {}
            audio_remote, cover_remote = extract_track_from_payload(qj)
            if audio_remote:
                audio_bytes, mime = fetch_audio_bytes(audio_remote)
                audio_url = None
                image_url = None
                if audio_bytes:
                    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                    audio_url = f"data:{mime};base64,{audio_b64}"
                    image_url = create_spectrogram(audio_bytes)
                return jsonify({
                    "status": "ready",
                    "audio_url": audio_url,
                    "audio_src": audio_remote if not audio_url else None,
                    "image_url": image_url
                })
        except Exception:
            pass
        return jsonify({"status": "unknown"}), 404

    # If still pending, try a just-in-time info call
    if task["status"] != "ready":
        try:
            q = requests.get(
                INFO_ENDPOINT,
                headers={"Authorization": f"Bearer {SUNO_API_KEY}"},
                params={"taskId": task_id},
                timeout=REQUEST_TIMEOUT,
            )
            qj = q.json() if q.headers.get("content-type", "").startswith("application/json") else {}
            if q.status_code == 200 and qj.get("code") == 200:
                audio_remote, _ = extract_track_from_payload(qj)
                if audio_remote:
                    audio_bytes, mime = fetch_audio_bytes(audio_remote)
                    if audio_bytes:
                        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
                        task["audio_url"] = f"data:{mime};base64,{audio_b64}"
                        task["image_url"] = create_spectrogram(audio_bytes)
                        task["status"] = "ready"
                    else:
                        task["audio_src"] = audio_remote
                        task["status"] = "ready"
        except Exception:
            pass

    if task["status"] == "ready":
        return jsonify({
            "status": "ready",
            "audio_url": task.get("audio_url"),
            "audio_src": task.get("audio_src"),
            "image_url": task.get("image_url"),
            "style": task.get("style"),
            "model": task.get("model"),
            "title": task.get("title"),
        })

    # still pending
    return jsonify({"status": "pending"})

@app.route("/generate-lyrics", methods=["POST"])
def generate_lyrics():
    """Generate lyrics using Gemini API based on prompt or URL."""
    if not GEMINI_API_KEY or not GEMINI_AVAILABLE:
        return jsonify({"error": "GEMINI_API_KEY not configured or google-generativeai package not installed"}), 500
    
    body = request.get_json(force=True, silent=True) or {}
    prompt = (body.get("prompt") or "").strip()
    url = (body.get("url") or "").strip()
    language = (body.get("language") or "English").strip()
    
    if not prompt and not url:
        return jsonify({"error": "Either prompt or URL is required"}), 400
    
    try:
        if url:
            if not url.startswith(("http://", "https://")):
                return jsonify({"error": "Invalid URL format. Please provide a valid HTTP/HTTPS URL."}), 400
            lyrics = extract_lyrics_from_url(url, language)
        else:
            if not prompt:
                return jsonify({"error": "Please provide either a prompt or URL"}), 400
            lyrics = generate_lyrics_with_gemini(prompt, language)
        
        if not lyrics or len(lyrics.strip()) < 20:
            return jsonify({"error": "Failed to generate lyrics or lyrics too short"}), 500
        
        return jsonify({
            "success": True,
            "lyrics": lyrics,
            "language": language
        })
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        print(f"[generate-lyrics] Error: {e}")
        return jsonify({"error": f"Error generating lyrics: {str(e)}"}), 500

@app.route("/playlist", methods=["GET", "POST"])
def playlist():
    """Manage playlists - GET returns list, POST creates/updates."""
    from playlist_manager import get_playlists, add_to_playlist, create_playlist
    
    if request.method == "GET":
        playlists = get_playlists()
        return jsonify({"playlists": playlists})
    
    # POST - add song to playlist or create playlist
    body = request.get_json(force=True, silent=True) or {}
    action = body.get("action", "add")  # "add" or "create"
    
    if action == "create":
        name = body.get("name", "").strip()
        if not name:
            return jsonify({"error": "Playlist name required"}), 400
        playlist_id = create_playlist(name)
        return jsonify({"success": True, "playlist_id": playlist_id})
    
    # Add song to playlist
    playlist_id = body.get("playlist_id", "").strip()
    song_data = body.get("song", {})
    if not playlist_id or not song_data:
        return jsonify({"error": "playlist_id and song data required"}), 400
    
    add_to_playlist(playlist_id, song_data)
    return jsonify({"success": True})


if __name__ == "__main__":
    # If you expose this to the internet (ngrok, etc.), set APP_PUBLIC_URL in .env
    app.run(debug=True)
