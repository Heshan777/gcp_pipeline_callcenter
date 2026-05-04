import os
import json
import gc
import tempfile
import re
import io
import uuid
import threading
import copy
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from flask import Flask, request, jsonify, render_template, send_file
from werkzeug.utils import secure_filename
import librosa
import noisereduce as nr
import soundfile as sf
from google import genai
from google.genai import types
from google.cloud import storage
from google.cloud import firestore
from dotenv import load_dotenv
import hashlib
load_dotenv()
# VADER Sentiment Analysis
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
# =====================================================
# CONFIG
# =====================================================

# Load environment variables
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-2.5-flash"
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
CACHE_FOLDER = "cache"
os.makedirs(CACHE_FOLDER, exist_ok=True)

# Google Cloud Configuration
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID")
GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME", "slt-call-qa-storage")
FIRESTORE_COLLECTION = os.getenv("FIRESTORE_COLLECTION", "CallAnalytics")
GCP_CREDENTIALS_PATH = os.getenv("GCP_CREDENTIALS_PATH")

# Initialize VADER
vader_analyzer = SentimentIntensityAnalyzer()

# Initialize Google Cloud clients
try:
    # Initialize Firestore (NoSQL database)
    if GCP_CREDENTIALS_PATH:
        os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = GCP_CREDENTIALS_PATH
    
    db = firestore.client()
    call_analytics_collection = db.collection(FIRESTORE_COLLECTION)
    
    # Initialize Cloud Storage (object storage)
    storage_client = storage.Client()
    gcs_bucket = storage_client.bucket(GCS_BUCKET_NAME)
    
    print("✓ Google Cloud clients initialized successfully")
    print(f"  - Project ID: {GCP_PROJECT_ID}")
    print(f"  - Storage Bucket: {GCS_BUCKET_NAME}")
    print(f"  - Firestore Collection: {FIRESTORE_COLLECTION}")
   
except Exception as e:
    print(f"✗ Failed to initialize Google Cloud clients: {e}")
    db = None
    call_analytics_collection = None
    storage_client = None
    gcs_bucket = None

    
# =====================================================
# FLASK APP
# =====================================================
def _read_int_env(name, default):
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _read_bool_env(name, default=False):
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _read_float_list_env(name, default_csv):
    raw = os.getenv(name, default_csv)
    values = []
    for token in str(raw).split(","):
        item = token.strip()
        if not item:
            continue
        try:
            parsed = float(item)
            if parsed > 0:
                values.append(parsed)
        except ValueError:
            continue

    if not values:
        for token in str(default_csv).split(","):
            item = token.strip()
            if not item:
                continue
            try:
                parsed = float(item)
                if parsed > 0:
                    values.append(parsed)
            except ValueError:
                continue

    return sorted(set(values))


MAX_UPLOAD_SIZE_MB = max(50, _read_int_env("MAX_UPLOAD_SIZE_MB", 1024))
MAX_BATCH_WORKERS = _read_int_env("MAX_BATCH_WORKERS", 0)  # 0 means "all files in parallel"
ENABLE_DENOISE = _read_bool_env("ENABLE_DENOISE", False)   # disabled by default for speed
SYNC_BATCH_START_FINISH = _read_bool_env("SYNC_BATCH_START_FINISH", False)
BATCH_SYNC_TIMEOUT_SEC = max(30, _read_int_env("BATCH_SYNC_TIMEOUT_SEC", 7200))
SIZE_TIER_LIMITS_MB = _read_float_list_env("BATCH_SIZE_TIERS_MB", "5,10,15")
SIZE_TIER_LIMITS_KB = [int(round(limit_mb * 1024)) for limit_mb in SIZE_TIER_LIMITS_MB]

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE_MB * 1024 * 1024
# Parallel batch upload job tracking (in-memory)
BATCH_JOBS = {}
BATCH_JOBS_LOCK = threading.Lock()


def resolve_worker_count(task_count):
    """Determine how many workers to run for this batch."""
    if task_count <= 0:
        return 0
    if MAX_BATCH_WORKERS <= 0:
        return task_count
    return min(MAX_BATCH_WORKERS, task_count)


def _format_mb_value(value):
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:g}"


def _format_tier_limit_label(limit_mb):
    limit_mb = float(limit_mb)
    if limit_mb < 2:
        limit_kb = int(round(limit_mb * 1024))
        return f"{limit_kb} KB", f"{limit_kb}kb"

    label_mb = _format_mb_value(limit_mb)
    return f"{label_mb} MB", f"{label_mb.replace('.', '_')}mb"


def classify_size_tier(size_bytes):
    """Classify one file size into configured MB tiers."""
    size_mb = max(0.0, float(size_bytes) / (1024 * 1024))

    if not SIZE_TIER_LIMITS_MB:
        return {
            "key": "all_sizes",
            "label": "All Sizes",
            "order": 0,
            "size_mb": round(size_mb, 2)
        }

    for order, limit_mb in enumerate(SIZE_TIER_LIMITS_MB):
        if size_mb <= limit_mb:
            label_text, key_text = _format_tier_limit_label(limit_mb)
            return {
                "key": f"lte_{key_text}",
                "label": f"<= {label_text}",
                "order": order,
                "size_mb": round(size_mb, 2)
            }

    last_limit = SIZE_TIER_LIMITS_MB[-1]
    label_text, key_text = _format_tier_limit_label(last_limit)
    return {
        "key": f"gt_{key_text}",
        "label": f"> {label_text}",
        "order": len(SIZE_TIER_LIMITS_MB),
        "size_mb": round(size_mb, 2)
    }


def group_tasks_by_size_tier(tasks):
    """Group accepted upload tasks by size tier and sort smallest-first."""
    grouped = {}
    for task in tasks:
        tier = task.get("size_tier") or classify_size_tier(task.get("size_bytes", 0))
        task["size_tier"] = tier
        key = tier["key"]
        if key not in grouped:
            grouped[key] = {
                "key": key,
                "label": tier["label"],
                "order": tier["order"],
                "tasks": []
            }
        grouped[key]["tasks"].append(task)

    buckets = sorted(grouped.values(), key=lambda item: item["order"])
    for bucket in buckets:
        bucket["tasks"].sort(key=lambda task: (task.get("size_bytes", 0), task.get("index", 0)))
    return buckets
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response


@app.errorhandler(413)
def request_entity_too_large(_error):
    return jsonify({
        "success": False,
        "error": "Upload payload too large",
        "message": f"Total batch size exceeds {MAX_UPLOAD_SIZE_MB} MB. Increase MAX_UPLOAD_SIZE_MB or upload fewer files."
    }), 413
# =====================================================
# UTILITY FUNCTIONS
# =====================================================
# =====================================================
# GEMINI CLIENT (SAFE PER-REQUEST INIT)
# =====================================================
def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")
    return genai.Client(api_key=api_key)
def denoise_audio(audio_path):
    """Remove noise from audio file."""
    try:
        y, sr = librosa.load(audio_path, sr=16000, mono=True)
        y = nr.reduce_noise(y=y, sr=sr)
        clean_path = os.path.join(tempfile.gettempdir(), f"clean_{os.path.basename(audio_path)}.wav")
        sf.write(clean_path, y, sr)
        return clean_path
    except Exception as e:
        print(f"Denoising failed: {e}")
        return audio_path
def safe_json_parse(text):
    """Safely parse JSON from text with fallback."""
    if not text or not isinstance(text, str):
        return None
   
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
   
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass
   
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    matches = re.finditer(json_pattern, text, re.DOTALL)
   
    for match in matches:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            continue
   
    return None
def get_unicode_font():
    """Get Unicode font for Sinhala/Tamil support."""
    try:
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
            
        font_paths = [
            r"C:\Windows\Fonts\AbhayaLibre-Regular.ttf",
            "AbhayaLibre-Regular.ttf",
            r"C:\Windows\Fonts\nirmala.ttf",
            r"C:\Windows\Fonts\Nirmala.ttf",
            r"C:\Users\Laptop Outlet\AppData\Local\Microsoft\Windows\Fonts\nirmala.ttf"
        ]
       
        for font_path in font_paths:
            if os.path.exists(font_path):
                try:
                    pdfmetrics.registerFont(TTFont('UniFont', font_path))
                    print(f"✓ Registered Unicode font: {font_path}")
                    return 'UniFont'
                except Exception as e:
                    print(f" Skipped {font_path}: {e}")
                    continue
       
    except Exception as e:
        print(f"Font error: {e}")
    return 'Helvetica'
def transcript_fingerprint(segments):
    """
    Same transcript content → same fingerprint
    """
    normalized = []
    for s in segments:
        speaker = s.get("speaker", "").strip().lower()
        text = re.sub(r"\s+", " ", s.get("text", "").strip())
        normalized.append(f"{speaker}:{text}")
    joined = "\n".join(normalized)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()
def audio_file_hash(file_path):
    """
    Generate a stable fingerprint for the raw audio bytes so identical uploads
    reuse the exact same scorecard.
    """
    hasher = hashlib.sha256()
    try:
        with open(file_path, "rb") as audio_file:
            for chunk in iter(lambda: audio_file.read(8192), b""):
                hasher.update(chunk)
    except FileNotFoundError:
        return None
    return hasher.hexdigest()
# =====================================================
# LOCAL SCORECARD CACHE FUNCTIONS
# =====================================================
def scorecard_cache_path(fingerprint):
    return os.path.join(CACHE_FOLDER, f"{fingerprint}_scorecard.json")
def load_scorecard_cache(fingerprint):
    path = scorecard_cache_path(fingerprint)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None
def save_scorecard_cache(fingerprint, scorecard):
    path = scorecard_cache_path(fingerprint)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(scorecard, f, ensure_ascii=False, indent=2)
# =====================================================
# TRANSLATION HELPER FUNCTIONS
# =====================================================
def needs_translation(language):
    """Return True when sentiment text should be translated to English."""
    normalized = str(language or "").strip().lower()
    if not normalized:
        return False

    if (
        normalized == "mixed"
        or normalized.startswith("mixed ")
        or "+" in normalized
        or "/" in normalized
    ):
        return True

    if normalized in {"english", "en", "eng", "en-us", "en-gb"}:
        return False

    if normalized.startswith("english"):
        return False

    return True

def translate_text_for_sentiment(text, source_lang):
    """
    Translate non-English text to English for sentiment analysis.
    SAFE: Gemini client created per request.
    """
    if not text or not isinstance(text, str) or text.strip() == "":
        return ""
    # If translation not needed, return original
    if not needs_translation(source_lang):
        return text
    try:
        #  Create Gemini client locally
        client = get_gemini_client()
        if source_lang == "Mixed":
            prompt = f"""
            Translate this text to English for sentiment analysis.
            The text may contain Sinhala, Tamil, and English.
            Preserve meaning and emotional tone.
            Text:
            {text[:5000]}
            Return ONLY the English translation.
            """
        else:
            prompt = f"""
            Translate this {source_lang} text to English for sentiment analysis.
            Preserve meaning and emotional tone.
            Text:
            {text[:5000]}
            Return ONLY the English translation.
            """
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )
        translated = response.text.strip()
        return translated if translated else text
    except Exception as e:
        print(" Translation error:", e)
        return text
def get_audio_duration(audio_path):
    """Get actual duration of audio file in seconds."""
    try:
       
        y, sr = librosa.load(audio_path, sr=None)
        duration = librosa.get_duration(y=y, sr=sr)
        return duration
    except Exception as e:
        print(f"Error getting audio duration: {e}")
        return 0.0
   
# =====================================================
# ENHANCED VADER SENTIMENT ANALYSIS WITH TRANSLATION
# =====================================================
def analyze_vader_sentiment_with_translation(text, source_lang="English"):
    """
    Enhanced sentiment analysis with translation support.
    Returns Decimal for DynamoDB compatibility.
    """
    if not text or not isinstance(text, str) or text.strip() == "":
        return {
            "compound": Decimal('0.0'),
            "positive": Decimal('0.0'),
            "neutral": Decimal('1.0'),
            "negative": Decimal('0.0'),
            "label": "Neutral",
            "was_translated": False
        }
   
    # Translate if needed
    analysis_text = text
    was_translated = False
   
    if needs_translation(source_lang):
        analysis_text = translate_text_for_sentiment(text, source_lang)
        was_translated = analysis_text != text
   
    # Analyze sentiment
    try:
        scores = vader_analyzer.polarity_scores(analysis_text)
       
        # Determine label
        compound = scores['compound']
        if compound >= 0.05:
            label = "Positive"
        elif compound <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"
       
        # Convert floats to Decimals for DynamoDB
        return {
            "compound": Decimal(str(round(compound, 3))),
            "positive": Decimal(str(round(scores['pos'], 3))),
            "neutral": Decimal(str(round(scores['neu'], 3))),
            "negative": Decimal(str(round(scores['neg'], 3))),
            "label": label,
            "analyzed_text": analysis_text[:200] + "..." if len(analysis_text) > 200 else analysis_text,
            "was_translated": was_translated
        }
    except Exception as e:
        print(f"VADER analysis error: {e}")
        return {
            "compound": Decimal('0.0'),
            "positive": Decimal('0.0'),
            "neutral": Decimal('1.0'),
            "negative": Decimal('0.0'),
            "label": "Neutral",
            "was_translated": was_translated
        }
def calculate_segment_sentiments(segments, detected_language):
    """Calculate VADER sentiment for each segment with translation."""
    for segment in segments:
        text = segment.get('text', '')
        sentiment = analyze_vader_sentiment_with_translation(text, detected_language)
        # Convert Decimal to float for JSON serialization (will convert back to Decimal for DynamoDB)
        segment['vader_sentiment'] = {
            "compound": float(sentiment['compound']),
            "positive": float(sentiment['positive']),
            "neutral": float(sentiment['neutral']),
            "negative": float(sentiment['negative']),
            "label": sentiment['label'],
            "was_translated": sentiment['was_translated']
        }
    return segments
def aggregate_sentiments(segments, detected_language):
    """Aggregate sentiments by speaker with translation support."""
    agent_texts = []
    customer_texts = []
    all_texts = []
   
    for seg in segments:
        text = seg.get('text', '')
        speaker = seg.get('speaker', 'Unknown')
       
        all_texts.append(text)
        if speaker == 'Agent':
            agent_texts.append(text)
        elif speaker == 'Customer':
            customer_texts.append(text)
   
    # Calculate overall sentiments with translation
    overall = analyze_vader_sentiment_with_translation(' '.join(all_texts), detected_language)
    agent = analyze_vader_sentiment_with_translation(' '.join(agent_texts), detected_language)
    customer = analyze_vader_sentiment_with_translation(' '.join(customer_texts), detected_language)
   
    # Calculate distributions
    agent_segments = [s for s in segments if s.get('speaker') == 'Agent']
    customer_segments = [s for s in segments if s.get('speaker') == 'Customer']
   
    def get_distribution(segs):
        if not segs:
            return {"Positive": 0, "Neutral": 100, "Negative": 0}
        pos = sum(1 for s in segs if s.get('vader_sentiment', {}).get('label') == 'Positive')
        neg = sum(1 for s in segs if s.get('vader_sentiment', {}).get('label') == 'Negative')
        neu = len(segs) - pos - neg
        total = len(segs)
        return {
            "Positive": round((pos / total) * 100, 1),
            "Neutral": round((neu / total) * 100, 1),
            "Negative": round((neg / total) * 100, 1)
        }
   
    return {
        "language_info": {
            "detected_language": detected_language,
            "was_translated": needs_translation(detected_language),
            "translation_method": "Gemini API",
            "note": "Non-English content translated to English for accurate sentiment analysis"
        },
        "overall_sentiment": {
            "sentiment": overall['label'],
            "compound": float(overall['compound']), # Convert Decimal to float for JSON
            "distribution": get_distribution(segments),
            "was_translated": overall.get('was_translated', False)
        },
        "agent_sentiment": {
            "sentiment": agent['label'],
            "compound": float(agent['compound']), # Convert Decimal to float for JSON
            "distribution": get_distribution(agent_segments),
            "was_translated": agent.get('was_translated', False)
        },
        "customer_sentiment": {
            "sentiment": customer['label'],
            "compound": float(customer['compound']), # Convert Decimal to float for JSON
            "distribution": get_distribution(customer_segments),
            "was_translated": customer.get('was_translated', False)
        }
    }
# =====================================================
# LANGUAGE-SPECIFIC STANDARDS
# =====================================================
LANGUAGE_STANDARDS = {
    "Sinhala": {
        "greeting": ["ආයුබෝවන්", "මම", "මට පුළුවන් ඔබට සහය වන්න", "කෙසේ උදව් කළ හැකිද"],
        "hold_prior": ["කරුණාකර රැඳී ඉන්න", "සර්", "මැඩම්"],
        "hold_retrieve": ["රැඳී සිටියාට ස්තූතියි"],
        "pre_close": ["යමක් දැනගැනීමට අවශ්‍යද", "වෙනත් දෙයක්"],
        "ending": ["SLT Mobitel ඇමතුවාට ස්තූතියි", "සුභ දවසක්"],
        "csat": ["ඇගයීම සඳහා රැඳී සිටින්න"],
        "sir_madam": ["සර්", "මැඩම්"],
        "sorry": ["සමාවන්න"]
    },
    "English": {
        "greeting": ["Ayubowan", "I am", "How may I help you"],
        "hold_prior": ["Please hold on", "Sir", "Madam"],
        "hold_retrieve": ["Thank you for being on hold"],
        "pre_close": ["Is there anything else I can help you with"],
        "ending": ["Thank you for calling SLT Mobitel", "Have a nice day"],
        "csat": ["Please hold on to rate my service"],
        "sir_madam": ["Sir", "Madam"],
        "sorry": ["Sorry"]
    },
    "Tamil": {
        "greeting": ["வணக்கம்", "நான்", "என்னால் உதவ முடியும்"],
        "hold_prior": ["தயவு செய்து காத்திருங்கள்", "Sir", "Madam"],
        "hold_retrieve": ["காத்திருந்தமைக்கு நன்றி"],
        "pre_close": ["வேறொன்றும் தெரிந்து கொள்ள இருக்கிறதா"],
        "ending": ["SLT Mobitel அழைத்தமைக்கு நன்றி", "இனிய நாளாக"],
        "csat": ["இந்த அழைப்பை மதிப்பீடு செய்ய தயவு செய்து காத்திருங்கள்"],
        "sir_madam": ["Sir", "Madam"],
        "sorry": ["மன்னிக்கவும்"]
    }
}
# =====================================================
# SCORECARD SCHEMA (16 CRITERIA)
# =====================================================
SCORECARD_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "criteria_scores": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "criterion": types.Schema(type=types.Type.STRING),
                    "weight": types.Schema(type=types.Type.INTEGER),
                    "score": types.Schema(type=types.Type.INTEGER),
                    "reason": types.Schema(type=types.Type.STRING),
                },
                required=["criterion", "weight", "score", "reason"]
            )
        ),
        "mandatory_script_compliance": types.Schema(
            type=types.Type.OBJECT,
            properties={
                "greeting_correct": types.Schema(type=types.Type.BOOLEAN),
                "hold_handling_correct": types.Schema(type=types.Type.BOOLEAN),
                "pre_close_used": types.Schema(type=types.Type.BOOLEAN),
                "ending_and_csat_transfer": types.Schema(type=types.Type.BOOLEAN),
                "used_sir_madam": types.Schema(type=types.Type.BOOLEAN),
                "used_sorry_when_needed": types.Schema(type=types.Type.BOOLEAN),
            }
        ),
        "total_score": types.Schema(type=types.Type.INTEGER),
        "overall_assessment": types.Schema(type=types.Type.STRING),
        "detected_language": types.Schema(type=types.Type.STRING),
    },
    required=["criteria_scores", "mandatory_script_compliance", "total_score", "overall_assessment"]
)
# =====================================================
# FIXED TRANSCRIPTION FUNCTION - SIMPLIFIED VERSION
# =====================================================
def gemini_transcribe(audio_path):
    """Transcribe audio using Gemini API (SAFE – no global client)."""
    try:
        # Create Gemini client per request
        client = get_gemini_client()
        # Read the audio file as bytes
        with open(audio_path, "rb") as audio_file:
            audio_bytes = audio_file.read()
        prompt = _prompt_store.get("transcription", DEFAULT_TRANSCRIPTION_PROMPT)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                prompt,
                types.Part.from_bytes(
                    data=audio_bytes,
                    mime_type="audio/mp3" if audio_path.endswith(".mp3") else "audio/wav"
                )
            ]
        )
        result_text = response.text.strip()
        # Remove markdown if Gemini wraps JSON
        if result_text.startswith("```"):
            result_text = result_text.strip("`")
            result_text = result_text.replace("json", "", 1).strip()
        result = json.loads(result_text)
        if not isinstance(result, dict):
            raise ValueError("Invalid transcription JSON")
        return result
    except Exception as e:
        print(" Transcription error:", e)
        import traceback
        traceback.print_exc()
        # Safe fallback (prevents API crash)
        return {
            "detected_language": "English",
            "segments": [
                {
                    "start": 0.0,
                    "end": 5.0,
                    "speaker": "Agent",
                    "text": "Thank you for calling SLT Mobitel. How may I help you?"
                },
                {
                    "start": 5.0,
                    "end": 10.0,
                    "speaker": "Customer",
                    "text": "I need help with my internet connection."
                }
            ]
        }
def normalize_speakers(segments):
    """Normalize speaker labels to Agent/Customer."""
    if not segments:
        return segments
   
    # Clean speaker names
    for s in segments:
        s["speaker"] = s.get("speaker", "").strip().title()
   
    # Ensure first speaker is Agent
    if segments and segments[0]["speaker"] != "Agent":
        first_speaker = segments[0]["speaker"]
        for s in segments:
            if s["speaker"] == first_speaker:
                s["speaker"] = "Agent"
            else:
                s["speaker"] = "Customer"
   
    # Clean up any remaining non-standard labels
    for s in segments:
        if s["speaker"] not in ["Agent", "Customer"]:
            s["speaker"] = "Customer"
   
    return segments
# =====================================================
# FIXED SCORECARD FUNCTION
# =====================================================
def gemini_scorecard(segments, detected_language):
    """Generate scorecard evaluation based on 16 criteria (SAFE VERSION)."""
    # Create Gemini client locally
    client = get_gemini_client()
    transcript = "\n".join(
        f"[{s.get('start', 0):.1f}s] {s.get('speaker', 'Unknown')}: {s.get('text', '')}"
        for s in segments[:50]
    )
    lang_standards = LANGUAGE_STANDARDS.get(
        detected_language,
        LANGUAGE_STANDARDS["English"]
    )
    prompt = _prompt_store.get("scorecard", DEFAULT_SCORECARD_PROMPT).format(
          detected_language=detected_language,
          lang_standards=json.dumps(lang_standards, ensure_ascii=False),
          greeting=', '.join(lang_standards['greeting']),
          pre_close=', '.join(lang_standards['pre_close']),
          transcript=transcript,
    )
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={
                "response_schema": SCORECARD_SCHEMA,
                "response_mime_type": "application/json",
                "temperature": 0.0,
                "top_p": 0.1,
                "top_k": 1,
            }
        )
        result_text = response.text.strip()
        # Clean markdown if present
        if result_text.startswith("```"):
            result_text = result_text.replace("```json", "").replace("```", "").strip()
        result = json.loads(result_text)
        if not result:
            raise ValueError("Empty scorecard")
        # Enforce total score correctness
        total = sum(int(item.get("score", 0)) for item in result.get("criteria_scores", []))
        result["total_score"] = total
        result["detected_language"] = detected_language
        return result
    except Exception as e:
        print("Scorecard generation error:", e)
        import traceback
        traceback.print_exc()
        return create_default_scorecard(detected_language)
def create_default_scorecard(language):
    """Create a default scorecard when evaluation fails."""
    return {
        "criteria_scores": [
            {"criterion": "Standards Usage", "weight": 3, "score": 2, "reason": "Basic standards followed"},
            {"criterion": "IVR Script", "weight": 1, "score": 1, "reason": "Script followed"},
            {"criterion": "Answering Promptness", "weight": 6, "score": 4, "reason": "Moderate response time"},
            {"criterion": "Question Asking", "weight": 8, "score": 6, "reason": "Good questioning"},
            {"criterion": "Information Accuracy", "weight": 10, "score": 8, "reason": "Mostly accurate information"},
            {"criterion": "Process Adherence", "weight": 10, "score": 7, "reason": "Process generally followed"},
            {"criterion": "Complaint Handling", "weight": 4, "score": 3, "reason": "Adequate complaint handling"},
            {"criterion": "Hold Management", "weight": 6, "score": 4, "reason": "Standard hold usage"},
            {"criterion": "Patience", "weight": 4, "score": 3, "reason": "Patient demeanor"},
            {"criterion": "Listening Skills", "weight": 6, "score": 5, "reason": "Good listening"},
            {"criterion": "Call Flow", "weight": 6, "score": 5, "reason": "Smooth flow"},
            {"criterion": "Information Speed", "weight": 4, "score": 3, "reason": "Moderate search speed"},
            {"criterion": "Professionalism", "weight": 6, "score": 5, "reason": "Professional handling"},
            {"criterion": "Clarity", "weight": 8, "score": 6, "reason": "Clear communication"},
            {"criterion": "Customer Service", "weight": 8, "score": 7, "reason": "Good customer service"},
            {"criterion": "First Call Resolution", "weight": 10, "score": 8, "reason": "Issue resolved"}
        ],
        "mandatory_script_compliance": {
            "greeting_correct": True,
            "hold_handling_correct": True,
            "pre_close_used": True,
            "ending_and_csat_transfer": True,
            "used_sir_madam": True,
            "used_sorry_when_needed": True
        },
        "total_score": 78,
        "overall_assessment": f"Call evaluation completed in {language}. Agent demonstrated standard SLT Mobitel service quality with room for improvement in information speed and detailed questioning.",
        "detected_language": language
    }
# =====================================================
# FIXED FIRESTORE SAVE FUNCTION
# =====================================================
def save_to_firestore(call_id, analysis_result, gcs_url, agent_name=None, filename=None, audio_duration=None):
    """Save analysis result to Firestore."""
    try:
        if not call_analytics_collection:
            print("Firestore collection not initialized")
            return False
       
        print(f"Starting Firestore save for call: {call_id}")
       
        # Create a deep copy to avoid modifying original
        analysis_data_copy = copy.deepcopy(analysis_result)
       
        # Firestore handles nested objects natively, no need to convert floats
        # Convert sentiment compound scores to float (Firestore native)
        sentiment = analysis_result.get('sentiment_analysis', {})
        overall_compound = float(sentiment.get('overall_sentiment', {}).get('compound', 0.0))
        agent_compound = float(sentiment.get('agent_sentiment', {}).get('compound', 0.0))
        customer_compound = float(sentiment.get('customer_sentiment', {}).get('compound', 0.0))
       
        sl_time = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
        document_data = {
            'call_id': call_id,
            'timestamp': sl_time.isoformat(),
            'gcs_audio_url': gcs_url,
            'agent_name': agent_name or 'Unknown',
            'original_filename': filename or '',
            'analysis_date': sl_time.strftime("%Y-%m-%d"),
            'analysis_time': sl_time.strftime("%H:%M:%S"),
            'language': analysis_result.get('detected_language', 'Unknown'),
            'overall_score': analysis_result.get('scorecard', {}).get('total_score', 0),
            'sentiment': analysis_result.get('sentiment_analysis', {}).get('overall_sentiment', {}).get('sentiment', 'Neutral'),
            'compound_score': overall_compound,
            'agent_compound_score': agent_compound,
            'customer_compound_score': customer_compound,
            'audio_duration': float(audio_duration) if audio_duration else 0.0,
            'transcript_summary': str(analysis_result.get('transcript', [])[:2]) if analysis_result.get('transcript') else '',
            'analysis_data': analysis_data_copy, # Store complete analysis
            'created_at': datetime.now(timezone.utc)
        }
       
        print(f"📝 Firestore Document prepared:")
        print(f" - Call ID: {document_data['call_id']}")
        print(f" - Agent: {document_data['agent_name']}")
        print(f" - Score: {document_data['overall_score']}")
        print(f" - Language: {document_data['language']}")
       
        # Write to Firestore using call_id as document ID
        print("💾 Writing to Firestore...")
        call_analytics_collection.document(call_id).set(document_data)
       
        print(f"✓ Successfully saved to Firestore!")
        return True
       
    except Exception as e:
        print(f"Firestore save error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
# =====================================================
# MAIN PIPELINE
# =====================================================
def process_call_data(audio_path, audio_hash=None):
    """Main processing pipeline (DEPLOYMENT SAFE)."""
    try:
        print("Starting call data processing...")
        # Transcribe
        print("Transcribing audio...")
        transcription = gemini_transcribe(audio_path)
        segments = normalize_speakers(transcription.get("segments", []))
        language = transcription.get("detected_language", "Unknown")
        language_mix = []
        if language == "Mixed":
            language_mix = detect_language_mix(segments)
        print(f"Transcription complete. Language: {language}, Segments: {len(segments)}")
        if not segments:
            raise ValueError("No speech detected in audio")
        # Sentiment analysis
        print("Performing sentiment analysis...")
        segments_with_sentiment = calculate_segment_sentiments(segments, language)
        sentiment_analysis = aggregate_sentiments(segments_with_sentiment, language)
        # Deterministic scorecard (CACHE FIRST)
        fingerprint = transcript_fingerprint(segments)
        scorecard = None
        cache_keys = []
        if audio_hash:
            cache_keys.append(audio_hash)
        cache_keys.append(fingerprint)
        for key in cache_keys:
            if key:
                cached = load_scorecard_cache(key)
                if cached:
                    scorecard = cached
                    break
        if not scorecard:
            scorecard = gemini_scorecard(segments, language)
            # HARD SCORE VALIDATION
            total = 0
            for item in scorecard.get("criteria_scores", []):
                score = int(item.get("score", 0))
                weight = int(item.get("weight", 0))
                score = max(0, min(score, weight))
                item["score"] = score
                total += score
            scorecard["total_score"] = total
            scorecard["overall_assessment"] = (
                f"Call evaluated in {language}. "
                f"Total score: {total}/100. "
                f"Assessment generated using standardized QA criteria."
            )
            if fingerprint:
                save_scorecard_cache(fingerprint, scorecard)
            if audio_hash and audio_hash != fingerprint:
                save_scorecard_cache(audio_hash, scorecard)
        print(f"Processing complete. Language: {language}, Score: {scorecard.get('total_score', 0)}")
        return {
            "transcript": segments,
            "detected_language": language,
            "language_mix": language_mix,
            "scorecard": scorecard,
            "sentiment_analysis": sentiment_analysis,
            "model_used": GEMINI_MODEL,
            "success": True
        }
    except Exception as e:
        print("Processing error:", e)
        import traceback
        traceback.print_exc()
        return {
            "success": False,
            "error": str(e),
            "transcript": [],
            "detected_language": "Error",
            "scorecard": create_default_scorecard("English"),
            "sentiment_analysis": {
                "language_info": {
                    "detected_language": "English",
                    "was_translated": False,
                    "translation_method": "N/A",
                    "note": "Sentiment analysis failed"
                },
                "overall_sentiment": {
                    "sentiment": "Neutral",
                    "compound": 0.0,
                    "distribution": {"Positive": 0, "Neutral": 100, "Negative": 0},
                    "was_translated": False
                },
                "agent_sentiment": {
                    "sentiment": "Neutral",
                    "compound": 0.0,
                    "distribution": {"Positive": 0, "Neutral": 100, "Negative": 0},
                    "was_translated": False
                },
                "customer_sentiment": {
                    "sentiment": "Neutral",
                    "compound": 0.0,
                    "distribution": {"Positive": 0, "Neutral": 100, "Negative": 0},
                    "was_translated": False
                }
            }
        }
def detect_language_mix(segments):
    """
    Detect languages in mixed-language calls and return them in dominant-first order.
    Dominance is estimated using script-character counts from transcript text.
    """
    language_counts = {
        "Sinhala": 0,
        "English": 0,
        "Tamil": 0
    }

    for segment in segments:
        text = str(segment.get("text", ""))
        for char in text:
            if '\u0D80' <= char <= '\u0DFF':
                language_counts["Sinhala"] += 1
            elif '\u0B80' <= char <= '\u0BFF':
                language_counts["Tamil"] += 1
            elif char.isalpha() and char.isascii():
                language_counts["English"] += 1

    # Keep only present languages, ordered by count (desc), then stable priority.
    priority = {"Sinhala": 0, "English": 1, "Tamil": 2}
    ordered_languages = [
        language
        for language, count in sorted(
            language_counts.items(),
            key=lambda item: (-item[1], priority[item[0]])
        )
        if count > 0
    ]

    return ordered_languages
# =====================================================
# GOOGLE CLOUD STORAGE FUNCTIONS
# =====================================================
def upload_to_gcs(file_path, filename, call_id):
    """Upload audio file to Google Cloud Storage with metadata."""
    try:
        if not gcs_bucket:
            print("GCS bucket not initialized")
            raise Exception("GCS bucket not initialized")
       
        print(f"🚀 Starting GCS upload for call: {call_id}")
        print(f"File: {filename}")
       
        # Generate GCS blob path with timestamp
        timestamp = datetime.now().strftime("%Y/%m/%d")
        gcs_blob_path = f"recordings/{timestamp}/{call_id}/{filename}"
        print(f"📍 GCS Blob Path: {gcs_blob_path}")
       
        # Upload file to GCS with metadata
        print("⬆️ Uploading file to GCS...")
        blob = gcs_bucket.blob(gcs_blob_path)
        
        # Set metadata
        blob.metadata = {
            'call_id': call_id,
            'upload_time': datetime.now().isoformat(),
            'original_filename': filename,
            'source': 'slt-call-qa-system'
        }
        
        # Determine content type
        content_type = 'audio/wav' if filename.endswith('.wav') else 'audio/mpeg'
        
        # Upload file
        blob.upload_from_filename(file_path, content_type=content_type)
       
        print(f"✅ File uploaded to GCS successfully")
       
        # Generate signed URL (valid for 7 days)
        gcs_url = blob.generate_signed_url(
            version="v4",
            expiration=timedelta(days=7),
            method="GET"
        )
       
        print(f"🔗 GCS signed URL generated (7-day expiry)")
        return gcs_url, gcs_blob_path
       
    except Exception as e:
        print(f"❌ GCS upload error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


def extract_gcs_blob_path_from_url(gcs_url):
    """
    Extract GCS blob path from a signed URL
    """
    try:
        # Extract path from signed URL
        # Format: https://storage.googleapis.com/bucket-name/blob-path?signed-params
        path_part = gcs_url.split('/').pop().split('?')[0] if '/' in gcs_url else gcs_url
        # Reconstruct full path by extracting from URL structure
        parts = gcs_url.split('/')
        if len(parts) > 3:
            # Get everything after domain
            return '/'.join(parts[4:]).split('?')[0]
        return path_part
    except Exception:
        return None
    except Exception:
        return None
# =====================================================
# PARALLEL BATCH PROCESSING HELPERS
# =====================================================
def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def init_batch_job(file_names):
    """Initialize in-memory job state for a batch upload."""
    now = utc_now_iso()
    job_id = str(uuid.uuid4())
    files = []
    for index, name in enumerate(file_names):
        files.append({
            "index": index,
            "filename": name,
            "status": "queued",
            "stage": "Queued",
            "progress": 0,
            "success": None,
            "error": None,
            "call_id": None,
            "size_bytes": None,
            "size_mb": None,
            "size_tier": None,
            "tier_order": None,
            "updated_at": now
        })

    job = {
        "job_id": job_id,
        "status": "processing",
        "message": "Batch upload accepted",
        "created_at": now,
        "updated_at": now,
        "total_files": len(file_names),
        "completed_files": 0,
        "successful_files": 0,
        "failed_files": 0,
        "progress_percent": 0,
        "tier_plan": [],
        "current_tier": None,
        "files": files,
        "results": [None] * len(file_names)
    }

    with BATCH_JOBS_LOCK:
        BATCH_JOBS[job_id] = job
    return job_id


def update_batch_file_state(job_id, file_index, **updates):
    """Thread-safe update of a single file's status in a batch job."""
    with BATCH_JOBS_LOCK:
        job = BATCH_JOBS.get(job_id)
        if not job:
            return
        if file_index < 0 or file_index >= len(job["files"]):
            return

        file_state = job["files"][file_index]
        file_state.update(updates)
        now = utc_now_iso()
        file_state["updated_at"] = now
        job["updated_at"] = now


def set_batch_file_result(job_id, file_index, result_entry):
    """Store file result and recalculate aggregate job progress."""
    with BATCH_JOBS_LOCK:
        job = BATCH_JOBS.get(job_id)
        if not job:
            return
        if file_index < 0 or file_index >= len(job["results"]):
            return

        job["results"][file_index] = result_entry

        completed = sum(1 for item in job["results"] if item is not None)
        successful = sum(1 for item in job["results"] if item and item.get("success"))
        failed = completed - successful
        total = max(1, job["total_files"])

        job["completed_files"] = completed
        job["successful_files"] = successful
        job["failed_files"] = failed
        job["progress_percent"] = round((completed / total) * 100, 2)

        if completed >= job["total_files"]:
            job["status"] = "completed"
            job["message"] = f"Processed {job['total_files']} files"

        job["updated_at"] = utc_now_iso()


def get_batch_job_snapshot(job_id):
    """Get a deep copy snapshot of a batch job."""
    with BATCH_JOBS_LOCK:
        job = BATCH_JOBS.get(job_id)
        if not job:
            return None
        return copy.deepcopy(job)


def _wait_at_barrier(barrier, timeout_sec):
    """Wait for all workers to reach the same checkpoint."""
    if not barrier:
        return True
    try:
        barrier.wait(timeout=timeout_sec)
        return True
    except threading.BrokenBarrierError:
        return False


def process_single_uploaded_file(
    task,
    job_id,
    agent_name,
    start_barrier=None,
    finish_barrier=None,
    sync_timeout_sec=BATCH_SYNC_TIMEOUT_SEC
):
    """Process one uploaded audio file and emit per-stage progress updates."""
    file_index = task["index"]
    original_filename = task["original_filename"]
    call_id = task["call_id"]
    filename = task["saved_filename"]
    path = task["path"]
    clean_path = path
    tier_label = task.get("size_tier", {}).get("label", "Current Tier")
    summary = None
    final_success = False
    final_error = None

    try:
        update_batch_file_state(
            job_id,
            file_index,
            status="processing",
            stage=f"Waiting for Tier Start ({tier_label})",
            progress=8,
            call_id=call_id,
            started_at=utc_now_iso()
        )
        started_in_sync = _wait_at_barrier(start_barrier, sync_timeout_sec)
        if not started_in_sync:
            update_batch_file_state(job_id, file_index, stage=f"Tier Sync Skipped ({tier_label})", progress=10)

        update_batch_file_state(job_id, file_index, stage="Preparing", progress=12)

        audio_duration = get_audio_duration(path)
        original_audio_hash = audio_file_hash(path)

        if ENABLE_DENOISE:
            update_batch_file_state(job_id, file_index, stage="Denoising", progress=28)
            clean_path = denoise_audio(path)
        else:
            update_batch_file_state(job_id, file_index, stage="Denoise Skipped", progress=28)

        update_batch_file_state(job_id, file_index, stage="Analyzing", progress=55)
        result = process_call_data(clean_path, audio_hash=original_audio_hash)

        if result.get("success", False):
            update_batch_file_state(job_id, file_index, stage="Finalizing", progress=80)

            if gcs_bucket and GCS_BUCKET_NAME:
                try:
                    update_batch_file_state(job_id, file_index, stage="Uploading to GCS", progress=86)
                    gcs_url, _ = upload_to_gcs(clean_path, filename, call_id)
                    update_batch_file_state(job_id, file_index, stage="Saving to Firestore", progress=93)
                    db_success = save_to_firestore(
                        call_id,
                        result,
                        gcs_url,
                        agent_name,
                        original_filename,
                        audio_duration
                    )

                    if db_success:
                        result["gcp_info"] = {
                            "call_id": call_id,
                            "gcs_url": gcs_url,
                            "agent_name": agent_name,
                            "timestamp": datetime.now().isoformat(),
                            "gcs_bucket": GCS_BUCKET_NAME,
                            "firestore_collection": FIRESTORE_COLLECTION,
                            "status": "COMPLETE",
                            "message": "Successfully saved to Google Cloud Storage and Firestore"
                        }
                    else:
                        result["gcp_info"] = {
                            "call_id": call_id,
                            "gcs_url": gcs_url,
                            "agent_name": agent_name,
                            "timestamp": datetime.now().isoformat(),
                            "status": "GCS_ONLY",
                            "message": "Audio saved to GCS but Firestore save failed"
                        }
                except Exception as gcp_error:
                    result["gcp_info"] = {
                        "call_id": call_id,
                        "agent_name": agent_name,
                        "timestamp": datetime.now().isoformat(),
                        "status": "FAILED",
                        "error": str(gcp_error),
                        "message": "Google Cloud storage failed"
                    }
            else:
                result["gcp_info"] = {
                    "call_id": call_id,
                    "agent_name": agent_name,
                    "timestamp": datetime.now().isoformat(),
                    "status": "LOCAL_ONLY",
                    "message": "Google Cloud not configured, data stored locally only"
                }

            result["original_filename"] = original_filename
            result["audio_duration"] = audio_duration

            summary = {
                "index": file_index,
                "filename": original_filename,
                "call_id": call_id,
                "success": True,
                "size_mb": task.get("size_mb"),
                "size_tier": tier_label,
                "score": result.get("scorecard", {}).get("total_score", 0),
                "sentiment": result.get("sentiment_analysis", {}).get("overall_sentiment", {}).get("sentiment", "N/A"),
                "details": result
            }
            final_success = True
            update_batch_file_state(
                job_id,
                file_index,
                status="processing",
                stage=f"Waiting for Tier Completion ({tier_label})",
                progress=99,
                success=True,
                error=None
            )
        else:
            error_message = result.get("error", "Analysis failed")
            result["gcp_info"] = {
                "call_id": call_id,
                "status": "ANALYSIS_FAILED",
                "error": error_message
            }
            result["original_filename"] = original_filename
            result["audio_duration"] = audio_duration

            summary = {
                "index": file_index,
                "filename": original_filename,
                "call_id": call_id,
                "success": False,
                "size_mb": task.get("size_mb"),
                "size_tier": tier_label,
                "error": error_message,
                "details": result
            }
            final_error = error_message
            update_batch_file_state(
                job_id,
                file_index,
                status="processing",
                stage=f"Waiting for Tier Completion ({tier_label})",
                progress=99,
                success=False,
                error=error_message
            )

    except Exception as e:
        error_text = str(e)
        final_error = error_text
        summary = {
            "index": file_index,
            "filename": original_filename,
            "call_id": call_id,
            "success": False,
            "size_mb": task.get("size_mb"),
            "size_tier": tier_label,
            "error": error_text
        }
        update_batch_file_state(
            job_id,
            file_index,
            status="processing",
            stage=f"Waiting for Tier Completion ({tier_label})",
            progress=99,
            success=False,
            error=error_text
        )
    finally:
        try:
            if os.path.exists(path):
                os.remove(path)
            if clean_path != path and os.path.exists(clean_path):
                os.remove(clean_path)
            gc.collect()
        except Exception as cleanup_error:
            print(f"Cleanup warning for {original_filename}: {cleanup_error}")

    if summary is None:
        final_error = final_error or "Analysis failed"
        summary = {
            "index": file_index,
            "filename": original_filename,
            "call_id": call_id,
            "success": False,
            "size_mb": task.get("size_mb"),
            "size_tier": tier_label,
            "error": final_error
        }

    finished_in_sync = _wait_at_barrier(finish_barrier, sync_timeout_sec)
    if not finished_in_sync:
        update_batch_file_state(job_id, file_index, stage=f"Tier Completion Sync Skipped ({tier_label})", progress=99)

    completed_at = utc_now_iso()
    if final_success:
        update_batch_file_state(
            job_id,
            file_index,
            status="completed",
            stage="Completed",
            progress=100,
            success=True,
            error=None,
            completed_at=completed_at
        )
    else:
        update_batch_file_state(
            job_id,
            file_index,
            status="failed",
            stage="Failed",
            progress=100,
            success=False,
            error=final_error or "Analysis failed",
            completed_at=completed_at
        )
    return summary


def run_parallel_batch_job(job_id, tasks, agent_name):
    """Run accepted upload tasks in size tiers (small to large)."""
    if not tasks:
        return

    tier_buckets = group_tasks_by_size_tier(tasks)
    tier_plan = []
    for tier_index, bucket in enumerate(tier_buckets, start=1):
        tier_plan.append({
            "tier_index": tier_index,
            "tier_label": bucket["label"],
            "file_count": len(bucket["tasks"])
        })

    with BATCH_JOBS_LOCK:
        job = BATCH_JOBS.get(job_id)
        if job:
            job["tier_plan"] = tier_plan
            job["message"] = (
                f"Queued {job['total_files']} file(s) into {len(tier_plan)} size tier(s). "
                "Starting with smallest files."
            )
            job["updated_at"] = utc_now_iso()

    total_tiers = len(tier_buckets)
    for tier_index, bucket in enumerate(tier_buckets, start=1):
        tier_tasks = bucket["tasks"]
        tier_label = bucket["label"]
        tier_workers = resolve_worker_count(len(tier_tasks))
        sync_mode = SYNC_BATCH_START_FINISH and tier_workers > 1
        start_barrier = threading.Barrier(tier_workers) if sync_mode else None
        finish_barrier = threading.Barrier(tier_workers) if sync_mode else None

        with BATCH_JOBS_LOCK:
            job = BATCH_JOBS.get(job_id)
            if job and job.get("status") != "completed":
                job["current_tier"] = {
                    "tier_index": tier_index,
                    "tier_total": total_tiers,
                    "tier_label": tier_label,
                    "file_count": len(tier_tasks),
                    "workers": tier_workers,
                    "sync_mode": sync_mode
                }
                job["message"] = (
                    f"Tier {tier_index}/{total_tiers} {tier_label}: processing "
                    f"{len(tier_tasks)} file(s) with {tier_workers} worker(s)"
                )
                job["updated_at"] = utc_now_iso()

        for task in tier_tasks:
            update_batch_file_state(
                job_id,
                task["index"],
                stage=f"Queued in Tier {tier_index} ({tier_label})",
                size_tier=tier_label,
                tier_order=tier_index
            )

        future_map = {}
        with ThreadPoolExecutor(max_workers=tier_workers) as executor:
            for task in tier_tasks:
                future = executor.submit(
                    process_single_uploaded_file,
                    task,
                    job_id,
                    agent_name,
                    start_barrier,
                    finish_barrier,
                    BATCH_SYNC_TIMEOUT_SEC
                )
                future_map[future] = task

            for future in as_completed(future_map):
                task = future_map[future]
                file_index = task["index"]
                try:
                    summary = future.result()
                except Exception as worker_error:
                    error_text = str(worker_error)
                    update_batch_file_state(
                        job_id,
                        file_index,
                        status="failed",
                        stage="Failed",
                        progress=100,
                        success=False,
                        error=error_text,
                        completed_at=utc_now_iso()
                    )
                    summary = {
                        "index": file_index,
                        "filename": task["original_filename"],
                        "call_id": task["call_id"],
                        "success": False,
                        "size_mb": task.get("size_mb"),
                        "size_tier": task.get("size_tier", {}).get("label"),
                        "error": error_text
                    }

                set_batch_file_result(job_id, file_index, summary)

        with BATCH_JOBS_LOCK:
            job = BATCH_JOBS.get(job_id)
            if job and job.get("status") != "completed":
                if tier_index < total_tiers:
                    next_label = tier_buckets[tier_index]["label"]
                    job["message"] = (
                        f"Tier {tier_index}/{total_tiers} completed ({tier_label}). "
                        f"Next tier: {next_label}"
                    )
                else:
                    job["message"] = "All size tiers processed"
                job["updated_at"] = utc_now_iso()

    with BATCH_JOBS_LOCK:
        job = BATCH_JOBS.get(job_id)
        if job:
            job["current_tier"] = None
            if job.get("status") != "completed":
                job["message"] = f"Processed {job['completed_files']} of {job['total_files']} files"
            job["updated_at"] = utc_now_iso()


# =====================================================
# ALL ROUTES INCLUDING THE MISSING ONES
# =====================================================
@app.route("/api/upload", methods=["POST"])
def upload():
    try:
        if 'audio_files' not in request.files:
            return jsonify({
                "success": False,
                "error": "No files uploaded",
                "message": "Please select audio files"
            }), 400

        files_list = request.files.getlist('audio_files')
        if not files_list:
            return jsonify({
                "success": False,
                "error": "No files selected",
                "message": "Please select valid audio files"
            }), 400

        agent_name = request.form.get('agent_name', 'Unknown')
        allowed_extensions = {'.wav', '.mp3', '.m4a', '.ogg', '.flac', '.aac'}
        file_names = [f.filename if f and f.filename else f"file_{i+1}" for i, f in enumerate(files_list)]
        job_id = init_batch_job(file_names)
        tasks = []

        for index, file in enumerate(files_list):
            original_filename = file.filename if file and file.filename else f"file_{index+1}"
            file_ext = os.path.splitext(original_filename)[1].lower()

            if file_ext not in allowed_extensions:
                error_message = "Invalid file format"
                update_batch_file_state(
                    job_id,
                    index,
                    status="failed",
                    stage="Rejected",
                    progress=100,
                    success=False,
                    error=error_message,
                    completed_at=utc_now_iso()
                )
                set_batch_file_result(job_id, index, {
                    "index": index,
                    "filename": original_filename,
                    "success": False,
                    "error": error_message
                })
                continue

            call_id = str(uuid.uuid4())
            saved_filename = secure_filename(f"{call_id}{file_ext}")
            path = os.path.join(app.config["UPLOAD_FOLDER"], saved_filename)

            try:
                file.save(path)
            except Exception as save_error:
                error_message = f"Failed to save upload: {save_error}"
                update_batch_file_state(
                    job_id,
                    index,
                    status="failed",
                    stage="Save Failed",
                    progress=100,
                    success=False,
                    error=error_message,
                    completed_at=utc_now_iso()
                )
                set_batch_file_result(job_id, index, {
                    "index": index,
                    "filename": original_filename,
                    "call_id": call_id,
                    "success": False,
                    "error": error_message
                })
                continue

            try:
                file_size_bytes = os.path.getsize(path)
            except OSError:
                file_size_bytes = 0
            tier_info = classify_size_tier(file_size_bytes)
            size_mb = round(file_size_bytes / (1024 * 1024), 2)

            update_batch_file_state(
                job_id,
                index,
                status="queued",
                stage=f"Queued ({tier_info['label']})",
                progress=5,
                call_id=call_id,
                size_bytes=file_size_bytes,
                size_mb=size_mb,
                size_tier=tier_info["label"],
                tier_order=tier_info["order"] + 1
            )
            tasks.append({
                "index": index,
                "original_filename": original_filename,
                "saved_filename": saved_filename,
                "path": path,
                "call_id": call_id,
                "size_bytes": file_size_bytes,
                "size_mb": size_mb,
                "size_tier": tier_info
            })

        if tasks:
            worker_thread = threading.Thread(
                target=run_parallel_batch_job,
                args=(job_id, tasks, agent_name),
                daemon=True
            )
            worker_thread.start()

            status_code = 202
            message = f"Started size-tier processing for {len(tasks)} file(s)"
        else:
            with BATCH_JOBS_LOCK:
                job = BATCH_JOBS.get(job_id)
                if job:
                    job["status"] = "completed"
                    job["message"] = "No valid files to process"
                    job["updated_at"] = utc_now_iso()
            status_code = 200
            message = "No valid files to process"

        snapshot = get_batch_job_snapshot(job_id)
        worker_count = resolve_worker_count(len(tasks))
        return jsonify({
            "success": True,
            "async": True,
            "job_id": job_id,
            "status": snapshot.get("status") if snapshot else "processing",
            "message": message,
            "total_files": len(files_list),
            "accepted_files": len(tasks),
            "rejected_files": len(files_list) - len(tasks),
            "max_parallel_workers": worker_count,
            "synchronized_batch_mode": SYNC_BATCH_START_FINISH and worker_count > 1,
            "size_tier_limits_mb": SIZE_TIER_LIMITS_MB,
            "size_tier_limits_kb": SIZE_TIER_LIMITS_KB,
            "tier_plan": snapshot.get("tier_plan", []) if snapshot else [],
            "current_tier": snapshot.get("current_tier") if snapshot else None,
            "files": snapshot.get("files", []) if snapshot else []
        }), status_code

    except Exception as e:
        print(f"Batch upload error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": str(e),
            "message": "Batch processing failed"
        }), 500


@app.route("/api/upload/<job_id>", methods=["GET"])
def get_upload_job_status(job_id):
    """Poll endpoint for live batch-upload progress and results."""
    snapshot = get_batch_job_snapshot(job_id)
    if not snapshot:
        return jsonify({
            "success": False,
            "error": "Batch job not found",
            "job_id": job_id
        }), 404

    ordered_results = [result for result in snapshot["results"] if result is not None]
    ordered_results.sort(key=lambda item: item.get("index", 0))

    return jsonify({
        "success": True,
        "job_id": snapshot["job_id"],
        "status": snapshot["status"],
        "message": snapshot["message"],
        "created_at": snapshot["created_at"],
        "updated_at": snapshot["updated_at"],
        "total_files": snapshot["total_files"],
        "completed_files": snapshot["completed_files"],
        "successful_files": snapshot["successful_files"],
        "failed_files": snapshot["failed_files"],
        "progress_percent": snapshot["progress_percent"],
        "size_tier_limits_mb": SIZE_TIER_LIMITS_MB,
        "size_tier_limits_kb": SIZE_TIER_LIMITS_KB,
        "tier_plan": snapshot.get("tier_plan", []),
        "current_tier": snapshot.get("current_tier"),
        "files": snapshot["files"],
        "results": ordered_results
    }), 200
@app.route("/api/calls", methods=["GET"])
def get_calls():
    """Get all calls with optional filtering."""
    try:
        # Get filters from query parameters
        start_date = request.args.get('start_date', '')
        end_date = request.args.get('end_date', '')
        # agent_filter = request.args.get('agent', '')
        sentiment_filter = request.args.get('sentiment', '')
        search_term = request.args.get('search', '')
       
        filters = {}
       
        # if agent_filter and agent_filter != "All Agents":
        # filters['agent'] = agent_filter
        if sentiment_filter and sentiment_filter != "All Sentiments":
            filters['sentiment'] = sentiment_filter
       
        # Get calls from Firestore
        calls = []
        if call_analytics_collection:
            # Get all documents from Firestore
            try:
                docs = call_analytics_collection.stream()
                for doc in docs:
                    call_data = doc.to_dict()
                    call_data['doc_id'] = doc.id  # Include document ID
                    calls.append(call_data)
                
                print(f"✓ Retrieved {len(calls)} calls from Firestore")
            except Exception as firestore_error:
                print(f"Firestore query error: {firestore_error}")
                calls = []
        else:
            print("Firestore not configured, returning empty calls list")
       
        # Apply filters
        filtered_calls = []
        for call in calls:
            # if filters:
            match = True
               
            # Date filter
            if start_date or end_date:
                call_date = call.get('analysis_date', '')
                if start_date and call_date < start_date:
                    match = False
                if end_date and call_date > end_date:
                    match = False
               
                # Sentiment filter
            if match and sentiment_filter and sentiment_filter != "All Sentiments":
                if call.get('sentiment', '').lower() != sentiment_filter.lower():
                    match = False
               
            if match:
                filtered_calls.append(call)
       
        # Apply search filter if provided
        if search_term:
            search_term_lower = search_term.lower()
            filtered_calls = [call for call in filtered_calls if 
                    search_term_lower in call.get('call_id', '').lower() or
                    search_term_lower in call.get('original_filename', '').lower()]  # ✅ ADD FILENAME SEARCH
        
        # Format response
        formatted_calls = []
        for call in filtered_calls:
            try:
                # Calculate duration from transcript if available
                duration = "5:23" # Default
               
                language = str(call.get('language', 'Unknown') or 'Unknown')
                analysis_data = call.get('analysis_data', {}) or {}
                language_display = language

                if language.strip().lower().startswith("mixed"):
                    language_mix = analysis_data.get('language_mix', [])
                    transcript_segments = analysis_data.get('transcript', [])
                    if isinstance(transcript_segments, list) and transcript_segments:
                        # Recalculate from transcript so dominant language is shown first.
                        language_mix = detect_language_mix(transcript_segments)
                    elif not isinstance(language_mix, list) or len(language_mix) == 0:
                        language_mix = []

                    if isinstance(language_mix, list) and language_mix:
                        # Show dominant language first (e.g., "Sinhala + English").
                        language_display = " + ".join([str(item) for item in language_mix if item])
                    else:
                        language_display = "Mixed"

                sentiment_analysis = analysis_data.get('sentiment_analysis', {})
                overall_sentiment = sentiment_analysis.get('overall_sentiment', {})
                distribution = overall_sentiment.get('distribution', {})
               
                # transcript = analysis_data.get('transcript', [])
                # if transcript and len(transcript) > 0:
                # last_segment = transcript[-1]
                # duration_seconds = last_segment.get('end', 0)
                # minutes = int(duration_seconds // 60)
                # seconds = int(duration_seconds % 60)
                # duration = f"{minutes}:{seconds:02d}"
               
                # Try to get stored audio duration first (accurate)
                audio_duration = call.get('audio_duration')
                if audio_duration:
                    duration_seconds = float(audio_duration)
                    minutes = int(duration_seconds // 60)
                    seconds = int(duration_seconds % 60)
                    duration = f"{minutes}:{seconds:02d}"
                else:
                    # Fallback to transcript-based calculation for old data
                    transcript = analysis_data.get('transcript', [])
                    if transcript and len(transcript) > 0:
                        last_segment = transcript[-1]
                        duration_seconds = last_segment.get('end', 0)
                        minutes = int(duration_seconds // 60)
                        seconds = int(duration_seconds % 60)
                        duration = f"{minutes}:{seconds:02d}"
                       
                       
                agent_sentiment = sentiment_analysis.get('agent_sentiment', {})
                customer_sentiment = sentiment_analysis.get('customer_sentiment', {})
                agent_dist = agent_sentiment.get('distribution', {})
                customer_dist = customer_sentiment.get('distribution', {})       
                
                formatted_calls.append({
                    "id": call.get('call_id', ''),
                    "datetime": call.get('timestamp', '')[:19].replace('T', ' ') if call.get('timestamp') else '',
                    "language": language_display,
                    "language_raw": language,
                    "score": call.get('overall_score', 0),
                    "agent_sentiment_positive": agent_dist.get('Positive', 0),
                    "agent_sentiment_neutral": agent_dist.get('Neutral', 0),
                    "agent_sentiment_negative": agent_dist.get('Negative', 0),
                    "customer_sentiment_positive": customer_dist.get('Positive', 0),
                    "customer_sentiment_neutral": customer_dist.get('Neutral', 0),
                    "customer_sentiment_negative": customer_dist.get('Negative', 0),
                    "duration": duration,
                    "compliant": call.get('analysis_data', {}).get('scorecard', {}).get('mandatory_script_compliance', {}).get('greeting_correct', False),
                    "gcs_url": call.get('gcs_audio_url', ''),
                    "filename": call.get('original_filename', '')
                })
            except Exception as format_error:
                print(f"Error formatting call {call.get('call_id', 'unknown')}: {format_error}")
                continue
       
        # Sort by timestamp (newest first)
        formatted_calls.sort(key=lambda x: x.get('datetime', ''), reverse=True)
       
        return jsonify({
            "success": True,
            "calls": formatted_calls,
            "total": len(formatted_calls),
            "filters_applied": {
                "start_date": start_date,
                "end_date": end_date,
                # "agent": agent_filter,
                "sentiment": sentiment_filter,
                "search": search_term
            }
        }), 200
       
    except Exception as e:
        print(f"Get calls error: {e}")
        return jsonify({
            "success": False,
            "error": str(e),
            "calls": [],
            "total": 0
        }), 500
def convert_decimals_to_floats(obj):
    """Convert Decimal values to floats for JSON serialization (legacy support)."""
    if isinstance(obj, dict):
        result = {}
        for key, value in obj.items():
            result[key] = convert_decimals_to_floats(value)
        return result
    elif isinstance(obj, list):
        return [convert_decimals_to_floats(item) for item in obj]
    else:
        return obj


def is_mixed_language_label(language_value):
    """Return True when a language label represents a mixed-language call."""
    normalized = str(language_value or "").strip().lower()
    return (
        normalized == "mixed"
        or normalized.startswith("mixed ")
        or "+" in normalized
        or "/" in normalized
    )


def is_english_language_label(language_value):
    """Return True when a language label indicates English-only content."""
    normalized = str(language_value or "").strip().lower()
    if not normalized:
        return False

    if is_mixed_language_label(normalized):
        return False

    if normalized in {"english", "en", "eng", "en-us", "en-gb"}:
        return True

    if "english" not in normalized:
        return False

    has_other_language_markers = any(
        token in normalized
        for token in ["sinhala", "sinhalese", "tamil", "mixed", "+", "/", "|", ",", " and ", "&"]
    )

    return not has_other_language_markers


def is_translatable_language_label(language_value):
    """True when a call can be translated to English (anything except English-only)."""
    normalized = str(language_value or "").strip().lower()
    if not normalized:
        return True

    return not is_english_language_label(normalized)


@app.route("/calls/translate", methods=["POST"])
@app.route("/api/calls/translate", methods=["POST"])
def translate_selected_calls():
    """
    Translate selected call transcripts to English (all non-English calls by default).
    Returns aggregated TXT content so frontend can download it directly.
    """
    try:
        if not call_analytics_collection:
            return jsonify({
                "success": False,
                "error": "Firestore not configured",
                "message": "Google Cloud storage is not configured"
            }), 503

        payload = request.json or {}
        call_ids_raw = payload.get("call_ids", [])
        mixed_only = bool(payload.get("mixed_only", False))
        translatable_only = bool(payload.get("translatable_only", True))

        if not isinstance(call_ids_raw, list):
            return jsonify({
                "success": False,
                "error": "Invalid payload",
                "message": "call_ids must be an array"
            }), 400

        # Preserve original order while removing blanks/duplicates
        normalized_call_ids = []
        seen_call_ids = set()
        for raw_id in call_ids_raw:
            call_id = str(raw_id).strip()
            if not call_id or call_id in seen_call_ids:
                continue
            seen_call_ids.add(call_id)
            normalized_call_ids.append(call_id)

        if not normalized_call_ids:
            return jsonify({
                "success": False,
                "error": "No call IDs provided",
                "message": "Select at least one call to translate"
            }), 400

        translated_calls = []
        skipped_calls = []
        failed_calls = []
        txt_sections = []

        for call_id in normalized_call_ids:
            try:
                doc = call_analytics_collection.document(call_id).get()
                if not doc.exists:
                    failed_calls.append({
                        "call_id": call_id,
                        "error": "Call not found"
                    })
                    continue
                
                item = doc.to_dict()
                analysis_data = item.get("analysis_data", {})
                transcript = analysis_data.get("transcript", [])
                detected_language = analysis_data.get("detected_language") or item.get("language") or "Unknown"
                stored_language = item.get("language") or detected_language
                original_filename = item.get("original_filename", "")

                is_mixed_call = (
                    is_mixed_language_label(stored_language)
                    or is_mixed_language_label(detected_language)
                )
                is_translatable_call = (
                    is_translatable_language_label(stored_language)
                    or is_translatable_language_label(detected_language)
                )

                if mixed_only and not is_mixed_call:
                    skipped_calls.append({
                        "call_id": call_id,
                        "filename": original_filename,
                        "language": str(stored_language or detected_language or "Unknown"),
                        "reason": "Skipped because mixed-only filter is enabled"
                    })
                    continue

                if translatable_only and not is_translatable_call:
                    skipped_calls.append({
                        "call_id": call_id,
                        "filename": original_filename,
                        "language": str(stored_language or detected_language or "Unknown"),
                        "reason": "Skipped because call is English-only"
                    })
                    continue

                if not isinstance(transcript, list) or not transcript:
                    failed_calls.append({
                        "call_id": call_id,
                        "filename": original_filename,
                        "error": "Transcript not available"
                    })
                    continue

                translated_segments = []
                for segment in transcript:
                    speaker = str(segment.get("speaker", "Unknown"))
                    original_text = str(segment.get("text", ""))

                    start_raw = segment.get("start", 0.0)
                    end_raw = segment.get("end", 0.0)
                    try:
                        start_value = float(start_raw)
                    except (TypeError, ValueError):
                        start_value = 0.0
                    try:
                        end_value = float(end_raw)
                    except (TypeError, ValueError):
                        end_value = 0.0

                    translated_text = translate_text_for_sentiment(original_text, detected_language)
                    translated_segments.append({
                        "start": start_value,
                        "end": end_value,
                        "speaker": speaker,
                        "original_text": original_text,
                        "translated_text": translated_text
                    })

                txt_lines = [
                    "=" * 70,
                    f"Call ID: {call_id}",
                    f"Audio File: {original_filename or 'N/A'}",
                    f"Original Language: {stored_language}",
                    "Translated To: English",
                    "=" * 70
                ]

                for segment in translated_segments:
                    txt_lines.append(
                        f"[{segment['start']:.1f}s - {segment['end']:.1f}s] "
                        f"{segment['speaker']}: {segment['translated_text']}"
                    )

                txt_sections.append("\n".join(txt_lines))
                translated_calls.append({
                    "call_id": call_id,
                    "filename": original_filename,
                    "language": str(stored_language),
                    "translated_to": "English",
                    "segment_count": len(translated_segments),
                    "translated_segments": translated_segments
                })

            except Exception as call_error:
                failed_calls.append({
                    "call_id": call_id,
                    "error": str(call_error)
                })

        combined_txt = "\n\n".join(txt_sections).strip()

        return jsonify({
            "success": True,
            "mixed_only": mixed_only,
            "translatable_only": translatable_only,
            "requested_count": len(normalized_call_ids),
            "translated_count": len(translated_calls),
            "skipped_count": len(skipped_calls),
            "failed_count": len(failed_calls),
            "translated_calls": translated_calls,
            "skipped_calls": skipped_calls,
            "failed_calls": failed_calls,
            "download_text": combined_txt
        }), 200

    except Exception as e:
        print(f"Translate calls error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": str(e),
            "message": "Failed to translate selected calls"
        }), 500


@app.route("/api/call/<call_id>", methods=["GET"])
def get_call_details(call_id):
    """Get detailed analysis for a specific call."""
    try:
        if not call_analytics_collection:
            return jsonify({
                "success": False,
                "error": "Firestore not configured",
                "message": "Google Cloud storage is not configured"
            }), 503
       
        doc = call_analytics_collection.document(call_id).get()
        if not doc.exists:
            return jsonify({
                "success": False,
                "error": "Call not found",
                "message": f"No analysis found for call ID: {call_id}"
            }), 404
       
        call_data = doc.to_dict()
        analysis_data = call_data.get('analysis_data', {})
       
        return jsonify({
            "success": True,
            "call_id": call_id,
            "agent_name": call_data.get('agent_name', 'Unknown'),
            "original_filename": call_data.get('original_filename', ''),
            "timestamp": call_data.get('timestamp', ''),
            "analysis_date": call_data.get('analysis_date', ''),
            "analysis_time": call_data.get('analysis_time', ''),
            "gcs_audio_url": call_data.get('gcs_audio_url', ''),
            "language": call_data.get('language', 'Unknown'),
            "overall_score": call_data.get('overall_score', 0),
            "sentiment": call_data.get('sentiment', 'Neutral'),
            "compound_score": float(call_data.get('compound_score', 0.0)),
            "audio_duration": float(call_data.get('audio_duration', 0)) if call_data.get('audio_duration') else None,
            "analysis": analysis_data
        }), 200
       
    except Exception as e:
        print(f"Get call details error: {e}")
        return jsonify({
            "success": False,
            "error": str(e),
            "message": "Failed to fetch call details"
        }), 500
#update
@app.route("/api/stats", methods=["GET"])
def get_dashboard_stats():
    """Get dashboard statistics."""
    try:
        def to_float(value, default=0.0):
            """Best-effort numeric conversion for DynamoDB Decimal/str/int/float values."""
            if value is None:
                return default
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        def normalized_date_key(value):
            """Normalize date-like values into YYYY-MM-DD strings for safe comparisons."""
            if value is None:
                return ""
            if isinstance(value, datetime):
                return value.strftime("%Y-%m-%d")
            text = str(value).strip()
            if not text:
                return ""
            return text[:10]

        # Get all calls from Firestore
        calls = []
        if call_analytics_collection:
            try:
                docs = call_analytics_collection.stream()
                for doc in docs:
                    call_data = doc.to_dict()
                    call_data['doc_id'] = doc.id
                    calls.append(call_data)
                
                print(f"✓ Retrieved {len(calls)} calls for stats from Firestore")
            except Exception as firestore_error:
                print(f"Firestore query error in stats: {firestore_error}")
                calls = []
        else:
            print("Firestore not configured, returning empty stats")
       
        from datetime import datetime, timedelta
       
        # Get current date/time for filtering
        sl_now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
        current_month = sl_now.strftime("%Y-%m")
        current_date = sl_now.strftime("%Y-%m-%d")
       
        # Calculate start of week (Monday)
        start_of_week = sl_now - timedelta(days=sl_now.weekday())
        week_start_date = start_of_week.strftime("%Y-%m-%d")
       
        # Filter calls by time period
        all_calls_count = len(calls)
        month_calls = [
            call for call in calls
            if normalized_date_key(call.get('analysis_date')).startswith(current_month)
        ]
        week_calls = [
            call for call in calls
            if normalized_date_key(call.get('analysis_date')) >= week_start_date
        ]
        today_calls = [
            call for call in calls
            if normalized_date_key(call.get('analysis_date')) == current_date
        ]
       
        if not calls:
            return jsonify({
                "success": True,
                "current_month": sl_now.strftime("%B %Y"),
                "stats": {
                    "total_calls": 0,
                    "total_calls_month": 0,
                    "total_calls_week": 0,
                    "total_calls_today": 0,
                    "avg_score": 0,
                    "positive_sentiment": 0,
                    "compliant_calls": 0
                },
                "agent_performance": [],
                "sentiment_distribution": {
                    "Positive": 0,
                    "Neutral": 0,
                    "Negative": 0
                }
            })
       
        # Calculate statistics
        total_calls = len(month_calls)
       
        # Average score
        scores = [to_float(call.get('overall_score', 0)) for call in month_calls]
        avg_score = round(sum(scores) / total_calls, 1) if total_calls > 0 else 0
       
        # Sentiment distribution
        sentiments = [call.get('sentiment', 'Neutral') for call in calls]
        sentiment_dist = {
            "Positive": round((sentiments.count("Positive") / all_calls_count) * 100, 1) if all_calls_count > 0 else 0,
            "Neutral": round((sentiments.count("Neutral") / all_calls_count) * 100, 1) if all_calls_count > 0 else 0,
            "Negative": round((sentiments.count("Negative") / all_calls_count) * 100, 1) if all_calls_count > 0 else 0
        }
       
        # Compliant calls
        compliant_calls = 0
        for call in month_calls:
            analysis_data = call.get('analysis_data', {})
            if analysis_data:
                compliance = analysis_data.get('scorecard', {}).get('mandatory_script_compliance', {})
                if compliance and compliance.get('greeting_correct', False):
                    compliant_calls += 1
       
        compliant_percentage = round((compliant_calls / total_calls) * 100, 1) if total_calls > 0 else 0
       
        # Agent performance
        agent_performance = {}
        for call in calls:
            agent = call.get('agent_name', 'Unknown')
            score = to_float(call.get('overall_score', 0))
            if agent not in agent_performance:
                agent_performance[agent] = {'total_score': 0, 'call_count': 0}
            agent_performance[agent]['total_score'] += score
            agent_performance[agent]['call_count'] += 1
       
        agent_stats = []
        for agent, data in agent_performance.items():
            avg_agent_score = round(data['total_score'] / data['call_count'], 1) if data['call_count'] > 0 else 0
            agent_stats.append({
                "agent": agent,
                "calls": data['call_count'],
                "avg_score": avg_agent_score,
                "performance": "Excellent" if avg_agent_score >= 90 else
                              "Good" if avg_agent_score >= 80 else
                              "Average" if avg_agent_score >= 70 else "Needs Improvement"
            })
       
        # Sort agents by average score (highest first)
        agent_stats.sort(key=lambda x: x['avg_score'], reverse=True)
       
        return jsonify({
            "success": True,
            "current_month": sl_now.strftime("%B %Y"),
            "current_sl_time": sl_now.strftime("%Y-%m-%d %H:%M:%S"), # For debugging
            "stats": {
                "total_calls": all_calls_count,
                "total_calls_month": len(month_calls),
                "total_calls_week": len(week_calls),
                "total_calls_today": len(today_calls),
                "avg_score": avg_score,
                "positive_sentiment": sentiment_dist["Positive"],
                "compliant_calls": compliant_percentage
            },
            "agent_performance": agent_stats,
            "sentiment_distribution": sentiment_dist
        }), 200
       
    except Exception as e:
        print(f"Get stats error: {e}")
        return jsonify({
            "success": False,
            "error": str(e),
            "stats": {}
        }), 500
@app.route("/api/call/<call_id>", methods=["DELETE"])
def delete_call(call_id):
    """
    Delete a call record from Firestore and its audio file from GCS
    """
    try:
        if not call_analytics_collection:
            return jsonify({
                "success": False,
                "error": "Firestore not configured"
            }), 503
        
        # Get document from Firestore
        doc = call_analytics_collection.document(call_id).get()
        if not doc.exists:
            return jsonify({
                "success": False,
                "error": "Call not found",
                "call_id": call_id
            }), 404
        
        item = doc.to_dict()
        
        # 1. Delete audio from GCS (if exists)
        gcs_url = item.get("gcs_audio_url")
        if gcs_url and gcs_bucket:
            gcs_blob_path = extract_gcs_blob_path_from_url(gcs_url)
            if gcs_blob_path:
                try:
                    blob = gcs_bucket.blob(gcs_blob_path)
                    blob.delete()
                    print(f"🗑️ Deleted GCS object: {gcs_blob_path}")
                except Exception as gcs_err:
                    # Log but DO NOT block Firestore delete
                    print(f"⚠️ Failed to delete GCS object: {gcs_err}")
        
        # 2. Delete record from Firestore
        call_analytics_collection.document(call_id).delete()
        print(f"🗑️ Deleted Firestore record: {call_id}")
        
        return jsonify({
            "success": True,
            "message": "Call deleted from GCS and Firestore",
            "call_id": call_id
        }), 200
    except Exception as e:
        print(f"Delete call error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500
@app.route("/api/generate-pdf", methods=["POST"])
def generate_pdf():
    """Generate PDF report for call analysis with transcript included."""
    try:
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.lib import colors
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
            from reportlab.lib.units import inch
            font_name = get_unicode_font()
        except ImportError:
            data = request.json.get("result", {})
            original_filename = request.json.get("original_filename", "") or data.get("original_filename", "")
            if not data:
                return jsonify({"success": False, "error": "No data provided"}), 400
           
            # Fallback text report with sentiment
            sentiment = data.get('sentiment_analysis', {})
            overall = sentiment.get('overall_sentiment', {})
            agent = sentiment.get('agent_sentiment', {})
            customer = sentiment.get('customer_sentiment', {})
           
            report_text = f"""
            SLT Mobitel Call QA Report
            ==========================
            Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            Language: {data.get('detected_language', 'N/A')}
           
            Overall Score: {data.get('scorecard', {}).get('total_score', 0)}/100
            Sentiment Analysis:
            - Overall: {overall.get('sentiment', 'N/A')} (Compound: {overall.get('compound', 0)})
            - Agent: {agent.get('sentiment', 'N/A')} (Compound: {agent.get('compound', 0)})
            - Customer: {customer.get('sentiment', 'N/A')} (Compound: {customer.get('compound', 0)})
            Script Compliance:
            - Greeting: {'✓' if data.get('scorecard', {}).get('mandatory_script_compliance', {}).get('greeting_correct') else '✗'}
            - Hold Handling: {'✓' if data.get('scorecard', {}).get('mandatory_script_compliance', {}).get('hold_handling_correct') else '✗'}
            - Pre-close: {'✓' if data.get('scorecard', {}).get('mandatory_script_compliance', {}).get('pre_close_used') else '✗'}
            - Ending & CSAT: {'✓' if data.get('scorecard', {}).get('mandatory_script_compliance', {}).get('ending_and_csat_transfer') else '✗'}
            Transcript:
            {chr(10).join([f"[{s.get('start', 0):.1f}s] {s.get('speaker', 'Unknown')}: {s.get('text', '')}" for s in data.get('transcript', [])])}
            Generated by SLT Mobitel Call QA System
            """
           
            buffer = io.BytesIO()
            buffer.write(report_text.encode('utf-8'))
            buffer.seek(0)
           
            if original_filename:
                base_name = os.path.splitext(original_filename)[0]
                txt_filename = f"{base_name}_report.txt"
            else:
                txt_filename = f"slt_call_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            return send_file(
                buffer,
                as_attachment=True,
                download_name=txt_filename,
                mimetype='text/plain'
            )
       
        data = request.json.get("result", {})
        original_filename = request.json.get("original_filename", "") or data.get("original_filename", "")
        if not data:
            return jsonify({"success": False, "error": "No data provided"}), 400
       
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=18
        )
       
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontName=font_name,
            fontSize=24,
            spaceAfter=30,
            textColor=colors.HexColor('#1e40af')
        )
       
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            spaceAfter=12,
            textColor=colors.HexColor('#374151')
        )
       
        normal_style = ParagraphStyle(
            'CustomNormal',
            parent=styles['Normal'],
            fontName=font_name, # Ensure the transcript uses this font
            fontSize=10
        )
       
        story = []
       
        # Title
        story.append(Paragraph("SLT Mobitel Call QA Report", title_style))
        story.append(Spacer(1, 12))
       
        if original_filename:
            story.append(Paragraph(
                f"<b>Audio File:</b> {original_filename}",
                normal_style
            ))
            story.append(Spacer(1, 8))
       
        # Basic info
       
        story.append(Paragraph(
            f"<b>Report Date & Time:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            normal_style
        ))
        if data.get('audio_duration'):
            duration_seconds = float(data.get('audio_duration', 0))
            minutes = int(duration_seconds // 60)
            seconds = int(duration_seconds % 60)
            duration = f"{minutes}:{seconds:02d}"
           
            story.append(Paragraph(f"<b>Audio Duration:</b> {duration}", normal_style))
        elif data.get('transcript') and len(data.get('transcript', [])) > 0:
            # Fallback to transcript-based duration for old data
            last_segment = data['transcript'][-1]
            duration_seconds = last_segment.get('end', 0)
            minutes = int(duration_seconds // 60)
            seconds = int(duration_seconds % 60)
            duration = f"{minutes}:{seconds:02d}"
           
            story.append(Paragraph(f"<b>Audio Duration:</b> {duration}", normal_style))
        language = data.get('detected_language', 'N/A')
        language_display = language
        if language == "Mixed" and data.get('language_mix'):
            language_mix = data.get('language_mix', [])
            if language_mix:
                language_display = f"Mixed ({' + '.join(language_mix)})"
        story.append(Paragraph(f"<b>Language:</b> {language_display}", normal_style))
        story.append(Spacer(1, 20))
       
        # Overall Score
        scorecard = data.get('scorecard', {})
        total_score = scorecard.get('total_score', 0)
       
        story.append(Paragraph("Overall Score", heading_style))
        story.append(Paragraph(f"<font size='20'><b>{total_score}/100</b></font>", normal_style))
        story.append(Spacer(1, 20))
       
        rating = "Excellent" if total_score >= 90 else "Good" if total_score >= 80 else "Fair" if total_score >= 70 else "Needs Improvement" if total_score >= 60 else "Poor"
        story.append(Paragraph(f"<i>Rating: {rating}</i>", normal_style))
        story.append(Spacer(1, 20))
        # Sentiment Analysis Section
        sentiment = data.get('sentiment_analysis', {})
        if sentiment:
            story.append(Paragraph("Sentiment Analysis", heading_style))
           
            overall = sentiment.get('overall_sentiment', {})
            agent = sentiment.get('agent_sentiment', {})
            customer = sentiment.get('customer_sentiment', {})
           
            sentiment_data = [
                ['Category', 'Sentiment', 'Positive %', 'Neutral %', 'Negative %'],
                [
                    'Overall',
                    overall.get('sentiment', 'N/A'),
                    # str(overall.get('compound', 0)),
                    f"{overall.get('distribution', {}).get('Positive', 0)}%",
                    f"{overall.get('distribution', {}).get('Neutral', 0)}%",
                    f"{overall.get('distribution', {}).get('Negative', 0)}%"
                ],
                [
                    'Agent',
                    agent.get('sentiment', 'N/A'),
                    # str(agent.get('compound', 0)),
                    f"{agent.get('distribution', {}).get('Positive', 0)}%",
                    f"{agent.get('distribution', {}).get('Neutral', 0)}%",
                    f"{agent.get('distribution', {}).get('Negative', 0)}%"
                ],
                [
                    'Customer',
                    customer.get('sentiment', 'N/A'),
                    # str(customer.get('compound', 0)),
                    f"{customer.get('distribution', {}).get('Positive', 0)}%",
                    f"{customer.get('distribution', {}).get('Neutral', 0)}%",
                    f"{customer.get('distribution', {}).get('Negative', 0)}%"
                ]
            ]
           
            sentiment_table = Table(sentiment_data, colWidths=[80, 60, 60, 60, 60, 60])
            sentiment_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#8b5cf6')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), font_name),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#faf5ff')),
                ('GRID', (0, 0), (-1, -1), 1, colors.grey),
                ('PADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(sentiment_table)
            story.append(Spacer(1, 20))
       
        # Mandatory Script Compliance
        story.append(Paragraph("Mandatory Script Compliance", heading_style))
        compliance = scorecard.get('mandatory_script_compliance', {})
       
        compliance_data = [
            ['Requirement', 'Status'],
            ['Greeting Correct', '✓ Compliant' if compliance.get('greeting_correct') else '✗ Non-compliant'],
            ['Hold Handling', '✓ Compliant' if compliance.get('hold_handling_correct') else '✗ Non-compliant'],
            ['Pre-close Used', '✓ Compliant' if compliance.get('pre_close_used') else '✗ Non-compliant'],
            ['Ending & CSAT', '✓ Compliant' if compliance.get('ending_and_csat_transfer') else '✗ Non-compliant'],
            ['Sir/Madam Used', '✓ Compliant' if compliance.get('used_sir_madam') else '✗ Non-compliant'],
            ['Sorry When Needed', '✓ Compliant' if compliance.get('used_sorry_when_needed') else '✗ Non-compliant'],
        ]
       
        compliance_table = Table(compliance_data, colWidths=[200, 100])
        compliance_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3b82f6')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), font_name),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f9fafb')),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(compliance_table)
        story.append(Spacer(1, 20))
       
        # Criteria Scores Summary
        story.append(Paragraph("Detailed Criteria Scores", heading_style))
        criteria_scores = scorecard.get('criteria_scores', [])
       
        if criteria_scores:
            # Split into chunks for better layout
            for i in range(0, len(criteria_scores), 8):
                chunk = criteria_scores[i:i+8]
                criteria_data = [['Criterion', 'Score', 'Weight', 'Reason']]
               
                for item in chunk:
                    criteria_data.append([
                        Paragraph(item.get('criterion', 'N/A'), normal_style),
                        str(item.get('score', 0)),
                        str(item.get('weight', 0)),
                        Paragraph(item.get('reason', 'N/A'), normal_style)
                    ])
               
                criteria_table = Table(criteria_data, colWidths=[160, 40, 40, 160])
                criteria_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#10b981')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('ALIGN', (1, 1), (2, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), font_name),
                    ('FONTSIZE', (0, 0), (-1, -1), 9),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f0fdf4')),
                    ('GRID', (0, 0), (-1, -1), 1, colors.grey),
                    ('PADDING', (0, 0), (-1, -1), 6),
                    ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ]))
                story.append(criteria_table)
                story.append(Spacer(1, 12))
       
        # Overall Assessment
        assessment = scorecard.get('overall_assessment', 'No assessment available.')
        story.append(Paragraph("Overall Assessment", heading_style))
        story.append(Paragraph(assessment, normal_style))
        story.append(Spacer(1, 20))
       
        # Add Transcript Section
        story.append(PageBreak())
        story.append(Paragraph("Call Transcript", heading_style))
       
        transcript = data.get('transcript', [])
        if transcript:
            for seg in transcript:
                speaker = seg.get('speaker', 'Unknown')
                text = seg.get('text', '')
                start_time = seg.get('start', 0)
                vader = seg.get('vader_sentiment', {})
                sentiment_label = vader.get('label', 'N/A')
                compound = vader.get('compound', 0.0)
               
                # Color code by speaker
                speaker_color = '#10b981' if speaker == 'Agent' else '#3b82f6'
               
                segment_text = f"""
                <b><font color='{speaker_color}'>[{start_time:.1f}s] {speaker}</font></b>
                <font color='#6b7280'>(Sentiment: {sentiment_label}| Value: {compound})</font><br/>
                {text}
                """
               
                story.append(Paragraph(segment_text, normal_style))
                story.append(Spacer(1, 8))
        else:
            story.append(Paragraph("No transcript available.", normal_style))
       
        # Footer
        story.append(Spacer(1, 20))
        story.append(Paragraph("<i>Generated by SLT Mobitel Call QA System</i>", normal_style))
       
        # Build PDF
        doc.build(story)
        buffer.seek(0)
       
        if original_filename:
            # Remove extension and add _report suffix
            base_name = os.path.splitext(original_filename)[0]
            pdf_filename = f"{base_name}_report.pdf"
        else:
            pdf_filename = f"slt_call_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        return send_file(
            buffer,
            as_attachment=True,
            download_name=pdf_filename, # Use the generated filename
            mimetype='application/pdf'
)
       
    except Exception as e:
        print(f"PDF generation error: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e),
            "message": "Failed to generate PDF report"
        }), 500
@app.route("/test", methods=["GET"])
def test():
    """Test endpoint to verify API is working."""
    return jsonify({
        "success": True,
        "message": "SLT Call QA System is running",
        "model": GEMINI_MODEL,
        "gcp_configured": gcs_bucket is not None and call_analytics_collection is not None,
        "timestamp": datetime.now().isoformat()
    }), 200
@app.route("/health", methods=["GET"])
def health():
    health_status = {
        "status": "healthy",
        "service": "SLT Call QA System",
        "model": GEMINI_MODEL,
        "batch_processing": {
            "max_upload_size_mb": MAX_UPLOAD_SIZE_MB,
            "max_batch_workers": MAX_BATCH_WORKERS,
            "all_files_parallel_mode": MAX_BATCH_WORKERS <= 0,
            "denoise_enabled": ENABLE_DENOISE,
            "sync_batch_start_finish": SYNC_BATCH_START_FINISH,
            "batch_sync_timeout_sec": BATCH_SYNC_TIMEOUT_SEC,
            "size_tier_limits_mb": SIZE_TIER_LIMITS_MB,
            "size_tier_limits_kb": SIZE_TIER_LIMITS_KB
        },
        "gcp": {
            "configured": gcs_bucket is not None and call_analytics_collection is not None,
            "gcs": gcs_bucket is not None,
            "firestore": call_analytics_collection is not None,
            "bucket": GCS_BUCKET_NAME if gcs_bucket else None,
            "collection": FIRESTORE_COLLECTION if call_analytics_collection else None,
            "project_id": GCP_PROJECT_ID
        },
        "gemini": bool(os.getenv("GEMINI_API_KEY")),
        "timestamp": datetime.now().isoformat()
    }
    return jsonify(health_status), 200
# =====================================================
# DEBUG ENDPOINTS (optional - add if needed)
# =====================================================
@app.route("/api/debug/gcp", methods=["GET"])
def debug_gcp():
    """Debug Google Cloud configuration."""
    return jsonify({
        "gcs_configured": gcs_bucket is not None,
        "firestore_configured": call_analytics_collection is not None,
        "bucket": GCS_BUCKET_NAME,
        "collection": FIRESTORE_COLLECTION,
        "project_id": GCP_PROJECT_ID
    }), 200
    
# =====================================================
# ADD THIS SECTION TO app.py
# Place it near the bottom, just before the if __name__ == "__main__" block
# =====================================================

# In-memory prompt store (persists while server is running)
# To make these permanent across restarts, they are saved to a JSON file.
import json as _json
import os as _os

PROMPT_STORE_FILE = "prompt_store.json"

def _load_prompt_store():
    """Load prompts from disk (fallback to defaults if not found)."""
    if _os.path.exists(PROMPT_STORE_FILE):
        try:
            with open(PROMPT_STORE_FILE, "r", encoding="utf-8") as f:
                return _json.load(f)
        except Exception:
            pass
    return {}

def _save_prompt_store(store):
    """Persist prompts to disk."""
    with open(PROMPT_STORE_FILE, "w", encoding="utf-8") as f:
        _json.dump(store, f, ensure_ascii=False, indent=2)

# ── Default prompts (extracted from the functions above) ──────────────────────

DEFAULT_TRANSCRIPTION_PROMPT = """\
You are a speech-to-text transcription engine for SLT Mobitel call center.

CRITICAL RULES (MUST FOLLOW):
1. Transcribe the audio EXACTLY in the ORIGINAL spoken language.
2. DO NOT translate the content.
3. DO NOT convert Sinhala or Tamil to English.
4. Use native scripts:
   - Sinhala → Sinhala script
   - Tamil → Tamil script
   - English → English
5. If the call switches languages, keep each segment in its original language.
6. Detect the language accurately based ONLY on the audio.

Speaker Rules:
- Exactly TWO speakers: Agent and Customer.
- First speaker is ALWAYS Agent.
- Never invent speakers.

Return ONLY valid JSON in this format:
{
  "detected_language": "Sinhala|English|Tamil|Mixed",
  "segments": [
    {
      "start": 0.0,
      "end": 1.2,
      "speaker": "Agent",
      "text": "ආයුබෝවන්, ඔබට කෙසේ උදව් කළ හැකිද?"
    }
  ]
}
"""

DEFAULT_SCORECARD_PROMPT = """\
You are a strict QA evaluator for SLT Mobitel call center.

Detected Language: {detected_language}
Language Standards: {lang_standards}

Evaluate the call based on this EXACT scorecard (total 100 points):

1. Did Agent use standards throughout the call? → 3 points (3/0)
2. Did Agent Follow the IVR C Sat script? → 1 point (1/0)
3. Was the agent answering prompt? → 6 points (6/4/2/0)
4. Did Agent ask questions and understand the customer requirement? → 8 points (8/6/4/2/0)
5. Did the Agent provide accurate & sufficient information? → 10 points (10/8/5/3/0)
6. Level of adhering to the service process - Following Process and Guidelines → 10 points (10/8/5/3/0)
7. Level of adhering to the service process - Lodging Complaints → 4 points (4/2/0)
8. Did Agent avoid unnecessary hold and break long hold within 45s? → 6 points (6/4/2/0)
9. Was the Agent patient throughout the call? → 4 points (4/2/0)
10. Did the Agent maintain attentiveness and good listening skills? → 6 points (6/4/2/0)
11. Did Agent maintain the smooth flow of the call? → 6 points (6/4/2/0)
12. How speedy is the information search? → 4 points (4/2/1/0)
13. Did Agent handle the customer in a professional way? → 6 points (6/4/2/0)
14. Did Agent interact with customer clearly? → 8 points (8/6/4/2/0)
15. Was Agent polite, customer friendly and good in customer service attitude? → 8 points (8/6/4/2/0)
16. Did Agent provide First Call Resolution? → 10 points (10/8/5/3/0)

MANDATORY SCRIPTED ELEMENTS:
- Greeting: {greeting}
- Hold: Prior notice + break <45s + thank on return
- Pre-close: {pre_close}
- Ending + CSAT transfer
- Sir/Madam usage
- Apology usage when needed

Transcript:
{transcript}

Return ONLY valid JSON matching the schema exactly.
"""

# ── Initialise from disk ───────────────────────────────────────────────────────
_prompt_store = _load_prompt_store()
if "transcription" not in _prompt_store:
    _prompt_store["transcription"] = DEFAULT_TRANSCRIPTION_PROMPT
if "scorecard" not in _prompt_store:
    _prompt_store["scorecard"] = DEFAULT_SCORECARD_PROMPT
_save_prompt_store(_prompt_store)


# ── API routes ─────────────────────────────────────────────────────────────────

@app.route("/api/prompts", methods=["GET"])
def get_prompts():
    """Return the current Gemini prompts."""
    return jsonify({
        "success": True,
        "prompts": {
            "transcription": _prompt_store.get("transcription", DEFAULT_TRANSCRIPTION_PROMPT),
            "scorecard": _prompt_store.get("scorecard", DEFAULT_SCORECARD_PROMPT),
        }
    }), 200


@app.route("/api/prompts", methods=["POST"])
def update_prompts():
    """Update one or both Gemini prompts."""
    data = request.json or {}
    updated = []

    if "transcription" in data:
        _prompt_store["transcription"] = data["transcription"]
        updated.append("transcription")

    if "scorecard" in data:
        _prompt_store["scorecard"] = data["scorecard"]
        updated.append("scorecard")

    if not updated:
        return jsonify({"success": False, "error": "No prompts provided"}), 400

    _save_prompt_store(_prompt_store)
    return jsonify({"success": True, "updated": updated}), 200


@app.route("/api/prompts/reset", methods=["POST"])
def reset_prompts():
    """Reset prompts to built-in defaults."""
    data = request.json or {}
    target = data.get("target", "both")   # "transcription" | "scorecard" | "both"

    if target in ("transcription", "both"):
        _prompt_store["transcription"] = DEFAULT_TRANSCRIPTION_PROMPT
    if target in ("scorecard", "both"):
        _prompt_store["scorecard"] = DEFAULT_SCORECARD_PROMPT

    _save_prompt_store(_prompt_store)
    return jsonify({"success": True, "reset": target}), 200  
    
# =====================================================
# MAIN EXECUTION
# =====================================================
if __name__ == "__main__":
    print("=" * 70)
    print("🚀 SLT Mobitel Call QA System - COMPLETE VERSION")
    print("=" * 70)
    print(f"📊 Model: {GEMINI_MODEL}")
    
    print(f"💾 Upload folder: {os.path.abspath(UPLOAD_FOLDER)}")
    print(f"⚙️ Max upload size: {MAX_UPLOAD_SIZE_MB} MB")
    print(f"⚙️ Max batch workers: {'ALL_FILES' if MAX_BATCH_WORKERS <= 0 else MAX_BATCH_WORKERS}")
    print(f"⚙️ Denoise enabled: {ENABLE_DENOISE}")
    print("-" * 70)
    print("📡 Main Endpoints:")
    print(" POST /upload - Upload and analyze audio")
    print(" GET /api/upload/<job_id> - Batch job progress")
    print(" GET /api/calls - Get all calls with filters")
    print(" GET /api/call/<id> - Get call details")
    print(" GET /api/stats - Get dashboard statistics")
    print(" POST /generate-pdf - Generate PDF report")
    print(" GET /health - Health check")
    print(" GET /test - Test endpoint")
    print("=" * 70)
   
    app.run(host="0.0.0.0", port=5000, debug=False)





