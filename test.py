import json
import logging
import uuid
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import os
import yaml
from dotenv import load_dotenv
from datetime import datetime, timezone
import urllib.parse
from pymongo import MongoClient
import asyncio
from livekit.agents import JobContext, WorkerOptions, cli
from livekit.agents.llm import function_tool
from livekit.agents.voice import Agent, AgentSession, RunContext
from livekit.plugins import google, openai, silero
# Google Cloud TTS enums for encoding/sample rate
from google.cloud import texttospeech

try:
    from livekit.agents.voice import RoomInputOptions
except ImportError:
    RoomInputOptions = None
# Deepgram STT (commented out): using OpenAI Realtime API for STT+LLM instead
# from livekit.plugins.deepgram import STT
from flask import Flask, jsonify, request, make_response
from flask_cors import CORS 
from livekit import api
from livekit import rtc

# ----------------- Load YAML Prompt -----------------
with open("prompt.yaml", encoding="utf-8") as fh:
    loaded_data = yaml.safe_load(fh)
    SYSTEM_PROMPT: str = loaded_data.get("prompt")
    SYSTEM_GUARDRAILS : str = loaded_data.get("guardrails", "")

# ----------------- Logging & Environment -----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("goteleco-one")  # FIXED: Match agent name or use consistent naming

load_dotenv()
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "accounts_key.json"

LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# DEEPGRAM_API_KEY (commented out: using OpenAI Realtime for STT+LLM)
# DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")

if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
    raise RuntimeError("LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set as environment variables.")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY must be set as an environment variable (required for OpenAI Realtime API).")

# if not DEEPGRAM_API_KEY:
#     raise RuntimeError("DEEPGRAM_API_KEY must be set as an environment variable.")

# ---------------- MongoDB (env-driven) ----------------
MONGO_USER = os.getenv("MONGO_USER", "admin")
MONGO_PASS = os.getenv("MONGO_PASS", "AcmeaiPharma@123")
MONGO_HOST = os.getenv("MONGO_HOST", "203.0.113.10")
MONGO_PORT = int(os.getenv("MONGO_PORT", "27017"))
MONGO_DB = os.getenv("MONGO_DB", "ivr_db")
MONGO_AUTHDB = os.getenv("MONGO_AUTHDB", "admin")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "goteleco-1")

_u = urllib.parse.quote_plus(MONGO_USER)
_p = urllib.parse.quote_plus(MONGO_PASS)
MONGO_URI = f"mongodb://{_u}:{_p}@{MONGO_HOST}:{MONGO_PORT}/{MONGO_DB}?authSource={MONGO_AUTHDB}"

def _utcnow() -> datetime:
    """Timezone-aware UTC now (preferred over deprecated utcnow)."""
    return datetime.now(timezone.utc)

def _utc_iso(dt: Optional[datetime] = None) -> str:
    """ISO-8601 string with Z suffix (UTC)."""
    dt = dt or _utcnow()
    return dt.isoformat(timespec="seconds").replace("+00:00", "Z")

def _hms(total_seconds: int) -> str:
    """Format seconds to HH:MM:SS (hours can exceed 24)."""
    h, rem = divmod(total_seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def _build_transcript_from_history(session: AgentSession["UserData"]) -> List[Dict[str, Any]]:
    """Export full user/assistant turns from LiveKit history."""
    hist = session.history.to_dict()
    items = hist.get("items", [])
    transcript = []
    turn = 1
    for it in items:
        role = it.get("role")
        content = it.get("content")
        if role in ("user", "assistant") and content:
            transcript.append({
                "id": it.get("id"),
                "role": role,
                "text": content,
                "turn": turn,
            })
            turn += 1
    return transcript

def save_session_to_mongo(session: AgentSession["UserData"], room_name: str) -> Optional[str]:
    """Persist transcripts + SIP attributes including duration."""
    try:
        with MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000) as client:
            db = client[MONGO_DB]
            collection = db[MONGO_COLLECTION]

            started_dt = session.userdata.started_at_dt or _utcnow()
            ended_dt = _utcnow()
            duration_seconds = int((ended_dt - started_dt).total_seconds())

            doc = {
                "session_id": str(uuid.uuid4()),
                "room": {"name": room_name},
                "agent_identity": os.getenv("AGENT_IDENTITY"),
                "language_preference": session.userdata.language_preference.value,
                "sip": {
                    "attributes": session.userdata.sip_attrs or {},
                    "status": (session.userdata.sip_attrs or {}).get("sip.callStatus"),
                    "phoneNumber": (session.userdata.sip_attrs or {}).get("sip.phoneNumber"),
                    "callID": (session.userdata.sip_attrs or {}).get("sip.callID"),
                    "trunkID": (session.userdata.sip_attrs or {}).get("sip.trunkID"),
                    "trunkPhoneNumber": (session.userdata.sip_attrs or {}).get("sip.trunkPhoneNumber"),
                    "ruleID": (session.userdata.sip_attrs or {}).get("sip.ruleID"),
                },
                "transcript": _build_transcript_from_history(session),
                "started_at": _utc_iso(started_dt),
                "ended_at": _utc_iso(ended_dt),
                "duration": {
                    "seconds": duration_seconds,
                    "hms": _hms(duration_seconds),
                },
            }

            res = collection.insert_one(doc)
            logger.info(f"[Mongo] Insert OK, _id={res.inserted_id}")
            return str(res.inserted_id)
    except Exception as e:
        logger.error(f"[Mongo] Failed to save session: {e}")
        return None

# ---------------- Flask app for token generation ----------------
flask_app = Flask(__name__)
CORS(flask_app, resources={r"*": {"origins": "*"}})

@flask_app.route('/getToken', methods=['GET', 'OPTIONS'])
def get_token():
    if request.method == 'OPTIONS':
        response = make_response()
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Methods'] = 'GET,OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
        return response

    identity = request.args.get('identity', f"user-{uuid.uuid4()}")
    name = request.args.get('name', "User")
    room_name = request.args.get('room') or f"room-{uuid.uuid4().hex[:8]}"

    token = api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET) \
        .with_identity(identity) \
        .with_name(name) \
        .with_grants(api.VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True
        ))
    jwt = token.to_jwt()

    response = jsonify({"room": room_name, "token": jwt})
    response.headers['Access-Control-Allow-Origin'] = '*'
    return response

# --- Config Helper ---
CONFIG_PATH = "assistant_config.json"
DEFAULT_CONFIG = {
            "voice": "ar-XA-Chirp3-HD-Sulafat",
            "language": "ar-XA",
            "speed": 1.0,
            "prompt": SYSTEM_PROMPT,
            "temperature": 0.7,
            "guardrails": SYSTEM_GUARDRAILS,
        }
# --- Helpers ---
def load_config():
    if not os.path.exists(CONFIG_PATH):
        print("Config file not found. Using defaults.")
        return DEFAULT_CONFIG
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = f.read().strip()
            if not data:
                print("Config file empty, using defaults")
                return DEFAULT_CONFIG
            
            parsed = json.loads(data)
            if not parsed:
                print("Config file has no values. Using defaults.")
                return DEFAULT_CONFIG
            return {**DEFAULT_CONFIG, **parsed}
    except Exception as e:
        print(f"Error loading config: {e}")
        return DEFAULT_CONFIG

def save_config(config):
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)

# --- API: Get Current Config ---
@flask_app.route("/config", methods=["GET"])
def get_config():
    return jsonify(load_config())

# --- API: Update Config (Deploy to All Rooms) ---
@flask_app.route("/config", methods=["POST"])
def update_config():
    config_update = request.json
    current_config = load_config()

    # Update only the keys present in the incoming request
    for key, value in config_update.items():
        current_config[key] = value
    save_config(current_config)
    return jsonify({"status": "updated", "new_config": current_config})

# --- Temporary in-memory playground store ---
# Key = room_name, Value = test config
playground_sessions = {}

# --- Helper: Fetch config for a given room ---
def get_config_for_room(room_name):
    # If it's a playground room, use its temporary config
    if room_name in playground_sessions:
        return playground_sessions[room_name]
    # Else fall back to saved config.json
    return load_config()

# ----------------- Data Models -----------------
class Language(Enum):
    ENGLISH = "english"
    ARABIC = "arabic"

@dataclass
class Note:
    id: str
    role: str
    content: str
    timestamp: str
    language: Optional[str] = None

@dataclass
class UserData:
    ctx: Optional[JobContext] = None
    notes: List[Note] = field(default_factory=list)
    user_name: Optional[str] = None
    language_preference: Language = Language.ARABIC
    sip_attrs: Dict[str, str] = field(default_factory=dict)
    sip_active_event: asyncio.Event = field(default_factory=asyncio.Event)
    started_at: Optional[str] = None
    started_at_dt: Optional[datetime] = None
    greeted: bool = False  # New flag to track if greeting was sent

RunContext_T = RunContext[UserData]

# ----------------- STT Setup (commented out: OpenAI Realtime handles STT+LLM) -----------------
# stt = STT(
#     model="nova-3",
#     language="multi",
#     api_key=DEEPGRAM_API_KEY
# )

# ----------------- Acmevoice Agent -----------------
class AcmevoiceAgent(Agent):
    def __init__(self, config = None) -> None:
        
        if config is None:
            config = load_config()
        
        instructions = config.get("prompt", SYSTEM_PROMPT)
        guardrails = config.get('guardrails', SYSTEM_GUARDRAILS)
        
        if guardrails:
            instructions += f"\n\nGuardrails:\n{guardrails}"
        
        # OpenAI Realtime API for STT + LLM (modalities=["text"]); Google TTS for speech output
        super().__init__(
            instructions=instructions,
            # stt: not needed — OpenAI Realtime handles STT+LLM
            llm=openai.realtime.RealtimeModel(
                modalities=["text"],
                temperature=config.get("temperature", 0.8),
            ),
            tts=google.TTS(
                voice_name="hi-IN-Chirp3-HD-Laomedeia",
                language="hi-IN",
                # voice_name=config.get("voice", "ar-XA-Chirp3-HD-Sulafat"),
                # language=config.get("language", "ar-XA"),
                # speaking_rate=config.get("speed", 1.0),
                # audio_encoding=texttospeech.AudioEncoding.LINEAR16,
                # sample_rate=8000,
                # use_streaming=False,
            ),
            vad=silero.VAD.load(
                # activation_threshold=0.4,
                # min_silence_duration=0.2,
                # min_speech_duration=0.03,
                # prefix_padding_duration=0.3,
            ),
        )

    async def safe_say(self, text: Optional[str]) -> None:
        if not text:
            return
        if len(text.strip()) < 3:
            return
        await self.session.say(text)

    async def _set_language_directive(self, lang_pref: Language):
        chat_ctx = self.chat_ctx.copy()
        chat_ctx.items = [i for i in chat_ctx.items if not (i.role == "system" and "respond in" in i.content)]

        if lang_pref == Language.ARABIC:
            chat_ctx.add_message(role="system", content="You should now respond in Arabic.")
            self.tts.voice_name = "ar-XA-Chirp3-HD-Sulafat"
            self.tts.language = "ar-XA"
        else:
            chat_ctx.add_message(role="system", content="You should now respond in English.")
            self.tts.voice_name = "en-US-Chirp3-HD-Despina"
            self.tts.language = "en-US"

        await self.update_chat_ctx(chat_ctx)

    async def on_enter(self) -> None:
        # Check if greeting was already sent
        if self.session.userdata.greeted:
            logger.info("Greeting already sent, skipping on_enter greeting")
            return

        if self.session.userdata.sip_attrs:
            try:
                await asyncio.wait_for(self.session.userdata.sip_active_event.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                logger.warning("SIP callStatus did not become active within 5s; proceeding with greeting")
            await asyncio.sleep(0.5)

        chat_ctx = self.chat_ctx.copy()
        if not any(i.role == "system" for i in chat_ctx.items):
            chat_ctx.add_message(role="system", content=SYSTEM_PROMPT)
            await self.update_chat_ctx(chat_ctx)

        greet_default = "Hello! Welcome to acmefinance. I'm Acmevoice, your AI assistant. Would you like to continue in English or Arabic?"
        greet = load_config().get("greeting", greet_default)
        await self.safe_say(greet)
        if greet and greet.strip():
            chat_ctx.add_message(role="assistant", content=greet)
        await self.update_chat_ctx(chat_ctx)
        self.session.userdata.greeted = True  # Mark greeting as sent
        logger.info("Initial greeting sent")

    async def on_transcript(self, segment) -> None:
        ud = self.session.userdata
        lang_code = (segment.language or "").lower()
        transcript_text = (segment.text or "").strip()

        # Arabic: lang code "ar" or Arabic script \u0600-\u06FF
        if (lang_code.startswith("ar") or any("\u0600" <= c <= "\u06FF" for c in transcript_text)) and ud.language_preference != Language.ARABIC:
            ud.language_preference = Language.ARABIC
            await self._set_language_directive(Language.ARABIC)
            await self.safe_say("حسناً، سأتابع بالعربية.")
        elif lang_code.startswith("en") and ud.language_preference != Language.ENGLISH:
            ud.language_preference = Language.ENGLISH
            await self._set_language_directive(Language.ENGLISH)
            await self.safe_say("Sure, I'll continue in English.")

        try:
            await super().on_transcript(segment)
        except asyncio.CancelledError:
            logger.warning("on_transcript cancelled, cleaning up")
            raise
        except Exception as e:
            logger.error(f"Error in on_transcript: {e}")
            raise

# ----------------- Entrypoint -----------------
# async def entrypoint(ctx: JobContext):
#     try:
#         await ctx.connect()

#         # Load correct config (playground or saved)
#         config = get_config_for_room(ctx.room.name)
        
#         session = AgentSession[UserData](userdata=UserData(ctx=ctx))
#         session.userdata.started_at_dt = _utcnow()
#         session.userdata.started_at = _utc_iso(session.userdata.started_at_dt)

#         participant = await ctx.wait_for_participant()

#         if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
#             session.userdata.sip_attrs = dict(participant.attributes or {})
#             logger.info(f"[SIP:init] {session.userdata.sip_attrs}")
#             def g(k): return session.userdata.sip_attrs.get(k)
#             logger.info(
#                 "[SIP:init] phoneNumber=%s | callID=%s | callStatus=%s | trunkID=%s | trunkPhoneNumber=%s | ruleID=%s",
#                 g("sip.phoneNumber"), g("sip.callID"), g("sip.callStatus"),
#                 g("sip.trunkID"), g("sip.trunkPhoneNumber"), g("sip.ruleID"),
#             )
#         else:
#             logger.info(f"[SIP:init] First participant is not SIP (kind={participant.kind}); attributes={participant.attributes}")

#         @ctx.room.on("participant_attributes_changed")
#         def on_attrs_changed(changed_attributes: dict, p: rtc.Participant):
#             if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
#                 session.userdata.sip_attrs.update(changed_attributes or {})
#                 logger.info(f"[SIP:update] changed={changed_attributes} | callStatus={session.userdata.sip_attrs.get('sip.callStatus')}")

#         @ctx.room.on("disconnected")
#         def on_room_disconnected(reason: str):
#             logger.info(f"🔌 Agent received 'disconnected' event, reason: {reason}")

#         # FIXED: Flag to ensure shutdown hook only runs once
#         shutdown_executed = False

#         async def shutdown_hook(reason: str):
#             nonlocal shutdown_executed
#             # FIXED: Prevent duplicate execution
#             if shutdown_executed:
#                 logger.debug(f"Shutdown hook already executed, skipping (reason: {reason})")
#                 return
            
#             shutdown_executed = True
#             logger.info(f"Shutdown hook triggered, reason: {reason}")
#             try:
#                 inserted_id = save_session_to_mongo(session, ctx.room.name)
#                 if inserted_id:
#                     logger.info(f"Saved session to MongoDB, _id: {inserted_id}")
#             except Exception as e:
#                 logger.error(f"Failed to save session to MongoDB: {e}")

#         ctx.add_shutdown_callback(shutdown_hook)

#         await session.start(agent=AcmevoiceAgent(config = config), room=ctx.room)
#         # Removed session.generate_reply to avoid duplicate greeting
#         logger.info("Session started, waiting for user interaction")
#         # FIXED: Wait for session to close properly
#         await session.wait_closed()
#     except asyncio.CancelledError:
#         logger.warning("Entrypoint cancelled")
#         raise
#     except Exception as e:
#         logger.error(f"Error in entrypoint: {e}")
#         raise
#     # FIXED: Removed duplicate shutdown_hook call from finally block
#     # The ctx.add_shutdown_callback will handle shutdown properly
# ----------------- Entrypoint -----------------
async def entrypoint(ctx: JobContext):
    try:
        await ctx.connect()

        # Load correct config (playground or saved)
        config = get_config_for_room(ctx.room.name)
        
        session = AgentSession[UserData](userdata=UserData(ctx=ctx))
        session.userdata.started_at_dt = _utcnow()
        session.userdata.started_at = _utc_iso(session.userdata.started_at_dt)

        participant = await ctx.wait_for_participant()

        if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
            session.userdata.sip_attrs = dict(participant.attributes or {})
            logger.info(f"[SIP:init] {session.userdata.sip_attrs}")
            def g(k): return session.userdata.sip_attrs.get(k)
            logger.info(
                "[SIP:init] phoneNumber=%s | callID=%s | callStatus=%s | trunkID=%s | trunkPhoneNumber=%s | ruleID=%s",
                g("sip.phoneNumber"), g("sip.callID"), g("sip.callStatus"),
                g("sip.trunkID"), g("sip.trunkPhoneNumber"), g("sip.ruleID"),
            )
            if session.userdata.sip_attrs.get("sip.callStatus") == "active":
                session.userdata.sip_active_event.set()
        else:
            logger.info(f"[SIP:init] First participant is not SIP (kind={participant.kind}); attributes={participant.attributes}")

        @ctx.room.on("participant_attributes_changed")
        def on_attrs_changed(changed_attributes: dict, p: rtc.Participant):
            if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
                session.userdata.sip_attrs.update(changed_attributes or {})
                logger.info(f"[SIP:update] changed={changed_attributes} | callStatus={session.userdata.sip_attrs.get('sip.callStatus')}")
                if session.userdata.sip_attrs.get("sip.callStatus") == "active":
                    session.userdata.sip_active_event.set()

        @ctx.room.on("disconnected")
        def on_room_disconnected(reason: str):
            logger.info(f"🔌 Agent received 'disconnected' event, reason: {reason}")

        # Flag to ensure shutdown hook only runs once
        shutdown_executed = False

        async def shutdown_hook(reason: str):
            nonlocal shutdown_executed
            if shutdown_executed:
                logger.debug(f"Shutdown hook already executed, skipping (reason: {reason})")
                return
            
            shutdown_executed = True
            logger.info(f"Shutdown hook triggered, reason: {reason}")
            try:
                inserted_id = save_session_to_mongo(session, ctx.room.name)
                if inserted_id:
                    logger.info(f"Saved session to MongoDB, _id: {inserted_id}")
            except Exception as e:
                logger.error(f"Failed to save session to MongoDB: {e}")

        ctx.add_shutdown_callback(shutdown_hook)

        start_kwargs = {
            "agent": AcmevoiceAgent(config=config),
            "room": ctx.room,
        }
        if RoomInputOptions is not None:
            start_kwargs["room_input_options"] = RoomInputOptions(
                close_on_disconnect=False,
            )
        else:
            logger.warning("RoomInputOptions not available; start() uses defaults. Consider upgrading livekit-agents.")
        await session.start(**start_kwargs)
        logger.info("Session started, waiting for user interaction")
        
        # FIXED: Use asyncio.Event to wait indefinitely instead of wait_closed()
        # The session will be cleaned up when the room disconnects or shutdown_callback runs
        try:
            # Keep the entrypoint alive until the context is cancelled
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            logger.info("Session wait cancelled, cleaning up")
            raise
            
    except asyncio.CancelledError:
        logger.warning("Entrypoint cancelled")
        raise
    except Exception as e:
        logger.error(f"Error in entrypoint: {e}")
        raise

if __name__ == "__main__":
    import threading

    def run_flask():
        try:
            from waitress import serve
            serve(flask_app, host="0.0.0.0", port=int(os.getenv("FLASK_PORT", 5060)))
        except ImportError:
            flask_app.run(host="0.0.0.0", port=int(os.getenv("FLASK_PORT", 5060)))

    threading.Thread(target=run_flask, daemon=True).start()

    room_name = os.getenv("ROOM_NAME", "goteleco-one")
    agent_identity = os.getenv("AGENT_IDENTITY", f"goteleco-one-{uuid.uuid4().hex[:8]}")

    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="goteleco-one"
        )
    )
