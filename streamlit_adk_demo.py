import os
import queue
import threading
import numpy as np
import pyttsx3
import streamlit as st
from dotenv import load_dotenv
from streamlit_webrtc import webrtc_streamer, WebRtcMode, AudioProcessorBase
from openai import AzureOpenAI
from vosk import Model, KaldiRecognizer
import json
from scipy.signal import resample
import time

# ---------------- LOAD ENV ----------------
load_dotenv()
AZURE_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")
API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")

# ---------------- AZURE CLIENT ----------------
@st.cache_resource
def get_azure_client():
    return AzureOpenAI(
        api_key=AZURE_KEY,
        azure_endpoint=AZURE_ENDPOINT,
        api_version=API_VERSION,
    )

client = get_azure_client()

# ---------------- INIT ----------------
st.set_page_config(page_title="Azure Voice Agent", layout="centered")
st.title("📞 Azure OpenAI Voice Agent")

# ---------------- SESSION STATE ----------------
defaults = {
    "conversation": [],
    "processing": False,
    "last_processed": "",
    "audio_queue": queue.Queue(),
    "agent_started": False
}

for key, default in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = default

audio_queue = st.session_state.audio_queue

# ---------------- TTS ----------------
@st.cache_resource
def get_tts_engine():
    tts = pyttsx3.init()
    tts.setProperty("rate", 170)
    tts.setProperty("volume", 0.9)
    return tts

tts = get_tts_engine()

def speak(text):
    try:
        tts.say(text)
        tts.runAndWait()
    except Exception as e:
        print(f"TTS error: {e}")

# ---------------- VOSK MODEL ----------------
MODEL_PATH = "model/vosk-model-small-en-us-0.15"
if not os.path.exists(MODEL_PATH):
    st.error(f"❌ Vosk model not found at {MODEL_PATH}")
    st.stop()

vosk_model = Model(MODEL_PATH)

# ---------------- AUDIO PROCESSOR ----------------
class AudioProcessor(AudioProcessorBase):
    def recv(self, frame):
        try:
            audio = frame.to_ndarray().flatten()
            sr = frame.sample_rate
            audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
            if sr != 16000:
                num_samples = int(len(audio_int16) * 16000 / sr)
                audio_int16 = resample(audio_int16, num_samples).astype(np.int16)
            if len(audio_int16) > 0:
                try:
                    audio_queue.put_nowait(audio_int16)
                except queue.Full:
                    pass
            return frame
        except Exception as e:
            print(f"AudioProcessor error: {e}")
            return frame

# ---------------- PROCESS USER INPUT ----------------
def process_user_input(user_text):
    if not user_text or user_text == st.session_state.last_processed:
        return
    st.session_state.last_processed = user_text
    st.session_state.processing = True

    try:
        messages = [{"role": "system", "content": "You are a helpful assistant. Keep responses concise."}]
        for msg in st.session_state.conversation[-6:]:
            role = "user" if msg["role"] == "user" else "assistant"
            messages.append({"role": role, "content": msg["text"]})
        messages.append({"role": "user", "content": user_text})

        response = client.chat.completions.create(
            model=DEPLOYMENT,
            messages=messages,
            temperature=0.7,
            max_tokens=200
        )
        reply = response.choices[0].message.content.strip()

        st.session_state.conversation.append({"role": "user", "text": user_text})
        st.session_state.conversation.append({"role": "agent", "text": reply})

        threading.Thread(target=lambda: speak(reply), daemon=True).start()
    except Exception as e:
        print(f"Error processing input: {e}")
    finally:
        st.session_state.processing = False

# ---------------- AGENT LOOP ----------------
def agent_loop():
    recognizer = KaldiRecognizer(vosk_model, 16000)
    recognizer.SetWords(True)
    buffer = []
    last_audio_time = time.time()
    silence_threshold = 1.2  # Faster response

    while True:
        try:
            try:
                chunk = audio_queue.get(timeout=0.05)
                last_audio_time = time.time()
                buffer.append(chunk)
            except queue.Empty:
                if buffer and (time.time() - last_audio_time) > silence_threshold:
                    combined = np.concatenate(buffer)
                    if recognizer.AcceptWaveform(combined.tobytes()):
                        result = json.loads(recognizer.Result())
                        text = result.get("text", "").strip()
                        if text:
                            process_user_input(text)
                        recognizer = KaldiRecognizer(vosk_model, 16000)
                        recognizer.SetWords(True)
                    buffer.clear()
                continue

            # Continuous recognition for faster interaction
            if len(buffer) >= 8:
                combined = np.concatenate(buffer)
                if recognizer.AcceptWaveform(combined.tobytes()):
                    result = json.loads(recognizer.Result())
                    text = result.get("text", "").strip()
                    if text:
                        process_user_input(text)
                        recognizer = KaldiRecognizer(vosk_model, 16000)
                        recognizer.SetWords(True)
                    buffer.clear()
        except Exception as e:
            print(f"Agent loop error: {e}")
            buffer.clear()
            recognizer = KaldiRecognizer(vosk_model, 16000)
            recognizer.SetWords(True)
            time.sleep(0.05)

# ---------------- DISPLAY ----------------
def update_display():
    st.empty()
    for msg in st.session_state.conversation:
        role = "👤 You" if msg["role"] == "user" else "🤖 Agent"
        st.markdown(f"**{role}:** {msg['text']}")
    st.markdown("---")
    if st.session_state.processing:
        st.info("🔄 Processing...")
    elif audio_queue.qsize() > 0:
        st.success(f"✅ Audio in queue: {audio_queue.qsize()}")
    else:
        st.warning("⚠️ Waiting for microphone input...")

update_display()

# ---------------- WEBRTC ----------------
webrtc_ctx = webrtc_streamer(
    key="voice-agent",
    mode=WebRtcMode.SENDRECV,
    audio_processor_factory=AudioProcessor,
    media_stream_constraints={"audio": True, "video": False},
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# ---------------- START AGENT THREAD ----------------
if webrtc_ctx.state.playing and not st.session_state.agent_started:
    threading.Thread(target=agent_loop, daemon=True).start()
    st.session_state.agent_started = True

    if not st.session_state.conversation:
        greeting = "Hello! I'm ready to help. Speak clearly."
        st.session_state.conversation.append({"role": "agent", "text": greeting})
        threading.Thread(target=lambda: speak(greeting), daemon=True).start()