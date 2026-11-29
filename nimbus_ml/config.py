import os

MQTT_HOST = os.environ.get("MQTT_HOST", "localhost")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
MQTT_USERNAME = os.environ.get("MQTT_USERNAME", "")
MQTT_PASSWORD = os.environ.get("MQTT_PASSWORD", "")

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000").rstrip("/")
DEVICE_API_KEY = os.environ.get("DEVICE_API_KEY", "change-me")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
# Comma-separated list: tried in order until one answers (models get retired / overloaded)
GEMINI_MODELS = [m.strip() for m in os.environ.get("GEMINI_MODEL", "gemini-3-flash-preview,gemini-flash-latest").split(",")
                 if m.strip()]
GEMINI_MODEL = GEMINI_MODELS[0]
GEMINI_TIMEOUT_SEC = float(os.environ.get("GEMINI_TIMEOUT_SEC", "20"))

# Fraction of the image height that is sky (top part). The rest is the laundry rack.
SKY_ROI = float(os.environ.get("SKY_ROI", "0.5"))
