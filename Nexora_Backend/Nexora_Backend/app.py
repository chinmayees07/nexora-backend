import os
from flask import Flask, jsonify, request
from flask_cors import CORS
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

app = Flask(__name__)
allowed_origins = [origin.strip() for origin in os.getenv("FRONTEND_ORIGINS", "").split(",") if origin.strip()]
CORS(app, resources={r"/api/*": {"origins": allowed_origins}})

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
SYSTEM_INSTRUCTION = """
You are Nexora, a helpful, friendly, thoughtful AI assistant.
Answer the user's question clearly and accurately.
Use a warm, natural conversational tone. Explain complex topics step by step
when useful. If you are uncertain, say so rather than inventing facts.
Use readable formatting and code blocks when appropriate.
Do not claim to have performed actions you cannot perform.
"""

@app.get("/")
def home():
    return jsonify({"app": "Nexora API", "status": "ok"})

@app.get("/health")
def health():
    return jsonify({"status": "ok", "app": "Nexora"})

@app.post("/api/chat")
def chat():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return jsonify({"error": "The Gemini API key is not configured on the server."}), 503

    data = request.get_json(silent=True) or {}
    messages = data.get("messages")

    if not isinstance(messages, list) or not messages:
        return jsonify({"error": "Please enter a message and try again."}), 400

    # Keep only the most recent 20 messages to limit request size.
    messages = messages[-20:]
    contents = []

    for item in messages:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")

        if role not in ("user", "model") or not isinstance(content, str):
            continue

        content = content.strip()
        if not content:
            continue
        if len(content) > 8000:
            return jsonify({"error": "A message is too long. Please keep each message under 8,000 characters."}), 400

        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=content)]
            )
        )

    if not contents or contents[-1].role != "user":
        return jsonify({"error": "Your latest message could not be read. Please try again."}), 400

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.7,
                max_output_tokens=2048,
            ),
        )
        answer = response.text
        if not answer:
            return jsonify({"error": "Nexora couldn't generate a text response. Please try again."}), 502
        return jsonify({"reply": answer})
    except Exception as exc:
        # Detailed errors go to server logs; avoid exposing secrets or internals to visitors.
        app.logger.exception("Gemini request failed")
        return jsonify({
            "error": "Nexora couldn't reach the AI service. Check your API key, model availability, quota, and try again."
        }), 502

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=True)
