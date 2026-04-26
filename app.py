from flask import Flask, request, jsonify
from flask_cors import CORS
from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
CORS(app, origins=[
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "null",  # allows opening index.html directly from file system
])

client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))


@app.get("/")
def health():
    return jsonify({"status": "NeuralChat API is running ✦ (Groq)"})


@app.post("/chat")
def chat():
    try:
        data = request.json
        if not data or "messages" not in data:
            return jsonify({"error": "Missing 'messages' in request body"}), 400

        messages = data["messages"]
        if not isinstance(messages, list) or len(messages) == 0:
            return jsonify({"error": "messages must be a non-empty list"}), 400

        # Prepend system message
        full_messages = [
            {
                "role": "system",
                "content": (
                    "You are NeuralChat, an intelligent and friendly AI assistant. "
                    "Be concise, clear, and engaging. Use markdown formatting when helpful."
                )
            }
        ] + messages

        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",  # Free, fast, powerful
            messages=full_messages,
            max_tokens=1024,
            temperature=0.7,
        )

        reply = resp.choices[0].message.content
        return jsonify({
            "reply": reply,
            "model": resp.model,
            "usage": {
                "input_tokens": resp.usage.prompt_tokens,
                "output_tokens": resp.usage.completion_tokens,
            },
        })

    except Exception as e:
        err = str(e)
        if "invalid_api_key" in err.lower() or "authentication" in err.lower():
            return jsonify({"error": "Invalid Groq API key. Check your GROQ_API_KEY in .env"}), 401
        elif "rate_limit" in err.lower():
            return jsonify({"error": "Rate limit hit. Wait a moment and try again."}), 429
        else:
            return jsonify({"error": f"Server error: {err}"}), 500


@app.post("/clear")
def clear():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    key = os.environ.get("GROQ_API_KEY", "")
    if not key or key.startswith("gsk_your"):
        print("\n⚠️  WARNING: GROQ_API_KEY not set. Edit backend/.env first!")
        print("   Get your free key at: https://console.groq.com\n")
    else:
        print(f"\n✦ NeuralChat API ready → http://localhost:5000  (Groq / llama-3.3-70b)\n")
    app.run(port=5000, debug=True)
