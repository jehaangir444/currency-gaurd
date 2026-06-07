import base64
import json
import os
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ========================
# GROQ API KEY (do not commit secrets)
# ========================
API_KEY = os.getenv("GROQ_API_KEY", "YOUR_GROQ_API_KEY")

# ========================
# DETECT IMAGE TYPE
# ========================
def detect_image_type(raw_bytes):
    if raw_bytes[:8] == b'\x89PNG\r\n\x1a\n':
        return "image/png"
    elif raw_bytes[:3] == b'\xff\xd8\xff':
        return "image/jpeg"
    elif raw_bytes[:6] in (b'GIF87a', b'GIF89a'):
        return "image/gif"
    elif raw_bytes[:4] == b'RIFF' and raw_bytes[8:12] == b'WEBP':
        return "image/webp"
    else:
        return "image/jpeg"

CURRENCY_NAMES = {
    "PKR": "Pakistani Rupee",
    "USD": "US Dollar",
    "EUR": "Euro",
    "GBP": "British Pound",
    "SAR": "Saudi Riyal",
    "AED": "UAE Dirham",
    "INR": "Indian Rupee",
}

@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        data = request.get_json()
        image_base64 = data.get("image")
        currency_code = data.get("currency", "PKR")
        currency_name = CURRENCY_NAMES.get(currency_code, currency_code)

        if not image_base64:
            return jsonify({"error": "No image provided"}), 400

        raw_bytes = base64.b64decode(image_base64)
        image_media_type = detect_image_type(raw_bytes)

        prompt = f"""You are a currency expert. The user says this is a {currency_name} ({currency_code}) banknote.

VERY IMPORTANT: 
- The user has ALREADY told you the currency is {currency_name}
- TRUST the user's selection UNLESS you are 100% absolutely certain it is wrong
- If you are even slightly unsure, assume the user is correct
- Only say WRONG CURRENCY if the note is OBVIOUSLY and CLEARLY a completely different currency
- For example: if user says PKR but you clearly see "Federal Reserve" (USD) text on the note
- Do NOT say wrong currency just because the image is blurry or low quality

Now analyze this {currency_name} note for authenticity:
1. Is the print quality good or poor?
2. Are the colors correct for {currency_name}?
3. Can you see any security features?
4. Does anything look suspicious or fake?

Respond ONLY with this JSON, no extra text:
{{
  "verdict": "LIKELY GENUINE" or "SUSPICIOUS" or "CANNOT DETERMINE" or "WRONG CURRENCY",
  "actual_currency": "{currency_name}",
  "selected_currency": "{currency_name}",
  "confidence": 0-100,
  "summary": "one sentence about whether this {currency_name} note looks genuine or suspicious",
  "checks": [
    {{"label": "Currency match", "status": "pass", "note": "Note appears to be {currency_name}"}},
    {{"label": "Print quality", "status": "pass or fail or unclear", "note": "your observation"}},
    {{"label": "Color accuracy", "status": "pass or fail or unclear", "note": "your observation"}},
    {{"label": "Security features", "status": "pass or fail or unclear", "note": "your observation"}},
    {{"label": "Overall appearance", "status": "pass or fail or unclear", "note": "your observation"}}
  ]
}}"""

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": "meta-llama/llama-4-scout-17b-16e-instruct",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{image_media_type};base64,{image_base64}"
                            }
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ],
            "temperature": 0.1,
            "max_tokens": 1000
        }

        response = requests.post(url, headers=headers, json=payload, timeout=30)
        result_data = response.json()

        print("Groq response:", json.dumps(result_data, indent=2))

        if "error" in result_data:
            error_msg = result_data["error"].get("message", "Unknown error")
            return jsonify({"error": f"Groq API error: {error_msg}"}), 500

        response_text = result_data["choices"][0]["message"]["content"]
        print("Raw text:", response_text)

        clean = response_text.strip().replace("```json", "").replace("```", "").strip()
        result = json.loads(clean)

        return jsonify(result)

    except json.JSONDecodeError as e:
        return jsonify({"error": f"Could not parse AI response: {str(e)}"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("✅ CurrencyGuard server running at http://127.0.0.1:5000")
    app.run(debug=True, port=5000)