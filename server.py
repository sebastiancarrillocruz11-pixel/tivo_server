from flask import Flask, request, jsonify
from openai import OpenAI
import os

app = Flask(__name__)

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

@app.route("/whisper", methods=["POST"])
def whisper():

    audio = request.data

    with open("audio.wav", "wb") as f:
        f.write(audio)

    with open("audio.wav", "rb") as f:
        result = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            language="es"
        )

    return jsonify({"text": result.text})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)