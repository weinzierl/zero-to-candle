"""Speak every block of narration.txt into build/voice/<frame>.wav (Kokoro TTS).

    python3 video/narrate.py <dir with kokoro-v1.0.onnx and voices-v1.0.bin>

Model and voices: github.com/thewh1teagle/kokoro-onnx (release model-files-v1.0).
Blocks whose wav already exists are skipped, so a stopped run can resume.
"""
import os, sys
import soundfile as sf
from kokoro_onnx import Kokoro

HERE = os.path.dirname(os.path.abspath(__file__))
VOICE, SPEED = "af_heart", 0.95

def blocks(path):
    cur, out = None, {}
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("## "):
            cur = line[3:].strip(); out[cur] = []
        elif cur and line and not line.startswith("#"):
            out[cur].append(line)
    return [(k, " ".join(v)) for k, v in out.items()]

def main():
    k = Kokoro(os.path.join(sys.argv[1], "kokoro-v1.0.onnx"), os.path.join(sys.argv[1], "voices-v1.0.bin"))
    os.makedirs(os.path.join(HERE, "build", "voice"), exist_ok=True)
    for frame, text in blocks(os.path.join(HERE, "narration.txt")):
        out = os.path.join(HERE, "build", "voice", frame + ".wav")
        if os.path.exists(out):
            continue
        samples, rate = k.create(text, voice=VOICE, speed=SPEED, lang="en-us")
        sf.write(out + ".tmp.wav", samples, rate)
        os.rename(out + ".tmp.wav", out)
        print(frame, round(len(samples) / rate, 1), "s", flush=True)

main()
