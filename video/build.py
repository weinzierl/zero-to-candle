"""Assemble the walkthrough video from finished parts. Run from the repo root:

    python3 video/build.py

Inputs (all in video/build/):
  png/sNN.png, png/fNN.png  slides and code frames, 1920x1080 (typst --ppi 164.21)
  voice/<frame>.wav         narration per frame (video/narrate.py)
Steps, each printed as it runs:
  1. order and length of every frame from narration.txt and the voice files
  2. one H.264 clip per frame (a held still), then join them without re-encoding
  3. one voice track with pauses that match the clips exactly
  4. background music of the same length (video/music.py)
  5. mix voice and quiet music, add to the video without re-encoding it
Output: video/build/zero-to-candle.mp4
"""
import os, subprocess, sys
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "build")
FPS, LEAD_IN, LEAD_OUT = 30, 0.5, 0.9
MUSIC_GAIN = 0.07  # music sits far below the voice

def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

frames = [l[3:].strip() for l in open(os.path.join(HERE, "narration.txt")) if l.startswith("## ")]
print(f"1. {len(frames)} frames")

voice_parts, clips, total = [], [], 0.0
for f in frames:
    v, rate = sf.read(os.path.join(B, "voice", f + ".wav"))
    n = round((LEAD_IN + len(v) / rate + LEAD_OUT) * FPS)
    dur = n / FPS
    pad_end = int(dur * rate) - int(LEAD_IN * rate) - len(v)
    voice_parts += [np.zeros(int(LEAD_IN * rate)), v, np.zeros(max(pad_end, 0))]
    clip = os.path.join(B, "clips", f + ".mp4")
    os.makedirs(os.path.dirname(clip), exist_ok=True)
    if not os.path.exists(clip):
        tmp = clip[:-4] + ".tmp.mp4"
        run(["ffmpeg", "-y", "-framerate", str(FPS), "-i", os.path.join(B, "png", f + ".png"),
             "-vf", f"format=yuv420p,loop=-1:1,trim=duration={dur}", "-r", str(FPS),
             "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", tmp])
        os.rename(tmp, clip)
    clips.append(clip)
    total += dur
print(f"2. {len(clips)} clips, {total / 60:.1f} minutes")

with open(os.path.join(B, "clips.txt"), "w") as fh:
    fh.writelines(f"file '{c}'\n" for c in clips)
run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", os.path.join(B, "clips.txt"), "-c", "copy", os.path.join(B, "video.mp4")])

sf.write(os.path.join(B, "voice.wav"), np.concatenate(voice_parts), rate)
print("3. voice track written")

run([sys.executable, "-I", os.path.join(HERE, "music.py"), str(total), os.path.join(B, "music.wav")])
print("4. music written")

out = os.path.join(B, "zero-to-candle.mp4")
run(["ffmpeg", "-y", "-i", os.path.join(B, "video.mp4"), "-i", os.path.join(B, "voice.wav"), "-i", os.path.join(B, "music.wav"),
     "-filter_complex", f"[1:a]aresample=44100[v];[2:a]volume={MUSIC_GAIN}[m];[v][m]amix=inputs=2:normalize=0:duration=first[a]",
     "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out])
print("5. done:", out)
