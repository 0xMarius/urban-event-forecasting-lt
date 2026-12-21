"""Records every sentence listed in voice/cues_*.json that has no sound file yet.
Run with the voice environment:  tools/kokoro/venv/Scripts/python.exe tts.py        (--phonemes: only show pronunciation)"""
import glob, json, os, sys, wave
from pathlib import Path
import numpy as np
from kokoro_onnx import Kokoro
from voice import R, V, VOICE, SPEED, key, spoken

sys.stdout.reconfigure(encoding="utf-8")
KD = Path(os.environ.get("KOKORO_DIR_WIN") or "C:/Users/Marius/dev/math-video/tools/kokoro")
k = Kokoro(str(KD / "kokoro-v1.0.onnx"), str(KD / "voices-v1.0.bin"))
lang = "en-gb" if VOICE[0] == "b" else "en-us"
texts = sys.argv[2:] if "--phonemes" in sys.argv else list(dict.fromkeys(spoken(c["caption"]) for f in sorted(glob.glob(str(V / "cues_*.json"))) for c in json.load(open(f, encoding="utf-8"))["cues"]))
if "--phonemes" in sys.argv:
    for t in texts:
        print(f"{t}  ->  {k.tokenizer.phonemize(t, lang)}")
    sys.exit()
new = 0
for t in texts:
    out = V / f"{key(t)}.wav"
    if out.exists():
        continue
    a, sr = k.create(t, voice=VOICE, speed=SPEED, lang=lang)
    loud = np.flatnonzero(np.abs(a) > 0.01)  # cut silence at both ends, keep a little
    a = a[max(loud[0] - int(0.04 * sr), 0): loud[-1] + int(0.12 * sr)]
    n = int(0.012 * sr)
    a[:n] *= np.linspace(0, 1, n)
    a[-n:] *= np.linspace(1, 0, n)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())
    new += 1
print(f"{len(texts)} sentences, {new} newly recorded")
