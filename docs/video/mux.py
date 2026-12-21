"""Adds the voice to a joined video.  mux.py VIDEO OUT FPS PART=part.mp4 ...   (parts in order; uses voice/cues_<PART>_<FPS>.json)"""
import json, re, subprocess, sys, wave
import numpy as np
from voice import R, V

video, out, fps, parts = sys.argv[1], sys.argv[2], sys.argv[3], [p.split("=", 1) for p in sys.argv[4:]]
SR, track, t, last = 24000, [], 0.0, 0.0
probe = lambda f: float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f], capture_output=True, text=True, check=True).stdout)
total = np.zeros(int((sum(probe(f) for _, f in parts) + 1) * SR), dtype=np.float32)
for name, f in parts:
    d, c = probe(f), json.load(open(V / f"cues_{name}_{fps}.json", encoding="utf-8"))
    assert abs(d - c["length"]) < 0.1, f"{name}: video {d} s but cues {c['length']} s; render this part again"
    for q in c["cues"]:
        with wave.open(str(V / f"{q['key']}.wav")) as w:
            assert w.getframerate() == SR
            a = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        assert abs(len(a) / SR - q["dur"]) < 0.01, f"{name}: the scene was timed with another recording: {q['caption']}"
        s = t + q["start"]
        assert s > last - 1e-6, f"{name}: sentences overlap at {s:.2f} s: {q['caption']}"
        assert s + q["dur"] < t + d + 0.01, f"{name}: the voice runs past the end of the part: {q['caption']}"
        total[int(s * SR): int(s * SR) + len(a)] += a
        last = s + q["dur"]
        track.append((s, last))
    t += d
raw = str(R / "work/voice_raw.wav")
with wave.open(raw, "wb") as w:
    w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
    w.writeframes((np.clip(total[: int(t * SR)], -1, 1) * 32767).astype("<i2").tobytes())
# even loudness in two passes: measure, then one constant gain
tgt = "I=-16:TP=-1.5:LRA=11"
m = json.loads(re.search(r"\{[^{}]*\}", subprocess.run(["ffmpeg", "-hide_banner", "-i", raw, "-af", f"loudnorm={tgt}:print_format=json", "-f", "null", "-"], capture_output=True, text=True).stderr).group())
af = f"loudnorm={tgt}:linear=true:measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']},aresample=48000"
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-i", raw, "-map", "0:v", "-map", "1:a", "-map_metadata", "0", "-map_chapters", "0", "-c:v", "copy", "-af", af, "-c:a", "aac", "-b:a", "128k", "-ac", "1",
                "-metadata:s:a:0", "language=eng", "-movflags", "+faststart", out], check=True)
gaps = [b[0] - a[1] for a, b in zip(track, track[1:])]
print(f"{len(track)} sentences, {sum(b - a for a, b in track):.0f} s of speech in {t:.0f} s; longest silence {max(gaps):.1f} s after {track[int(np.argmax(gaps))][1]:.0f} s; input loudness {m['input_i']} LUFS")
