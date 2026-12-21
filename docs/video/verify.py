"""Checks the finished video.  Run with a Python that has faster-whisper (read-only use of another environment is fine):
    <python> docs/video/verify.py docs/video/out/term_paper_explainer.mp4

1. full decode without errors   2. no black stretch over 1.2 s   3. nine chapters, 7-14 minutes
4. speech: Whisper large-v3 transcript against the script, sentence by sentence at its own time
   (character error rate on letters and digits, so "Tab P F N" and "TabPFN" count as equal), and every number in the captions heard."""
import json
import re
import subprocess
import sys
from pathlib import Path

R = Path(__file__).resolve().parent
PARTS = ["Intro", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "Outro"]


def run(*a):
    return subprocess.run(a, capture_output=True, text=True, encoding="utf-8", errors="replace")




def cer(a, b):
    a, b = norm(a), norm(b)
    if not a:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1] / len(a)


WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
MODEL = re.compile(r"TabPFN-?\s?\d(?:\.\d)?")  # version numbers are names, not results


def digits(s):
    s = re.sub(r"\b(" + "|".join(WORDS) + r")\b", lambda m: str(WORDS.index(m.group(1).lower())), s, flags=re.I)
    return re.sub(r"\bpercent\b", "%", s, flags=re.I)


def norm(s):
    return re.sub(r"[^a-z0-9]", "", digits(s).lower())


def numbers(s):
    s = MODEL.sub("TabPFN", s)
    s = digits(s)
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", s)}


def listen(wav, device, compute):
    """Whisper large-v3 words, or None if this device does not work. The model is freed before returning."""
    import gc
    from faster_whisper import WhisperModel
    words = None
    try:
        model = WhisperModel("large-v3", device=device, compute_type=compute)
        segs, _ = model.transcribe(wav, language="en", word_timestamps=True, beam_size=5)
        words = [w for s in segs for w in s.words]
    except RuntimeError as ex:
        print(f"({device} failed: {str(ex)[:80]})")
    model = None
    gc.collect()
    return words


def main(video):
    ok = True
    # 1 decode
    e = run("ffmpeg", "-v", "error", "-i", video, "-f", "null", "-").stderr.strip()
    print("decode:", "pass" if not e else f"FAIL {e[:300]}")
    ok &= not e
    # 2 black stretches (frames that are almost entirely black)
    out = run("ffmpeg", "-i", video, "-vf", "blackdetect=d=1.2:pic_th=0.999:pix_th=0.05", "-an", "-f", "null", "-").stderr
    black = re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", out)
    print("black stretches over 1.2 s:", "none (pass)" if not black else f"FAIL {black}")
    ok &= not black
    # 3 chapters and length
    info = json.loads(run("ffprobe", "-v", "error", "-show_chapters", "-show_format", "-of", "json", video).stdout)
    chapters, dur = info["chapters"], float(info["format"]["duration"])
    good = len(chapters) == len(PARTS) and 7 * 60 <= dur <= 14 * 60
    print(f"chapters {len(chapters)}, length {dur / 60:.1f} min:", "pass" if good else "FAIL")
    ok &= good
    # 4 speech
    wav = R / "work/verify.wav"
    run("ffmpeg", "-y", "-v", "error", "-i", video, "-ac", "1", "-ar", "16000", str(wav))
    words = listen(str(wav), "cuda", "float16")
    if words is None:  # no usable GPU: CPU is slower but works
        words = listen(str(wav), "cpu", "int8")
    heard_all = "".join(w.word for w in words)  # tokens carry their own leading space
    (R / "work/transcript.txt").write_text(heard_all, encoding="utf-8")
    heard_nums = numbers(heard_all.replace(" percent", "%"))
    script = []
    bad, missing, recheck = [], [], []
    for c, p in zip(chapters, PARTS):
        t0 = float(c["start_time"])
        cues = json.loads((R / f"voice/cues_{p}_60.json").read_text(encoding="utf-8"))["cues"]
        for q in cues:
            a, b = t0 + q["start"] - 0.3, t0 + q["start"] + q["dur"] + 0.5
            heard = "".join(w.word for w in words if a <= w.start <= b)
            r = cer(q["caption"], heard)
            script.append(q["caption"])
            if r > 0.25:
                bad.append(f"  {p} {q['start']:.1f}s CER {r:.2f}: {q['caption']}\n      heard: {heard}")
            if numbers(q["caption"]) - heard_nums:
                recheck.append((p, t0 + q["start"], q))
    # a long transcription can garble a number (it once heard 0.415 as 0.442): those sentences are heard again alone
    if recheck:
        from faster_whisper import WhisperModel
        model = WhisperModel("large-v3", device="cpu", compute_type="int8")
        for p, start, q in recheck:
            clip = R / "work/verify_clip.wav"
            run("ffmpeg", "-y", "-v", "error", "-ss", str(max(start - 1.0, 0)), "-t", str(q["dur"] + 2.5), "-i", str(wav), str(clip))
            segs, _ = model.transcribe(str(clip), language="en", beam_size=5)
            alone = "".join(x.text for x in segs)
            gone = numbers(q["caption"]) - numbers(alone)
            print(f"  heard alone ({p} {q['caption'][:40]}...): {alone.strip()}")
            missing += [f"{n} ({p}: {q['caption'][:60]})" for n in gone]
    # whole script against whole transcript: sentence windows only point at where to listen
    total = cer(" ".join(script), heard_all)
    print(f"speech: character error rate {total:.3f} over {len(norm(' '.join(script)))} characters", "(pass)" if total < 0.10 else "(FAIL)")
    ok &= total < 0.10
    if bad:
        print("sentences to listen to (window CER > 0.25; windows can cut across sentences):\n" + "\n".join(bad))
    print("numbers not heard:", "none (pass)" if not missing else "\n  " + "\n  ".join(missing))
    ok &= not missing
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1]))
