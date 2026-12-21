"""Writes script.md: every caption of the video, by part, for proof-reading without watching.
Reads voice/cues_<Part>_<fps>.json (written by draft.sh or final.sh); the final 60 fps timing is used when present."""
import json
from pathlib import Path

R = Path(__file__).resolve().parent
PARTS = ["Intro", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "Outro"]


def main():
    out, n = ["# Narration script", "", "Generated from voice/cues_*.json by script.py. Edit the chapter files, not this file.", ""], 0
    for p in PARTS:
        files = sorted(R.glob(f"voice/cues_{p}_*.json"), key=lambda f: -float(f.stem.rsplit("_", 1)[1]))
        if not files:
            out += [f"## {p}", "", "(not rendered yet)", ""]
            continue
        c = json.loads(files[0].read_text(encoding="utf-8"))
        out += [f"## {p} ({c['length']:.0f} s)", ""]
        for q in c["cues"]:
            m, s = divmod(q["start"], 60)
            out.append(f"- `{int(m)}:{s:04.1f}` {q['caption']}")
            n += 1
        out.append("")
    (R / "script.md").write_text("\n".join(out), encoding="utf-8")
    print(f"script.md: {n} sentences")


if __name__ == "__main__":
    main()
