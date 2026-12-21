"""Voice-over: turns captions into spoken text, and tells the Manim scenes how long each sentence lasts.
The sound files are made by tts.py (which runs in tools/kokoro/venv) and stored in voice/<key>.wav."""
import hashlib, json, re, wave
from pathlib import Path

R = Path(__file__).resolve().parent
V = R / "voice"
VOICE, SPEED = "af_heart", 1.0
ON = True
LEAD, TAIL = 0.15, 0.45  # seconds between caption and voice, and after the voice

# whole captions that need different words when spoken
WHOLE = {}
# longest first: "TabPFN-3.5" must be replaced before "TabPFN"
PARTS = [("TabPFN-2.5", "Tab P F N two point five"), ("TabPFN-3.5", "Tab P F N three point five"), ("TabPFN-4", "Tab P F N four"),
         ("TabPFN", "Tab P F N"), ("XGBoost", "X G Boost"), ("CatBoost", "Cat Boost"), ("FT-Transformer", "F T Transformer"),
         ("MLP-PLR", "M L P, P L R"), ("TabM", "Tab M"), ("TabNet", "Tab Net"), ("MLPs", "M L Ps"), ("MLP", "M L P"),
         ("RMSLE", "R M S L E"), ("RMSE", "R M S E"), ("ROC AUC", "R O C, A-U-C"), ("AUC", "A-U-C"), ("log1p", "log one plus"),
         ("NVSC", "N V S C"), ("KET", "K E T"), ("BPC", "B P C"), ("NOTAM", "no-tam"), ("GBDT", "gradient-boosted tree"),
         ("COVID-19", "covid nineteen"), ("get.data.gov.lt", "get dot data dot gov dot L T"), (" = ", " equals "), (" − ", " minus "), ("±", " plus or minus "), ("%", " percent"), ("–", " to ")]
# regular expressions applied after PARTS
REGEX = [(re.compile(r"(?<![\d.])112(?![\d.])"), "one one two")]


def spoken(caption):
    s = caption.replace("*", "")
    if s in WHOLE:
        return WHOLE[s]
    for a, b in PARTS:
        s = s.replace(a, b)
    for r, b in REGEX:
        s = r.sub(b, s)
    return re.sub(r"\s+", " ", s).strip()


def key(text):
    return hashlib.sha1(f"{VOICE}|{SPEED}|{text}".encode()).hexdigest()[:14]


class Track:
    """Collects when each sentence starts in one scene, and how long it lasts."""

    def __init__(self, name):
        self.name, self.cues = name, []  # name includes the frame rate, so drafts never replace the final timing

    def add(self, time, caption):
        text = spoken(caption)
        f = V / f"{key(text)}.wav"
        if f.exists():
            with wave.open(str(f)) as w:
                d = w.getnframes() / w.getframerate()
        else:  # not recorded yet: estimate
            d = 0.4 * len(text.split())
        self.cues.append(dict(start=round(time + LEAD, 4), dur=round(d, 4), key=key(text), text=text, caption=caption.replace("*", "")))
        return time + LEAD + d

    def save(self, length):
        V.mkdir(exist_ok=True)
        (V / f"cues_{self.name}.json").write_text(json.dumps(dict(length=length, cues=self.cues), ensure_ascii=False, indent=1), encoding="utf-8")
