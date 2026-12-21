# Explainer video of the term paper

A narrated explainer of about 11 minutes for the supervisor and the defence, in nine chapters:
introduction, the four datasets, how the forecasts were tested, the three kinds of model, results,
forecasts further ahead, why the neural networks failed, weather, and conclusions.
The plan is `docs/superpowers/plans/2026-12-21-term-paper-video.md`.

It is made like the robotics video (`C:\Users\Marius\dev\math-video`, see its README): Sculta models,
Jolteon frames, Manim scenes, the Kokoro voice and an ffmpeg join. Those tools are used from that folder,
unchanged; `env.sh` holds their paths.

## Every number comes from the results

`facts.py` reads every number the video shows or says from `results_local/`, Table 3 and the weather table
of `report.adoc`, and `data/*.json`. The scenes never type a number: `tests/test_video_facts.py` fails on any
number literal in a caption, and every comparative sentence ("XGBoost is best on NVSC") is guarded by
`claim(...)`, so a rerun that changes the ranking stops the render instead of producing a wrong sentence.

## Making it

From the repository root, in Git Bash:

```bash
bash docs/video/check_env.sh                               # every tool in place?
uv run --with shapely python scripts/export_video_data.py  # data/*.json from the panels
uv run python -m unittest tests.test_video_facts tests.test_export_video_data tests.test_video_voice tests.test_video_kit
cd docs/video && source env.sh
"$PYM" make_kit.py && npx -y -p sculta-3d@0.4.6 sculta eval tpkit.sculta --scene --out tpkit.glb
"$PYM" shots.py                                            # 3D frames into shots/ (a few minutes, CPU)
"$PYM" -m unittest discover -s tests -t .
bash draft.sh ch_data Intro P1       # quick 480p drafts; also collect the spoken sentences
bash draft.sh ch_method P2 P3; bash draft.sh ch_results P4 P5; bash draft.sh ch_why P6 P7 Outro
"$PYTTS" tts.py                      # record each sentence with Kokoro (only new ones)
python script.py                     # script.md: the whole narration, for reading
JOBS=2 bash final.sh                 # 1080p60, chapters, voice -> out/term_paper_explainer.mp4
/c/Users/Marius/dev/test1/.venv/Scripts/python.exe verify.py out/term_paper_explainer.mp4
```

After a change to the results or the report: export the data again, then draft, `tts.py` and `final.sh`.
If a sentence no longer holds, its `claim(...)` stops the draft with the sentence named: rewrite that sentence.

`verify.py` decodes the whole file, looks for black stretches, checks the nine chapters and the length,
and has Whisper large-v3 transcribe the voice: the character error rate against the script must stay
under 10% and every number in the captions must be heard.

## Files

| File | What it does |
|---|---|
| `facts.py` | every number, read from the result files |
| `make_kit.py`, `tpkit.sculta` | the 60 municipalities as 3D parts, from the geoBoundaries map |
| `shots.py` | the 3D shots: map, panel cube, airspace, results skyline |
| `base.py`, `voice.py` | scene helpers (Shot, Plot, Topic) and the pronunciation list |
| `ch_data.py`, `ch_method.py`, `ch_results.py`, `ch_why.py` | the nine parts |
| `tts.py`, `script.py`, `draft.sh`, `final.sh`, `mux.py`, `verify.py` | voice, drafts, final render, checks |

Frames, audio, renders and downloads (`shots/`, `voice/`, `media_*/`, `work/`, `out/`, `*.glb`) are not in git.
The municipality map is geoBoundaries gbOpen LTU ADM2 (Open Database License, © OpenStreetMap contributors).
