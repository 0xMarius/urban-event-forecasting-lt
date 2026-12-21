# Paths of the shared video tools (set up for the robotics video, used here unchanged). Source it: source docs/video/env.sh
export MV=/c/Users/Marius/dev/math-video
export PYM="$MV/.venv/Scripts/python.exe"                      # Manim 0.22.1
export PYTTS="$MV/tools/kokoro/venv/Scripts/python.exe"        # kokoro-onnx 0.6.1
export KOKORO_DIR="$MV/tools/kokoro"
export JOLT="$MV/tools/jolteon/target/release/jolteon.exe"     # CPU build, commit 211fdc4
export PATH="/c/Users/Marius/AppData/Local/Programs/MiKTeX/miktex/bin/x64:$PATH"
export PYTHONIOENCODING=utf-8
