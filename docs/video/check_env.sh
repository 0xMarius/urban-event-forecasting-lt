#!/usr/bin/env bash
# Checks that the tools of the math-video pipeline are where env.sh says. Prints OK/MISSING per tool; exit 1 if any is missing.
cd "$(dirname "$0")" || exit 1
[ -f env.sh ] || { echo "MISSING env.sh"; exit 1; }
source ./env.sh
bad=0
ok() { if eval "$2" > /dev/null 2>&1; then echo "OK $1"; else echo "MISSING $1"; bad=1; fi; }
ok "math-video folder ($MV)" '[ -d "$MV" ]'
ok "manim 0.22.1" '[ "$("$PYM" -c "import manim; print(manim.__version__)" 2>/dev/null | tr -d "\r")" = 0.22.1 ]'
ok "kokoro-onnx" '"$PYTTS" -c "import kokoro_onnx"'
ok "kokoro model files" '[ -f "$KOKORO_DIR/kokoro-v1.0.onnx" ] && [ -f "$KOKORO_DIR/voices-v1.0.bin" ]'
ok "jolteon v0.1.0" '[ -x "$JOLT" ] && "$JOLT" --help 2>&1 | grep -q "^jolteon v0.1.0"'
ok "sculta 0.4.6" 'npx -y -p sculta-3d@0.4.6 sculta --version'
ok "ffmpeg" 'ffmpeg -version'
ok "ffprobe" 'ffprobe -version'
ok "latex (MiKTeX)" 'latex --version'
exit $bad
