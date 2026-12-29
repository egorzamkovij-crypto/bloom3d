# 🌸 bloom3d — Animated 3D ASCII Flower (`let it bloom`)

Procedural 3D ASCII art animation of a blooming rose that unfurls, rotates in 3D with `"let it bloom "` woven across its sunlit petals, and blows away into the wind — leaving a glowing golden heart that drifts off into stardust.

Includes both:
- **`bloom3d.py`** — Desktop 60 FPS **Python + NumPy + Pygame** renderer with Z-buffered parametric petals, depth-aware ASCII contours (`_`, `-`, `|`, `/`, `\`), glitch emergence, and dual-scale additive glow.
- **`index.html`** — Zero-dependency **HTML5 Canvas** version that runs directly in any browser (desktop or mobile).

## Quick Start (Python)

```bash
pip install -r requirements.txt
python bloom3d.py
```

On Windows, you can also double-click **`run_bloom.bat`**.

## Controls

| Input | Action |
| --- | --- |
| **Mouse Drag** | Orbit flower in 3D |
| **`Space`** (or double-tap in browser) | Restart bloom cycle |
| **`P`** | Pause / Resume |
| **`Esc` / `Q`** | Quit (`bloom3d.py`) |
