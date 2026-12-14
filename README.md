# Ignivorax

An original invented theropod that walks and roars, built entirely in code. No imported
3D models, textures or sound files: the body is sculpted from signed distance fields,
coloured procedurally, rigged and animated by script, and the voice is synthesised.

![Ignivorax](web/hero.jpg)

Demo video: [media/walk_roar.mp4](media/walk_roar.mp4)

## Try it

    python -m http.server -d web 8000

Open http://localhost:8000. The generated assets are committed, so there is nothing to build.
Three.js 0.170 loads from jsDelivr. Press **Roar** to turn sound on.

## Rebuild from source

Needs Python 3.13 (for the `bpy` 5.3 wheel), gcc and ffmpeg.

    pip install bpy==5.3.1 numpy scipy scikit-image fast_simplification opencv-python-headless matplotlib
    gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC sdf.c -o libsdf.so -lm

The gcc line is for Linux. It has not been tried on macOS or Windows.

| Step | Command | Output |
|---|---|---|
| Sculpt the posed version | `python model.py` | `model.npz` |
| Render stills | `python render.py --view hero --w 1920 --h 1080 --spp 72 --out hero.png` | path-traced PNG |
| Sculpt the rig pose | `python model.py --rig` | `model_rig.npz` |
| Skeleton and skin weights | `python rig_export.py` | `web/model.txt` |
| Synthesise sound | `python sounds.py` | `web/*.mp3` |
| Record the demo | `python tools/movie.py full && python tools/mix.py` | `media/walk_roar.mp4` |

Recording also needs `pip install playwright && playwright install chromium`.
`web/hero.jpg` and `web/head.jpg` are JPEG copies of the `hero` and `head` renders.

## Map

- `sdf.c`: sculpting and noise kernel
- `model.py`: anatomy, colour, scars, teeth, back sail
- `render.py`: Blender materials, jungle, lights, cameras
- `rig_export.py`: bones and skin weights
- `web/index.html`: shaders, procedural gait (foot paths and two-bone IK), roar timing, UI
- `sounds.py`: roar, footfall and rain synthesis
