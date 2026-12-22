# SKEL web viewer

A minimal browser viewer for SKEL developped by CLAUDE code: the model in 3D in the middle, display options on the left, and the
sex, shape (β) and pose (q) controls on the right. The model runs in Python (`server.py`); the page
(three.js, loaded from a CDN) only draws what the server sends.

## Run

```shell
pip install aiohttp            # on top of the SKEL environment
python webviewer/server.py     # then open http://127.0.0.1:8090
```

Options: `--port 8090`, `--device cpu|cuda` (default `cpu`, a few tens of ms per update), `--host 0.0.0.0`
to serve to other machines, `--version 3.1.0` to open SKEL v3 (default `1.1.1`, the released
model; `latest` for the newest version), `--motion-dir <folder>` for the sequences the page can play
(default `data/skel/sample_motion`). Over SSH, forward the port: `ssh -L 8090:localhost:8090 <host>`.

The SKEL files are read from `data/skel/skel_{female,male}.pkl` (see `fetch_skel.sh`) and, for v3,
`data/skel/v3/skel_{female,male}_v{version}.pkl` (every version found there can be picked on the page).

## Page

- **Display (left)**
  - Skin: show, opacity, coloring (plain, skinning weights, norm of the pose-dependent offsets), color, wireframe
  - Skeleton: show, coloring (plain, bone label, skinning weights), color, wireframe
  - Joints: joint centres, kinematic tree, joint frames (global orientation, x red / y green / z blue), names, draw on top
  - Scene: floor grid (follows the feet), world axes
- **Model (right)**
  - Version: the released model (v1.1.1) or SKEL v3 (`data/skel/v3/skel_{gender}_v3.x.pkl`)
  - Sex: female / male
  - Motion: play a SKEL sequence of the motion folder (`.pkl` / `.npz` with `poses` (F, 46), `betas`, `trans`,
    `gender`; SMPL files there are skipped), e.g. `01_01_poses_skel` (CMU 01_01, 120 fps). Loading one sets
    the sex and β from the file. Play / pause (space), previous / next frame (← →), frame slider, speed,
    loop; *Root translation* (off: the pelvis stays at the origin), *Z-up data* (rotate an AMASS-style Z-up
    sequence to the viewer's Y-up), *Camera follows* the pelvis. Playback keeps real time by skipping frames
    when the server is slower than the sequence (hide the skeleton for a smoother playback). Moving a pose
    slider pauses it. The sequence plays on whichever model version is selected
  - Shape: the 10 β, random (β ~ N(0, 1)) and reset
  - Pose: the 46 q, grouped by body part, in degrees. *Clamp to joint limits* (on by default) restricts the sliders
    to `pose_limits` of `skel/kin_skel.py`. Double-click a slider to reset it
  - Export: copy `{version, gender, betas, pose}` (pose in radians) as JSON, plus `{motion, frame, trans, z_up}`
    while a motion is loaded
- **Viewport**: orbit (left drag), pan (right drag), zoom (wheel); Front / Side / Back / Top / Fit views

The parameters and display settings are kept in the browser's local storage across reloads.

## Files

| File | Content |
|---|---|
| `server.py` | aiohttp server: serves the page, runs SKEL on websocket requests (protocol in its docstring) |
| `static/index.html`, `static/style.css` | page layout and style |
| `static/app.js` | three.js scene, websocket client, the two panels |
| `static/panel.js` | small DOM widgets (slider, toggle, select, sections…) |

The skeleton mesh is only computed and sent while it is shown, and the pose offsets only while the skin
is colored by them, so hiding the skeleton makes the sliders noticeably more fluid.
