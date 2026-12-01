"""Minimal web viewer for SKEL.

    python webviewer/server.py                # http://127.0.0.1:8090
    python webviewer/server.py --device cuda --port 8090
    python webviewer/server.py --version 3.0.2  # open SKEL v3 (data/skel/v3), switchable on the page
    python webviewer/server.py --motion-dir path/to/sequences   # SKEL sequences to play (default data/skel/sample_motion)

Forward the port when running over SSH (ssh -L 8090:localhost:8090 <host>).

Protocol (websocket /ws):
  client -> server (JSON text):
    {"type": "load",   "seq", "gender", "version", "betas": [10], "pose": [46], "need": {...}}
    {"type": "params", "seq", "betas": [10], "pose": [46], "trans": [3], "z_up": bool, "need": {...}}
        trans (optional, default 0): root translation. z_up (optional): the pose is in a Z-up world (AMASS),
        rotate the output to Y-up. Both also accepted by "load".
    {"type": "motion", "seq", "name"}   load a SKEL sequence of the motion folder
        need.skel:         also send the skeleton mesh vertices (heavy: 115k vertices)
        need.pose_offsets: also send the norm of the pose-dependent skin offsets
  server -> client:
    JSON   {"type": "init", genders, versions, version, pose_names, pose_limits, joint_names, parents, num_betas, motions}  on connect
    JSON   {"type": "error", message}
    binary "model" (topology, colorings and a first frame)  answer to "load"
    binary "frame" (vertices)                                answer to "params"
    binary "motion" {name, gender, fps, num_frames, floor; poses (F, 46), betas (10), trans (F, 3)}  answer to "motion"
           floor: {y_up, z_up}, ground height of the sequence in the displayed frame (without / with z_up)

Binary frames: uint32 (LE) header length N, N bytes of JSON header, zero padding to a
multiple of 4, then the arrays. header["arrays"][name] = {dtype, offset, length, shape}
with offsets relative to the start of the data section.
"""
import argparse
import asyncio
import json
import os
import pickle
import re
import struct
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from aiohttp import WSMsgType, web

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skel.config import skel_folder, skel_v3_folder  # noqa: E402
from skel.kin_skel import pose_limits, pose_param_names, skel_joints_name  # noqa: E402
from skel.skel_model import SKEL  # noqa: E402

STATIC_DIR = Path(__file__).parent / "static"
GENDERS = ("female", "male")
BASE_VERSION = "1.1.1"   # the released model, data/skel/skel_{gender}.pkl
MOTION_DIR = REPO_ROOT / "data" / "skel" / "sample_motion"
MOTION_FPS = 120         # the sample motion (CMU 01_01 through AMASS) is at 120 Hz; a file can set its own 'fps'
Z_UP_TO_Y_UP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)   # (x, y, z) -> (x, z, -y)


def discover_versions():
    """{version: [genders]}: the released model v1.1.1 and the SKEL v3 files in data/skel/v3/."""
    found = {}
    for g in GENDERS:
        if os.path.exists(os.path.join(skel_folder, f"skel_{g}.pkl")):
            found.setdefault(BASE_VERSION, []).append(g)
    if os.path.isdir(skel_v3_folder):
        for name in os.listdir(skel_v3_folder):
            m = re.fullmatch(r"skel_(female|male)_v(3\.[\d.]+)\.pkl", name)   # versions the SKEL loader accepts
            if m:
                found.setdefault(m.group(2), []).append(m.group(1))
    key = lambda v: tuple(int(x) for x in v.split("."))
    return {v: sorted(found[v], key=GENDERS.index) for v in sorted(found, key=key)}


def read_motion(path):
    """A SKEL sequence: a .pkl (or .npz) with poses (F, 46), betas (F or 1, 10), trans (F, 3), gender."""
    path = Path(path)
    if path.suffix == ".npz":
        d = dict(np.load(path, allow_pickle=True))
    else:
        with open(path, "rb") as f:
            d = pickle.load(f)
    poses = np.asarray(d["poses"], dtype=np.float32)
    if poses.ndim != 2 or poses.shape[1] != len(pose_param_names):
        raise ValueError(f"{path.name}: poses of shape {poses.shape}, expected (F, {len(pose_param_names)}) SKEL poses")
    trans = np.asarray(d.get("trans", d.get("transl", np.zeros((len(poses), 3)))), dtype=np.float32).reshape(-1, 3)
    betas = np.asarray(d["betas"], dtype=np.float32).reshape(-1, np.shape(d["betas"])[-1])[0]
    gender = str(d.get("gender", "female"))
    fps = float(d["fps"]) if "fps" in d else MOTION_FPS
    return {"poses": poses, "trans": trans, "betas": betas, "gender": gender, "fps": fps}


def discover_motions(folder):
    """{name: path} of the SKEL sequences (poses of 46 columns) in folder; SMPL files are skipped."""
    found = {}
    if folder.is_dir():
        for path in sorted(folder.iterdir()):
            if path.suffix not in (".pkl", ".npz"):
                continue
            try:
                read_motion(path)
            except Exception:
                continue
            found[path.stem] = path
    return found


def pack_message(header, arrays):
    chunks, metas, offset = [], {}, 0
    for name, arr in arrays.items():
        arr = np.ascontiguousarray(arr)
        data = arr.tobytes()
        metas[name] = {"dtype": str(arr.dtype), "offset": offset, "length": int(arr.size), "shape": list(arr.shape)}
        pad = (-len(data)) % 4
        chunks.append(data + b"\0" * pad)
        offset += len(data) + pad
    header_bytes = json.dumps(dict(header, arrays=metas)).encode("utf-8")
    pad = (-(4 + len(header_bytes))) % 4
    return b"".join([struct.pack("<I", len(header_bytes)), header_bytes, b"\0" * pad, *chunks])


def palette(n, seed=1):
    """n distinct colours (n, 3) in [0, 1]: a hue wheel, shuffled so neighbouring bones differ."""
    hues = np.arange(n) / n
    rng = np.random.RandomState(seed)
    rng.shuffle(hues)
    # HSV -> RGB with s=0.65, v=0.95
    s, v = 0.65, 0.95
    i = np.floor(hues * 6).astype(int) % 6
    f = hues * 6 - np.floor(hues * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    table = np.stack([
        np.stack([np.full(n, v), t, np.full(n, p)], 1),
        np.stack([q, np.full(n, v), np.full(n, p)], 1),
        np.stack([np.full(n, p), np.full(n, v), t], 1),
        np.stack([np.full(n, p), q, np.full(n, v)], 1),
        np.stack([t, np.full(n, p), np.full(n, v)], 1),
        np.stack([np.full(n, v), np.full(n, p), q], 1),
    ], 0)
    return table[i, np.arange(n)]


def to_u8(colors):
    return np.clip(np.round(colors * 255), 0, 255).astype(np.uint8)


class SkelModels:
    """One SKEL layer per (gender, version), loaded on first use, with its static data for the page."""

    def __init__(self, device):
        self.device = torch.device(device)
        self._models = {}
        self._static = {}

    def get(self, gender, version=BASE_VERSION):
        if gender not in GENDERS:
            raise ValueError(f"Unknown gender '{gender}', expected one of {GENDERS}")
        key = (gender, version)
        if key not in self._models:
            print(f"Loading SKEL {gender} v{version} on {self.device}...", flush=True)
            model = SKEL(gender=gender, version=None if version == BASE_VERSION else version).to(self.device).eval()
            self._models[key] = model
            self._static[key] = self._make_static(model)
        return self._models[key], self._static[key]

    @staticmethod
    def _make_static(model):
        n_joints = model.skin_weights.shape[1]
        colors = palette(n_joints)
        skin_w = model.skin_weights.to_dense().cpu().numpy()
        skel_w = model.skel_weights.to_dense().cpu().numpy()
        skel_w_rigid = model.skel_weights_rigid.to_dense().cpu().numpy()
        bone_id = skel_w_rigid.argmax(1)
        return {
            "skin_f": model.skin_f.cpu().numpy().astype(np.uint32),
            "skel_f": model.skel_f.cpu().numpy().astype(np.uint32),
            "skin_weights_color": to_u8(skin_w @ colors),
            "skel_weights_color": to_u8(skel_w @ colors),
            "skel_bone_color": to_u8(colors[bone_id]),
            "skel_bone_id": bone_id.astype(np.uint8),
            # per-vertex weight of every bone, quantised to 0..255 (for the "weight of one bone" coloring)
            "skin_weights_u8": to_u8(skin_w),
            "skel_weights_u8": to_u8(skel_w),
            "joint_color": to_u8(colors),
        }

    @torch.no_grad()
    def frame(self, gender, version, betas, pose, need, trans=None, z_up=False):
        model, _ = self.get(gender, version)
        betas_t = torch.tensor(betas, dtype=torch.float32, device=self.device).reshape(1, model.num_betas)
        pose_t = torch.tensor(pose, dtype=torch.float32, device=self.device).reshape(1, model.num_q_params)
        trans_t = torch.zeros(1, 3, device=self.device) if trans is None else \
            torch.tensor(trans, dtype=torch.float32, device=self.device).reshape(1, 3)
        out = model(pose_t, betas_t, trans_t, skelmesh=bool(need.get("skel")))
        R = Z_UP_TO_Y_UP if z_up else np.eye(3, dtype=np.float32)
        points = lambda x: (x[0].cpu().numpy() @ R.T).astype(np.float32)
        arrays = {
            "skin_v": points(out.skin_verts),
            "joints": points(out.joints),
            "joints_ori": (R @ out.joints_ori[0].cpu().numpy()).astype(np.float32),
        }
        if need.get("skel") and out.skel_verts is not None:
            arrays["skel_v"] = points(out.skel_verts)
        if need.get("pose_offsets") and out.pose_offsets is not None:
            arrays["pose_offsets"] = out.pose_offsets[0].norm(dim=-1).cpu().numpy().astype(np.float32)
        return arrays

    @torch.no_grad()
    def motion_floor(self, gender, version, motion, every=10):
        """Floor height over (a subsample of) the sequence, in the displayed frame without / with the Z-up to Y-up
        rotation: {"y_up", "z_up"}, the 5th percentile of the per-frame lowest skin vertex (robust to a foot
        dipping through the ground on a few frames)."""
        model, _ = self.get(gender, version)
        idx = np.arange(0, len(motion["poses"]), every)
        lowest = []
        for chunk in np.array_split(idx, max(1, len(idx) // 64)):
            t = lambda a: torch.tensor(a, dtype=torch.float32, device=self.device)
            out = model(t(motion["poses"][chunk]), t(np.repeat(motion["betas"][None], len(chunk), 0)),
                        t(motion["trans"][chunk]), skelmesh=False)
            lowest.append(out.skin_verts.cpu().numpy().min(1))
        floor = np.percentile(np.concatenate(lowest), 5, axis=0)
        return {"y_up": float(floor[1]), "z_up": float(floor[2])}


class ViewerServer:

    def __init__(self, args):
        self.args = args
        self.models = SkelModels(args.device)
        self.versions = discover_versions()
        if not self.versions:
            raise FileNotFoundError(f"No skel_<gender>.pkl found in {skel_folder}. Run fetch_skel.sh first.")
        self.version = args.version if args.version != "latest" else list(self.versions)[-1]
        if self.version not in self.versions:
            raise ValueError(f"Unknown version {self.version}, available: {list(self.versions)}")
        self.genders = list(GENDERS)
        self.motions = discover_motions(Path(args.motion_dir))
        print(f"Motions in {args.motion_dir}: {', '.join(self.motions) or 'none'}", flush=True)
        # Load the default model up front so problems show in the terminal right away.
        model, _ = self.models.get(self.versions[self.version][0], self.version)
        print("Versions:", ", ".join(f"v{v} ({'/'.join(g)})" for v, g in self.versions.items()), flush=True)
        self.init_msg = {
            "type": "init",
            "genders": self.genders,
            "versions": self.versions,
            "version": self.version,
            "num_betas": model.num_betas,
            "pose_names": pose_param_names,
            "pose_limits": {k: sorted(v) for k, v in pose_limits.items()},
            "joint_names": skel_joints_name,
            "parents": [-1] + model.parent.cpu().tolist(),
            "motions": list(self.motions),
            "motion_dir": str(args.motion_dir),
        }

        self.app = web.Application()
        self.app.router.add_get("/", self._index)
        self.app.router.add_get("/ws", self._websocket)
        self.app.router.add_static("/static", STATIC_DIR)

    async def _index(self, request):
        return web.FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    async def _websocket(self, request):
        ws = web.WebSocketResponse(max_msg_size=0, compress=True)
        await ws.prepare(request)
        await ws.send_str(json.dumps(self.init_msg))
        gender, version = self.versions[self.version][0], self.version
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            try:
                req = json.loads(msg.data)
                kind = req.get("type")
                need = req.get("need") or {}
                placement = {"trans": req.get("trans"), "z_up": bool(req.get("z_up"))}
                if kind == "load":
                    gender, version = req.get("gender", gender), req.get("version", version)
                    _, static = await asyncio.to_thread(self.models.get, gender, version)
                    arrays = await asyncio.to_thread(self.models.frame, gender, version, req["betas"], req["pose"], need, **placement)
                    header = {"type": "model", "seq": req.get("seq"), "gender": gender, "version": version}
                    await ws.send_bytes(pack_message(header, {**static, **arrays}))
                elif kind == "params":
                    arrays = await asyncio.to_thread(self.models.frame, gender, version, req["betas"], req["pose"], need, **placement)
                    await ws.send_bytes(pack_message({"type": "frame", "seq": req.get("seq")}, arrays))
                elif kind == "motion":
                    name = req.get("name")
                    if name not in self.motions:
                        raise ValueError(f"Unknown motion '{name}', available: {list(self.motions)}")
                    motion = await asyncio.to_thread(read_motion, self.motions[name])
                    m_gender = motion["gender"] if motion["gender"] in self.versions[version] else gender
                    floor = await asyncio.to_thread(self.models.motion_floor, m_gender, version, motion)
                    header = {"type": "motion", "seq": req.get("seq"), "name": name, "gender": motion["gender"],
                              "fps": motion["fps"], "num_frames": len(motion["poses"]), "floor": floor}
                    await ws.send_bytes(pack_message(header, {k: motion[k] for k in ("poses", "betas", "trans")}))
            except Exception as e:  # report to the page, keep the connection
                traceback.print_exc()
                await ws.send_str(json.dumps({"type": "error", "message": f"{type(e).__name__}: {e}"}))
        return ws


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 to allow access from other machines.")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--device", default="cpu", help="'cpu' (default, ~15 ms per update) or 'cuda'.")
    parser.add_argument("--version", default=BASE_VERSION,
                        help=f"Model version the page opens: {BASE_VERSION} (released, default), a SKEL v3 version of "
                             "data/skel/v3 such as 3.0.2, or 'latest'. The page can switch between them.")
    parser.add_argument("--motion-dir", default=str(MOTION_DIR),
                        help="Folder of SKEL sequences (.pkl / .npz with poses (F, 46), betas, trans, gender) "
                             "the page can play. Default: data/skel/sample_motion.")
    args = parser.parse_args()
    server = ViewerServer(args)
    print(f"SKEL viewer: http://{args.host}:{args.port}", flush=True)
    web.run_app(server.app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
