"""The exported bodies and references (``data/``, written by the data exporter).

A reference is a clip of the body-independent library placed on one body: root trajectory scaled by the
body's root scale, lowered by the clip's floor offset (median-frame floor rule), joint angles
unchanged. Everything here is numpy (float64), MuJoCo layout: qpos = [root xyz, root wxyz, 52 hinges],
qvel = [root linear velocity (world), root angular velocity (root frame), 52 hinge velocities].
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"
FPS = 30.0
BENCHMARK_CLIPS = ("c00001", "c00005", "c00009", "c00010")  # walk, squat, karate, MMA
ARCHETYPES = ("child", "adult_avg", "adult_heavy")


@dataclass(frozen=True)
class BodyInfo:
    name: str
    mass_kg: float
    height_m: float
    split: str  # "train" | "heldout"
    group: str
    dir: Path

    @property
    def body_xml(self) -> Path:
        return self.dir / "body.xml"

    @property
    def model_xml(self) -> Path:
        """Baked actuated model (PD servos, strength limits): what is simulated."""
        return self.dir / "body_mjw.xml"


@dataclass
class Reference:
    body: str
    clip: str
    text: str
    qpos: np.ndarray  # [T, 59]
    qvel: np.ndarray  # [T, 58]
    contacts: np.ndarray  # [T, 53] bool (reference body contact flags)
    fps: float = FPS

    def __len__(self) -> int:
        return len(self.qpos)


def _quat_mul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def _quat_log(q):
    """Rotation vector of unit quaternions (w >= 0 hemisphere taken)."""
    q = q * np.where(q[..., :1] < 0, -1.0, 1.0)
    s = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    ang = 2 * np.arctan2(s, q[..., :1])
    return q[..., 1:] * np.where(s > 1e-9, ang / np.maximum(s, 1e-12), 2.0)


def root_velocities(pos: np.ndarray, wxyz: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Root linear velocity (world) and angular velocity (root frame) by central differences."""
    v = np.gradient(pos, 1.0 / fps, axis=0) if len(pos) > 1 else np.zeros_like(pos)
    conj = wxyz * np.array([1, -1, -1, -1])
    w = np.zeros((len(wxyz), 3))
    if len(wxyz) > 1:
        # local angular velocity: log(q_t^-1 q_t+1) / dt, averaged forward/backward in the interior
        fwd = _quat_log(_quat_mul(conj[:-1], wxyz[1:])) * fps
        w[:-1] += fwd
        w[1:] += fwd
        w[1:-1] /= 2
    return v, w


LICENCE_CLASSES = ("commercial", "startup-commercial", "internal-only", "unknown")
ALLOWED_LICENCES = ("commercial", "startup-commercial")  # what a training run accepts unless told otherwise
BONES_ATTRIBUTION = ("Training data includes Motion Data by Bones Studio (https://bones.studio/). Use of the underlying "
                     "dataset is subject to the BONES Motion Capture Dataset License Agreement.")


def file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


STARTUP_BASIS = ("BONES-SEED, Qualifying Startup (licence §1, §3: annual gross revenue under USD 1M at access; internal research, "
                 "development and commercialization). §6 allows motion tracking models with non-data outputs; SEED-derived "
                 "motion must not be in a sold dataset. Notify Bones within 30 days of revenue over USD 1M or a change of "
                 "control.")


class LibraryError(ValueError):
    pass


class Dataset:
    """Bodies, splits and references of one exported ``data/`` directory; optionally with a clip library built
    elsewhere
    instead of the committed clips."""

    def __init__(self, root: Path = DATA, library: Path | None = None, allow: tuple = ALLOWED_LICENCES):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.lib_dir = Path(library).expanduser() if library else None
        self.lib_manifest = None
        self.unplaced: list[str] = []
        if self.lib_dir is None:
            self.placement = json.loads((self.root / "refs.json").read_text())
        else:
            self.lib_manifest = json.loads((self.lib_dir / "manifest.json").read_text())
            self._check_library(allow)
            self.placement = json.loads((self.lib_dir / "refs.json").read_text())
            missing = [b for b in self.manifest["bodies"] if b not in self.placement]
            # a training body the library cannot place is an error; held-out bodies exported after the library was
            # built are left out of this library's view, listed in ``unplaced``
            train = [b for b in missing if self.manifest["bodies"][b]["split"] == "train"]
            if train:
                raise LibraryError(f"library {self.lib_dir} has no placement for training bodies {train[:5]}")
            self.unplaced = missing
            self.manifest = {**self.manifest, "bodies": {k: v for k, v in self.manifest["bodies"].items() if k not in missing}}

    def _check_library(self, allow: tuple) -> None:
        """Content hashes against the library's manifest (two machines must have built the same library), and every
        clip's licence class in ``allow``: an internal-only or unknown clip is refused, never silently dropped."""
        m = self.lib_manifest
        for name, want in m["sha256"].items():
            got = file_sha256(self.lib_dir / name)
            if got != want:
                raise LibraryError(f"{self.lib_dir / name}: sha256 {got[:12]} differs from the manifest's {want[:12]}")
        bad = {c["id"]: c.get("licence_class", "unknown") for c in m["clips"] if c.get("licence_class", "unknown") not in allow}
        if bad:
            raise LibraryError(f"{len(bad)} clips with licence class outside {allow}: {list(bad.items())[:5]}")

    @property
    def licence(self) -> dict:
        """Licence classes of the clips in use, and the attributions a model trained on them must carry."""
        if self.lib_manifest is None:
            return {"classes": ["commercial"], "attributions": []}
        classes = sorted({c.get("licence_class", "unknown") for c in self.lib_manifest["clips"]})
        att = sorted({a for c in self.lib_manifest["clips"] for a in c.get("attribution", [])})
        out = {"classes": classes, "attributions": att, "library": str(self.lib_dir), "sha256": self.lib_manifest["sha256"]}
        if "startup-commercial" in classes:
            out["startup_commercial_basis"] = STARTUP_BASIS
        return out

    @cached_property
    def library(self) -> dict:
        with np.load((self.lib_dir or self.root) / "clips.npz") as z:
            return {k: z[k] for k in z.files}

    @cached_property
    def clip_info(self) -> dict:
        """clip -> its manifest row (source, category, split, ...); the committed clips: source 'real09'."""
        if self.lib_manifest is None:
            return {c: {"id": c, "source": "real09", "category": c} for c in self.clips}
        return {c["id"]: c for c in self.lib_manifest["clips"]}

    @cached_property
    def bodies(self) -> dict[str, BodyInfo]:
        out = {}
        for name, b in sorted(self.manifest["bodies"].items()):
            out[name] = BodyInfo(name, float(b["mass_kg"]), float(b["height_m"]), b["split"], b["group"], self.root / "bodies" / name)
        return out

    def split(self, split: str) -> list[str]:
        return [n for n, b in self.bodies.items() if b.split == split]

    @property
    def clips(self) -> list[str]:
        return [str(c) for c in self.library["clip_names"]]

    def text(self, clip: str) -> str:
        if self.lib_manifest is not None:
            return self.clip_info[clip].get("text", clip)
        return self.manifest["clips"][clip]

    def reference(self, body: str, clip: str) -> Reference:
        lib = self.library
        c = self.clips.index(clip)
        s, n = int(lib["starts"][c]), int(lib["lengths"][c])
        p = self.placement[body]
        pos = lib["root_pos"][s:s + n].astype(float) * p["root_scale"]
        pos[:, 2] -= p["floor_dz"][clip]
        wxyz = lib["root_wxyz"][s:s + n].astype(float)
        wxyz /= np.linalg.norm(wxyz, axis=1, keepdims=True)
        v, w = root_velocities(pos, wxyz, FPS)
        qpos = np.concatenate([pos, wxyz, lib["dof_pos"][s:s + n]], 1)
        qvel = np.concatenate([v, w, lib["dof_vel"][s:s + n]], 1)
        return Reference(body, clip, self.text(clip), qpos, qvel, lib["contacts"][s:s + n].copy())
