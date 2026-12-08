"""References of every pool body on the GPU: placed qpos/qvel per (body, frame) and FK of the
reference (segment positions, orientations, velocities) for rewards, goals and resets."""

from __future__ import annotations

from functools import cached_property

import numpy as np
import torch

from kinpi.data import Dataset
from kinpi.kinematics import BodyParams, Tree, forward_kinematics


RELAX_AIR_M = 0.12  # flight: all foot origins above this (m, shipped body; x the body's root scale)
RELAX_TILT_RATE = 4.0  # rad/s of pitch / roll (horizontal part of the root's world angular velocity)
RELAX_PAD = 3  # frames


class RefBank:
    """Frames of all clips concatenated (library order), one row per body of ``bodies``."""

    def __init__(self, ds: Dataset, bodies: list[str], tree: Tree, kin: BodyParams, device="cuda:0", clips: list[str] | None = None):
        self.bodies, self.device = bodies, torch.device(device)
        self.clips = clips or ds.clips
        qp, qv = [], []
        for b in bodies:
            refs = [ds.reference(b, c) for c in self.clips]
            qp.append(np.concatenate([r.qpos for r in refs]))
            qv.append(np.concatenate([r.qvel for r in refs]))
        lengths = np.array([len(ds.reference(bodies[0], c)) for c in self.clips])
        starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        self.F = int(lengths.sum())
        clip_of = np.repeat(np.arange(len(self.clips)), lengths)
        self.clip_of = torch.tensor(clip_of, device=self.device)
        self.clip_start = torch.tensor(starts[clip_of], device=self.device)
        self.clip_end = torch.tensor((starts + lengths)[clip_of], device=self.device)  # exclusive
        self.qpos = torch.tensor(np.stack(qp), dtype=torch.float32, device=self.device)  # [K, F, 59]
        self.qvel = torch.tensor(np.stack(qv), dtype=torch.float32, device=self.device)  # [K, F, 58]
        K, segs = len(bodies), torch.as_tensor(tree.segments, device=self.device)
        self.seg_pos = torch.zeros(K, self.F, len(segs), 3, device=self.device)
        self.seg_rot = torch.zeros(K, self.F, len(segs), 3, 3, device=self.device)
        self.seg_vel = torch.zeros_like(self.seg_pos)
        self.seg_angvel = torch.zeros_like(self.seg_pos)
        with torch.no_grad():
            for k in range(K):
                p = kin.index(torch.full((self.F,), k, device=kin.body_pos.device)).to_device(self.device)
                out = forward_kinematics(tree, p, self.qpos[k], self.qvel[k])
                self.seg_pos[k], self.seg_rot[k] = out.xpos[:, segs], out.xmat[:, segs]
                self.seg_vel[k], self.seg_angvel[k] = out.vel[:, segs], out.angvel[:, segs]

    def window(self, k: torch.Tensor, f: torch.Tensor, n: int) -> torch.Tensor:
        """[W, n] frame indices f+1 .. f+n clamped to the last frame of each world's clip."""
        idx = f[:, None] + torch.arange(1, n + 1, device=self.device)[None]
        return torch.minimum(idx, (self.clip_end[f] - 1)[:, None])

    def sample_starts(self, n: int, margin: int, gen: torch.Generator | None = None) -> torch.Tensor:
        """Uniform frames with at least ``margin`` frames left in their clip."""
        ok = torch.nonzero(self.clip_end - torch.arange(self.F, device=self.device) > margin)[:, 0]
        return ok[torch.randint(len(ok), (n,), device=self.device, generator=gen)]

    def segments(self, k: torch.Tensor, f: torch.Tensor):
        """(pos, rot, vel, angvel) of the reference segments at (body, frame) pairs [n]."""
        return self.seg_pos[k, f], self.seg_rot[k, f], self.seg_vel[k, f], self.seg_angvel[k, f]


class _HostView:
    """``__cuda_array_interface__`` of a pinned host tensor: under unified addressing (64-bit Linux), page-locked host
    memory is mapped into the device's address space at the same address, so CUDA kernels read it in place."""

    def __init__(self, t: torch.Tensor):
        typestr = {torch.float32: "<f4", torch.int64: "<i8", torch.bool: "|b1"}[t.dtype]
        self.__cuda_array_interface__ = {"shape": tuple(t.shape), "typestr": typestr, "data": (t.data_ptr(), False),
                                         "version": 3, "strides": None}


def host_resident(x: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (a ``device`` tensor aliasing ``x`` copied to pinned host memory, that host tensor). Indexing the first
    gathers rows over PCIe inside the kernel (zero-copy): no device copy of the array, no host synchronisation. The
    host tensor must outlive the view."""
    host = x.detach().to("cpu").contiguous().pin_memory()
    return torch.as_tensor(_HostView(host), device=device), host


class _Placed:
    """``bank.qpos[k, f, ...]`` / ``bank.qvel[k, f, ...]`` computed on the fly from canonical frames (broadcasting
    index tensors, trailing indices applied to the result), so the call sites of RefBank's tensors keep working."""

    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, idx):
        k, f, *rest = idx
        k, f = torch.broadcast_tensors(torch.as_tensor(k), torch.as_tensor(f))
        out = self.fn(k.reshape(-1), f.reshape(-1))
        out = out.reshape(*k.shape, out.shape[-1])
        return out[(..., *rest)] if rest else out


class ClipBank:
    """Reference storage at scale: only the canonical clip frames live on the GPU (root on the shipped
    body, root rotation, hinge angles and velocities, root velocities), plus each body's placement (root scale k and
    per-clip floor offset dz). Placed qpos/qvel are gathered on the fly; segment kinematics come from batched forward
    kinematics of the (body, frame) pairs asked for (``segments``). Same interface as RefBank otherwise.

    ``store="pinned"`` keeps the canonical frames in pinned host RAM instead:
    every gather reads only the frames a step asks for, over PCIe, with identical results."""

    def __init__(self, ds: Dataset, bodies: list[str], tree: Tree, kin: BodyParams, device="cuda:0", clips: list[str] | None = None,
                 store: str = "gpu"):
        from kinpi.data import FPS, root_velocities

        self.bodies, self.device, self.tree = bodies, torch.device(device), tree
        self.kin = kin.to_device(self.device)
        self.clips = clips or ds.clips
        lib = ds.library
        names = [str(c) for c in lib["clip_names"]]
        cols = {k: [] for k in ("root_pos", "root_wxyz", "dof_pos", "dof_vel", "v", "w")}
        lengths = []
        for c in self.clips:
            i = names.index(c)
            s, n = int(lib["starts"][i]), int(lib["lengths"][i])
            pos = lib["root_pos"][s:s + n].astype(float)
            q = lib["root_wxyz"][s:s + n].astype(float)
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            v, w = root_velocities(pos, q, FPS)  # per clip, as Dataset.reference (linear in the root scale)
            for key, x in (("root_pos", pos), ("root_wxyz", q), ("dof_pos", lib["dof_pos"][s:s + n]),
                           ("dof_vel", lib["dof_vel"][s:s + n]), ("v", v), ("w", w)):
                cols[key].append(x)
            lengths.append(n)
        if store not in ("gpu", "pinned"):
            raise ValueError(f"store {store!r}: 'gpu' or 'pinned'")
        self.store, self._host = store, []
        pinned = store == "pinned" and self.device.type == "cuda"

        def t(x):
            x = torch.tensor(np.concatenate(x), dtype=torch.float32)
            if not pinned:
                return x.to(self.device)
            view, host = host_resident(x, self.device)
            self._host.append(host)
            return view

        self._root, self._wxyz, self._dof, self._dofv, self._v, self._w = (t(cols[k]) for k in cols)
        lengths = np.array(lengths)
        starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        self.F = int(lengths.sum())
        clip_of = np.repeat(np.arange(len(self.clips)), lengths)
        self.clip_of = torch.tensor(clip_of, device=self.device)
        self.clip_start = torch.tensor(starts[clip_of], device=self.device)
        self.clip_end = torch.tensor((starts + lengths)[clip_of], device=self.device)  # exclusive
        pl = ds.placement
        self.k = torch.tensor([pl[b]["root_scale"] for b in bodies], dtype=torch.float32, device=self.device)  # [K]
        self.dz = torch.tensor([[pl[b]["floor_dz"][c] for c in self.clips] for b in bodies], dtype=torch.float32,
                               device=self.device)  # [K, C]
        self.segs = torch.as_tensor(tree.segments, device=self.device)
        self.qpos = _Placed(self._qpos)
        self.qvel = _Placed(self._qvel)
        self.cache_on, self._cache = False, None  # see prefetch

    def _cols(self, f):
        """(root, wxyz, dof, dofv, v, w) rows of frames f: from the prefetched device cache while one is on."""
        if self.cache_on:
            i = self._slot[f]
            return tuple(c[i] for c in self._cache)
        return self._root[f], self._wxyz[f], self._dof[f], self._dofv[f], self._v[f], self._w[f]

    def prefetch(self, f: torch.Tensor, capacity: int) -> None:
        """Pinned store only: copy the frames ``f`` (any shape) into a device cache of ``capacity`` rows that every
        gather reads until ``release``. The imagined rollout's frames are known when it starts (its start frames + the
        horizon and the goal's lookahead), so it reads them from device memory instead of over PCIe at each step.
        Every frame read while the cache is on must have been prefetched."""
        if not self._host:
            return
        u = torch.unique(f.reshape(-1))
        if len(u) > capacity:
            raise ValueError(f"prefetch of {len(u)} frames > capacity {capacity}")
        if self._cache is None or len(self._cache[0]) != capacity:
            src = (self._root, self._wxyz, self._dof, self._dofv, self._v, self._w)
            self._cache = tuple(torch.zeros(capacity, x.shape[1], device=self.device) for x in src)
            self._slot = torch.zeros(self.F, dtype=torch.long, device=self.device)
        for c, x in zip(self._cache, (self._root, self._wxyz, self._dof, self._dofv, self._v, self._w)):
            c[: len(u)] = x[u]
        self._slot[u] = torch.arange(len(u), device=self.device)
        self.cache_on = True

    def release(self) -> None:
        self.cache_on = False

    def _qpos(self, k, f):
        root, wxyz, dof, _, _, _ = self._cols(f)
        pos = root * self.k[k, None]
        pos = torch.cat([pos[:, :2], pos[:, 2:] - self.dz[k, self.clip_of[f]][:, None]], 1)
        return torch.cat([pos, wxyz, dof], 1)

    def _qvel(self, k, f):
        _, _, _, dofv, v, w = self._cols(f)
        return torch.cat([v * self.k[k, None], w, dofv], 1)

    def segments(self, k: torch.Tensor, f: torch.Tensor):
        """(pos, rot, vel, angvel) of the reference segments at (body, frame) pairs [n]: one batched FK."""
        out = forward_kinematics(self.tree, self.kin.index(k), self._qpos(k, f), self._qvel(k, f))
        s = self.segs
        return out.xpos[:, s], out.xmat[:, s], out.vel[:, s], out.angvel[:, s]

    @cached_property
    def relaxed(self) -> torch.Tensor:
        """[K, F] (body, frame) pairs where the collector's tilt / height grace window applies: the
        body's placed reference is in flight (every Foot / ToeBase origin above RELAX_AIR_M x the body's root scale, so
        the threshold follows the leg length: internal) or pitching / rolling faster than RELAX_TILT_RATE (the same for
        every body); widened by RELAX_PAD frames on each side within the clip (takeoff and landing)."""
        tree, dev = self.tree, self.device
        feet = torch.tensor([tree.body_names.index(n) for n in ("LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase")], device=dev)
        K = len(self.k)
        out = torch.zeros(K, self.F, dtype=torch.bool, device=dev)
        for s in range(0, self.F, 65536):
            f = torch.arange(s, min(self.F, s + 65536), device=dev)
            turn = None
            for b in range(K):
                k = torch.full_like(f, b)
                fk = forward_kinematics(tree, self.kin.index(k), self._qpos(k, f))
                air = (fk.xpos[:, feet, 2] > RELAX_AIR_M * self.k[b]).all(1)
                if turn is None:
                    w = torch.einsum("nij,nj->ni", fk.xmat[:, 1], self._w[f])  # root angular velocity, world frame
                    turn = w[:, :2].norm(dim=1) > RELAX_TILT_RATE
                out[b, f] = air | turn
        pad = out.clone()
        for d in range(1, RELAX_PAD + 1):
            idx = torch.arange(self.F, device=dev)
            for j in (idx - d, idx + d):
                ok = (j >= self.clip_start) & (j < self.clip_end)
                pad |= ok & out[:, j.clamp(0, self.F - 1)]
        return pad

    @property
    def nbytes(self) -> int:
        """Bytes of the store in device memory (the pinned frames are host RAM: ``host_nbytes``)."""
        frames = () if self._host else (self._root, self._wxyz, self._dof, self._dofv, self._v, self._w)
        return sum(x.numel() * x.element_size() for x in (*frames, self.clip_of, self.clip_start, self.clip_end, self.k, self.dz))

    @property
    def host_nbytes(self) -> int:
        return sum(x.numel() * x.element_size() for x in self._host)

    window = RefBank.window
    sample_starts = RefBank.sample_starts
