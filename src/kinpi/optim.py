"""Muon + AdamW hybrid optimizer (Keller Jordan / Moonlight RMS-matched Muon, as in supermimic-speedrun).

Applies 5-step Newton-Schulz orthogonalized Nesterov momentum to 2D hidden weight matrices, and standard
AdamW (fused on CUDA) to input stems, output heads, biases, LayerNorms and any non-2D parameters.
RMS scaling ``0.2 * sqrt(max(m, n))`` matches Muon's update norm to AdamW so one LR works across both groups.
"""

from __future__ import annotations

import math

import torch


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the orthogonal polar factor of a 2D matrix G via 5 Newton-Schulz iterations in bfloat16."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.mT
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


class _Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.95, nesterov: bool = True,
                 weight_decay: float = 0.0, ns_steps: int = 5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr, beta, nesterov, wd, steps = (group["lr"], group["momentum"], group["nesterov"],
                                             group["weight_decay"], group["ns_steps"])
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.lerp_(g, 1.0 - beta)
                u = g.lerp(buf, beta) if nesterov else buf
                u = zeropower_via_newtonschulz5(u, steps=steps)
                scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                if wd > 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(u, alpha=-lr * scale)
        return loss


class MuonAdam:
    """Hybrid optimizer: Muon on 2D hidden weight matrices, AdamW on stems, output heads and 1D parameters.

    Exposes ``param_groups``, ``zero_grad``, ``step`` and ``state_dict`` like a standard PyTorch optimizer so
    existing LR schedulers and training loops work unchanged.
    """

    def __init__(self, muon_params: list[torch.nn.Parameter], adam_decay_params: list[torch.nn.Parameter],
                 adam_nodecay_params: list[torch.nn.Parameter], lr: float = 1e-3, weight_decay: float = 0.0,
                 adam_betas: tuple[float, float] = (0.9, 0.95), momentum: float = 0.95, fused: bool = False):
        self.muon = (_Muon([{"params": muon_params, "weight_decay": weight_decay}], lr=lr, momentum=momentum)
                     if muon_params else None)
        adam_groups = []
        if adam_decay_params:
            adam_groups.append({"params": adam_decay_params, "weight_decay": weight_decay})
        if adam_nodecay_params:
            adam_groups.append({"params": adam_nodecay_params, "weight_decay": 0.0})
        fk = {"fused": True} if fused else {}
        self.adam = torch.optim.AdamW(adam_groups, lr=lr, betas=adam_betas, **fk) if adam_groups else None

    @property
    def param_groups(self) -> list[dict]:
        return (self.muon.param_groups if self.muon is not None else []) + (self.adam.param_groups if self.adam is not None else [])

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        if self.muon is not None:
            self.muon.step()
        if self.adam is not None:
            self.adam.step()

    def reset_state(self) -> None:
        """Clear momentum / second-moment buffers (used after policy EMA rollback)."""
        if self.muon is not None:
            self.muon.state.clear()
        if self.adam is not None:
            self.adam.state.clear()

    def state_dict(self) -> dict:
        return {"muon": None if self.muon is None else self.muon.state_dict(),
                "adam": None if self.adam is None else self.adam.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        if self.muon is not None and state.get("muon") is not None:
            self.muon.load_state_dict(state["muon"])
        if self.adam is not None and state.get("adam") is not None:
            self.adam.load_state_dict(state["adam"])


def split_muon_params(module: torch.nn.Module, hidden_linears: list[torch.nn.Linear]):
    """Partition ``module.parameters()`` into (muon_2d, adam_2d_decay, adam_1d_nodecay)."""
    muon_ids = {id(m.weight) for m in hidden_linears}
    muon_p, adam_dec, adam_no = [], [], []
    for p in module.parameters():
        if not p.requires_grad:
            continue
        if id(p) in muon_ids and p.ndim == 2:
            muon_p.append(p)
        elif p.ndim >= 2:
            adam_dec.append(p)
        else:
            adam_no.append(p)
    return muon_p, adam_dec, adam_no
