"""Download released Kin-Pi pretrained checkpoints from GitHub Releases with SHA256 verification.

Usage:
    python scripts/download_weights.py                # default: kinpi_scaled.pt (13 MB)
    python scripts/download_weights.py --all          # download all 3 released models
    python scripts/download_weights.py --model kinpi_sim2real
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

RELEASE_BASE = "https://github.com/Naturalpad-studio/kin-pi/releases/download/v1.0.0"

MODELS: dict[str, tuple[str, str]] = {
    "kinpi_scaled": (
        "kinpi_scaled.pt",
        "67877c87b8e59e6fe46dd144f2f0b7659bf242b18eba676ddcb1d9479e977692",
    ),
    "kinpi_sim2real": (
        "kinpi_sim2real.pt",
        "6991385be129e80649c45a72866bca24a23cad23b78dcc268e88555275431b9b",
    ),
    "kinpi_base": (
        "kinpi_base.pt",
        "f9633e86cfe3136962ef60dd5b97c4aa0a44235ef13f06411eeede5c877ab27e",
    ),
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_model(name: str, out_dir: Path, force: bool = False) -> Path:
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(MODELS)}")
    fname, expected_prefix = MODELS[name]
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / fname
    if dest.exists() and not force:
        digest = _sha256(dest)
        if digest.startswith(expected_prefix):
            print(f"[ok] {dest} already present (sha256={digest[:12]}...)")
            return dest
        print(f"[warn] {dest} checksum mismatch; re-downloading...")

    url = f"{RELEASE_BASE}/{fname}"
    tmp = dest.with_suffix(".pt.part")
    print(f"Downloading {url} -> {dest} ...")
    urllib.request.urlretrieve(url, tmp)
    digest = _sha256(tmp)
    if not digest.startswith(expected_prefix):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch for {fname}: got {digest[:12]}, expected {expected_prefix}")
    tmp.replace(dest)
    print(f"[ok] Saved {dest} ({dest.stat().st_size / 1e6:.2f} MB, sha256={digest[:12]}...)")
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description="Download released Kin-Pi checkpoints.")
    ap.add_argument("--model", choices=list(MODELS), default="kinpi_scaled")
    ap.add_argument("--all", action="store_true", help="Download all three released checkpoints.")
    ap.add_argument("--out", type=Path, default=Path("checkpoints"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    targets = list(MODELS) if args.all else [args.model]
    for m in targets:
        download_model(m, args.out, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
