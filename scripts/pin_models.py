"""Regenerate src/callsubs/models.lock.json from the registry.

LFS files: sha256 from the Hugging Face API at the pinned revision.
Small non-LFS files: downloaded and hashed. llama.cpp archives: GitHub asset digests.

Usage: uv run python scripts/pin_models.py
"""

from __future__ import annotations

import hashlib
import json

import httpx

from callsubs.models import LLAMA_TAG, PINNED_LOCK, REGISTRY


def main() -> None:
    lock: dict[str, dict[str, str]] = {}
    with httpx.Client(follow_redirects=True, timeout=60) as c:
        for spec in REGISTRY.values():
            if spec.kind == "bin":
                rel = c.get(f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{LLAMA_TAG}").json()
                digests = {a["name"]: a.get("digest", "") for a in rel["assets"]}
                entry = {}
                for variant, asset in (("cpu", f"llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz"),
                                       ("vulkan", f"llama-{LLAMA_TAG}-bin-ubuntu-vulkan-x64.tar.gz")):
                    d = digests[asset]
                    assert d.startswith("sha256:"), asset
                    entry[f"llama-{LLAMA_TAG}-{variant}.tar.gz"] = d.removeprefix("sha256:")
                lock[spec.name] = entry
                continue
            assert spec.repo
            info = c.get(f"https://huggingface.co/api/models/{spec.repo}/revision/{spec.revision}",
                         params={"blobs": "true"}).json()
            sib = {s["rfilename"]: s for s in info["siblings"]}
            entry = {}
            for f in spec.files:
                lfs = (sib[f].get("lfs") or {}).get("sha256")
                if not lfs:
                    data = c.get(f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{f}").content
                    lfs = hashlib.sha256(data).hexdigest()
                entry[f] = lfs
            lock[spec.name] = entry
            print(spec.name, "ok")
    PINNED_LOCK.write_text(json.dumps(lock, indent=1, sort_keys=True) + "\n")
    print("wrote", PINNED_LOCK)


if __name__ == "__main__":
    main()
