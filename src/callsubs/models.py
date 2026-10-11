"""Model registry, download with resume, sha256 verification (CONFIG.md §3).

Checksums are pinned in ``models.lock.json`` next to this module (shipped with the
package). Files without a pinned checksum are hashed on first download and recorded in the
user lock ``<models_dir>/models.lock.json``; later ``verify`` runs compare against it.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from callsubs import logs, paths
from callsubs.proc import no_console

log = logs.get("models")

Kind = Literal["vad", "asr", "mt", "llm", "bin", "tts", "speaker", "separation"]
PINNED_LOCK = Path(__file__).with_name("models.lock.json")
LLAMA_TAG = "b11524"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    kind: Kind
    files: tuple[str, ...]
    size_mb: int
    license: str
    description: str
    repo: str | None = None
    revision: str = "main"
    url: str | None = None  # direct URL (single archive) instead of an HF repo
    default: bool = False
    languages: tuple[str, ...] = ()


# the curated Piper voices (tts/voices.json): pinned HF revision, sha256 in models.lock.json
PIPER_VOICES: list[dict[str, Any]] = json.loads(Path(__file__).with_name("tts").joinpath("voices.json").read_text())


def voice_info(name: str) -> dict[str, Any] | None:
    """Catalogue entry of a registry voice ``piper-<voice>``."""
    return next((v for v in PIPER_VOICES if f"piper-{v['voice']}" == name), None)


def _piper(voice: str, rev: str, lang: str, size_mb: int, note: str) -> ModelSpec:
    """A Piper voice packaged for sherpa-onnx (synthesis for dubbing, DL-55)."""
    return ModelSpec(
        name=f"piper-{voice}",
        kind="tts",
        repo=f"csukuangfj/vits-piper-{voice}",
        revision=rev,
        files=(f"{voice}.onnx", "tokens.txt"),
        size_mb=size_mb,
        license="MIT (Piper voice; see MODEL_CARD of the voice)",
        description=f"Piper voice {voice} — {note}",
        languages=(lang,),
    )


def _nemotron(chunk: int, rev: str, default: bool) -> ModelSpec:
    return ModelSpec(
        name=f"nemotron-3.5-{chunk}ms-int8",
        kind="asr",
        repo=f"csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-{chunk}ms-int8-2026-06-11",
        revision=rev,
        files=("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"),
        size_mb=680,
        license="NVIDIA OpenMDW 1.1",
        description=f"Nemotron 3.5 ASR Streaming 0.6B, sherpa-onnx INT8, chunk {chunk} ms",
        default=default,
    )


REGISTRY: dict[str, ModelSpec] = {
    m.name: m
    for m in (
        ModelSpec(
            name="silero-vad",
            kind="vad",
            repo="onnx-community/silero-vad",
            revision="e71cae966052b992a7eca6b17738916ce0eca4ec",
            files=("onnx/model.onnx",),
            size_mb=2,
            license="MIT",
            description="Silero VAD v5 ONNX",
            default=True,
        ),
        _nemotron(320, "424ce58898995b713f84341f2e1492f9207a26aa", True),
        _nemotron(160, "b3a4dbde84fba1a13cb4270e6730b525ac6a2db6", False),
        ModelSpec(
            name="nemotron-3.5-320ms-fp32",
            kind="asr",
            repo="csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-320ms-2026-06-11",
            revision="9fafa57a2ba5f3bab0823274b7543fb353e53ffd",
            files=("encoder.onnx", "encoder.data", "decoder.onnx", "joiner.onnx", "tokens.txt"),
            size_mb=2480,
            license="NVIDIA OpenMDW 1.1",
            description="Nemotron 3.5 fp32, chunk 320 ms — for the CUDA build of sherpa-onnx "
                        "(scripts/enable-cuda-asr.sh)",
        ),
        ModelSpec(
            name="nemotron-3.5-160ms-fp32",
            kind="asr",
            repo="csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-2026-06-11",
            revision="44d1e59cb0f8d6f91dc32cb2af4a76b6130393f6",
            files=("encoder.onnx", "encoder.data", "decoder.onnx", "joiner.onnx", "tokens.txt"),
            size_mb=2480,
            license="NVIDIA OpenMDW 1.1",
            description="Nemotron 3.5 fp32, chunk 160 ms — GPU only (same weights as 320 ms fp32)",
        ),
        ModelSpec(
            name="qwen3-4b-instruct-q4",
            kind="llm",
            repo="unsloth/Qwen3-4B-Instruct-2507-GGUF",
            revision="a06e946bb6b655725eafa393f4a9745d460374c9",
            files=("Qwen3-4B-Instruct-2507-Q4_K_M.gguf",),
            size_mb=2382,
            license="Apache-2.0",
            description="Qwen3-4B-Instruct-2507 GGUF Q4_K_M — local reply suggestions (assist)",
        ),
        ModelSpec(
            name="hy-mt2-1.8b-q4",
            kind="mt",
            repo="tencent/Hy-MT2-1.8B-GGUF",
            revision="a0c709d9fac510f2c807aa3af52872340dc37a4a",
            files=("Hy-MT2-1.8B-Q4_K_M.gguf",),
            size_mb=1081,
            license="Apache-2.0",
            description="Tencent Hy-MT2-1.8B GGUF Q4_K_M (llama.cpp)",
            default=True,
        ),
        ModelSpec(
            name="hy-mt2-7b-q4",
            kind="mt",
            repo="tencent/Hy-MT2-7B-GGUF",
            revision="ab8472660ac61fac25f1af43fac2599d52a8a775",
            files=("Hy-MT2-7B-Q4_K_M.gguf",),
            size_mb=4411,
            license="Apache-2.0",
            description="Tencent Hy-MT2-7B GGUF Q4_K_M (GPU >= 8 GB)",
        ),
        ModelSpec(
            name="hy-mt2-1.8b-2bit",
            kind="mt",
            repo="tencent/Hy-MT2-1.8B-2Bit-GGUF",
            revision="b630487d19ab7f336664a15b07c638d0d1071471",
            files=("Hy-MT2-1.8B-2Bit.gguf",),
            size_mb=573,
            license="Apache-2.0",
            description="Hy-MT2-1.8B 2-bit (needs llama.cpp with STQ kernel, DL-7)",
        ),
        ModelSpec(
            name="translategemma-4b-q4",
            kind="mt",
            repo="mradermacher/translategemma-4b-it-GGUF",
            revision="d37868f759d2f817a43d28dd80cf9f982ffa62fd",
            files=("translategemma-4b-it.Q4_K_M.gguf",),
            size_mb=2375,
            license="Gemma Terms of Use",
            description="TranslateGemma 4B GGUF Q4_K_M (alternative local MT)",
        ),
        ModelSpec(
            name="whisper-large-v3-turbo",
            kind="asr",
            repo="deepdml/faster-whisper-large-v3-turbo-ct2",
            revision="4df90f75321148c3a29a9e2351b7ddf8f5b115a8",
            files=("config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"),
            size_mb=1550,
            license="MIT",
            description="faster-whisper large-v3-turbo (CTranslate2) for whisper-chunked fallback",
        ),
        ModelSpec(
            name="wespeaker-resnet34",
            kind="speaker",
            url="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
                "wespeaker_en_voxceleb_resnet34_LM.onnx",
            files=("wespeaker_en_voxceleb_resnet34_LM.onnx",),
            size_mb=27,
            default=True,
            license="Apache-2.0 (WeSpeaker)",
            description="Speaker embeddings (WeSpeaker ResNet34, VoxCeleb) — who is speaking (DL-69)",
        ),
        ModelSpec(
            name="uvr-mdxnet-9482",
            kind="separation",
            url="https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/"
                "UVR_MDXNET_9482.onnx",
            files=("UVR_MDXNET_9482.onnx",),
            size_mb=30,
            license="MIT (Ultimate Vocal Remover models, github.com/Anjok07/ultimatevocalremovergui)",
            description="Voice / background separation in real time (UVR MDX-Net, GPU) for dubbing (DL-76)",
        ),
        ModelSpec(
            name="uvr-mdx-net-voc-ft",
            kind="separation",
            url="https://github.com/k2-fsa/sherpa-onnx/releases/download/source-separation-models/"
                "UVR-MDX-NET-Voc_FT.onnx",
            files=("UVR-MDX-NET-Voc_FT.onnx",),
            size_mb=67,
            license="MIT (Ultimate Vocal Remover models, github.com/Anjok07/ultimatevocalremovergui)",
            description="Voice / background separation, better quality, 2× the GPU time (DL-81)",
        ),
        ModelSpec(
            name="espeak-ng-data",
            kind="tts",
            url="https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/espeak-ng-data.tar.bz2",
            files=("espeak-ng-data/phontab",),
            size_mb=7,
            license="GPL-3.0 (espeak-ng data)",
            description="espeak-ng phoneme data shared by the Piper voices (sherpa-onnx)",
        ),
        *(_piper(v["voice"], v["rev"], v["lang"], v["size_mb"], f"{v['lang']}, {v['gender']}") for v in PIPER_VOICES),
        ModelSpec(
            name="llama-server",
            kind="bin",
            url=f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{{asset}}",
            files=("llama-server",),
            size_mb=31,
            license="MIT",
            description=f"llama.cpp {LLAMA_TAG} release binary (Vulkan build if a Vulkan GPU is present)",
        ),
    )
}


USER_KINDS: tuple[Kind, ...] = ("mt", "llm", "tts")  # these plug in without code: any GGUF / Piper voice


def user_catalog_path() -> Path:
    return paths.config_dir() / "models.toml"


def load_user_models(path: Path | None = None) -> list[str]:
    """``~/.config/callsubs/models.toml``: my own models next to the built-in ones (DL-66), e.g.

        [models.my-translator]
        kind = "mt"                       # mt / llm: a GGUF for llama-server; tts: a Piper voice (onnx + tokens)
        repo = "someone/Some-MT-GGUF"
        revision = "<commit sha>"         # pin it: the files are hashed on the first download (TOFU)
        files = ["model-Q4_K_M.gguf"]
        size_mb = 4500
        license = "Apache-2.0"
        languages = ["ru", "en"]          # tts: the voice's language

    Then ``[mt.local] model = "my-translator"`` (or the panel's model lists) uses it. Built-in names
    cannot be replaced. Returns the names added; broken entries are skipped with a warning."""
    import tomllib

    p = path or user_catalog_path()
    if not p.is_file():
        return []
    try:
        data = tomllib.loads(p.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        log.warning("user model catalogue unreadable", path=str(p), error=str(e))
        return []
    added: list[str] = []
    for name, m in (data.get("models") or {}).items():
        try:
            if name in REGISTRY:
                raise ValueError("a built-in model has this name")
            kind = m["kind"]
            if kind not in USER_KINDS:
                raise ValueError(f"kind must be one of {', '.join(USER_KINDS)}")
            files = tuple(str(f) for f in m["files"])
            if not files or any(".." in f or f.startswith("/") for f in files):
                raise ValueError("files must be relative paths inside the repo")
            REGISTRY[name] = ModelSpec(
                name=name, kind=kind, repo=str(m["repo"]), revision=str(m.get("revision", "main")), files=files,
                size_mb=int(m.get("size_mb", 0)), license=str(m.get("license", "see the model card")),
                description=str(m.get("description", "user model")),
                languages=tuple(str(x) for x in m.get("languages", ())))
            if REGISTRY[name].revision == "main":
                log.warning("user model is not pinned to a revision", model=name)
            added.append(name)
        except (KeyError, TypeError, ValueError) as e:
            log.warning("user model skipped", model=name, error=str(e))
    return added


def model_dir(name: str, root: Path | None = None) -> Path:
    return (root or paths.models_dir()) / name


def model_path(name: str, file: str | None = None, root: Path | None = None) -> Path:
    spec = REGISTRY[name]
    return model_dir(name, root) / (file or spec.files[0])


def is_installed(name: str, root: Path | None = None) -> bool:
    spec = REGISTRY[name]
    if spec.kind == "bin":
        return llama_server_bin() is not None
    return all((model_dir(name, root) / f).is_file() for f in spec.files)


def _load_lock(path: Path) -> dict[str, dict[str, str]]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {k: dict(v) for k, v in data.items()} if isinstance(data, dict) else {}


def pinned_sha256(name: str, file: str) -> str | None:
    return _load_lock(PINNED_LOCK).get(name, {}).get(file)


def _user_lock_path(root: Path | None) -> Path:
    return (root or paths.models_dir()) / "models.lock.json"


def _record_user_sha(name: str, file: str, digest: str, root: Path | None) -> None:
    p = _user_lock_path(root)
    lock = _load_lock(p)
    lock.setdefault(name, {})[file] = digest
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(lock, indent=1, sort_keys=True) + "\n")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def expected_sha256(name: str, file: str, root: Path | None = None) -> str | None:
    return pinned_sha256(name, file) or _load_lock(_user_lock_path(root)).get(name, {}).get(file)


def verify(name: str, root: Path | None = None) -> dict[str, str]:
    """{file: "ok" | "missing" | "mismatch" | "unpinned"} for every file of a model."""
    spec = REGISTRY[name]
    out: dict[str, str] = {}
    if spec.kind == "bin":
        return {"llama-server": "ok" if llama_server_bin() else "missing"}
    for f in spec.files:
        p = model_dir(name, root) / f
        if not p.is_file():
            out[f] = "missing"
            continue
        exp = expected_sha256(name, f, root)
        if exp is None:
            out[f] = "unpinned"
        else:
            out[f] = "ok" if sha256_file(p) == exp else "mismatch"
    return out


ProgressCb = Callable[[str, int, int], None]


def _download_url(url: str, dest: Path, progress: ProgressCb | None = None) -> None:
    """HTTP download with resume into ``dest`` (``.part`` while in progress)."""
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=60) as r:
        if r.status_code == 416:  # already complete
            part.replace(dest)
            return
        r.raise_for_status()
        if have and r.status_code != 206:
            have = 0
        total = int(r.headers.get("content-length", 0)) + have
        with open(part, "ab" if have else "wb") as f:
            done = have
            for block in r.iter_bytes(1 << 20):
                f.write(block)
                done += len(block)
                if progress:
                    progress(dest.name, done, total)
    part.replace(dest)


def _hf_url(repo: str, revision: str, file: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{file}"


def download(name: str, root: Path | None = None, progress: ProgressCb | None = None, force: bool = False) -> Path:
    """Download (resumable) and verify a registry entry. Returns the model directory."""
    spec = REGISTRY[name]
    if spec.kind == "bin":
        return install_llama_server(progress=progress)
    d = model_dir(name, root)
    if spec.url is not None:
        return _download_archive(name, d, progress, force)
    for f in spec.files:
        dest = d / f
        exp = expected_sha256(name, f, root)
        if dest.is_file() and not force:
            if exp is None or sha256_file(dest) == exp:
                if exp is None:
                    _record_user_sha(name, f, sha256_file(dest), root)
                continue
            log.warning("checksum mismatch, re-downloading", model=name, file=f)
            dest.unlink()
        assert spec.repo is not None
        dest.parent.mkdir(parents=True, exist_ok=True)
        _download_url(_hf_url(spec.repo, spec.revision, f), dest, progress)
        digest = sha256_file(dest)
        if exp is not None and digest != exp:
            dest.unlink()
            raise RuntimeError(f"{name}/{f}: sha256 mismatch (expected {exp}, got {digest})")
        if exp is None:
            _record_user_sha(name, f, digest, root)
        log.info("downloaded", model=name, file=f, mb=round(dest.stat().st_size / 1e6))
    return d


def _download_archive(name: str, d: Path, progress: ProgressCb | None, force: bool) -> Path:
    """A model shipped as one .tar.* archive: sha256-checked, unpacked with the safe "data" filter."""
    spec = REGISTRY[name]
    assert spec.url is not None
    if is_installed(name) and not force:
        return d
    key = spec.url.rsplit("/", 1)[1]
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / key
        _download_url(spec.url, archive, progress)
        digest = sha256_file(archive)
        exp = expected_sha256(name, key)
        if exp is not None and digest != exp:
            raise RuntimeError(f"{name}: archive sha256 mismatch (expected {exp}, got {digest})")
        if exp is None:
            _record_user_sha(name, key, digest, None)
        d.mkdir(parents=True, exist_ok=True)
        if not key.endswith((".tar.bz2", ".tar.gz", ".tgz", ".tar.xz", ".tar")):
            shutil.copyfile(archive, d / spec.files[0])  # a single model file
        else:
            with tarfile.open(archive) as tar:
                tar.extractall(d, filter="data")
    log.info("downloaded", model=name, archive=key)
    return d


# ---------------------------------------------------------------- llama-server binary


def vulkan_devices() -> tuple[str, ...]:
    """Names of Vulkan devices from ``vulkaninfo --summary``.

    Not cached: render-node access is granted by logind only to the ACTIVE session, so a GPU can
    disappear (``Permission denied`` on /dev/dri/renderD*) when the user switches away.
    """
    exe = shutil.which("vulkaninfo")
    if not exe:
        return _windows_gpus() if sys.platform == "win32" else ()
    try:
        out = subprocess.run([exe, "--summary"], capture_output=True, text=True, timeout=30,
                             **no_console()).stdout
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("vulkaninfo failed", error=str(e))
        return ()
    return tuple(ln.split("=", 1)[1].strip() for ln in out.splitlines() if "deviceName" in ln)


def _windows_gpus() -> tuple[str, ...]:
    """Windows without vulkaninfo: the display adapters, if a Vulkan driver (vulkan-1.dll) is installed."""
    system = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32"
    if not (system / "vulkan-1.dll").is_file():
        return ()
    shell = system / "WindowsPowerShell" / "v1.0" / "powershell.exe"  # absolute: never one found via PATH/cwd
    if not shell.is_file():
        return ()
    try:
        out = subprocess.run([str(shell), "-NoProfile", "-Command",
                              "Get-CimInstance Win32_VideoController | ForEach-Object Name"],
                             capture_output=True, text=True, timeout=20, **no_console()).stdout
    except (OSError, subprocess.SubprocessError):
        return ()
    return tuple(n.strip() for n in out.splitlines() if n.strip() and "basic display" not in n.lower())


def nvidia_ok() -> bool:
    """An NVIDIA GPU with a working driver (``nvidia-smi -L`` succeeds)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        return subprocess.run([exe, "-L"], capture_output=True, timeout=10, **no_console()).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def has_vulkan_gpu() -> bool:
    """True if vulkaninfo lists a non-software device (DL-6)."""
    return any("llvmpipe" not in d.lower() and "swiftshader" not in d.lower() for d in vulkan_devices())


def _llama_root() -> Path:
    return paths.bin_dir() / "llama.cpp"


def _exe(name: str) -> str:
    return f"{name}.exe" if sys.platform == "win32" else name


# (system, variant) → the release asset of LLAMA_TAG; the lock key is "llama-<tag>-<variant>.<ext>"
LLAMA_ASSETS = {
    ("linux", "cpu"): "llama-{tag}-bin-ubuntu-x64.tar.gz",
    ("linux", "vulkan"): "llama-{tag}-bin-ubuntu-vulkan-x64.tar.gz",
    ("win32", "win-cpu"): "llama-{tag}-bin-win-cpu-x64.zip",
    ("win32", "win-vulkan"): "llama-{tag}-bin-win-vulkan-x64.zip",  # any GPU vendor
    ("darwin", "macos-arm64"): "llama-{tag}-bin-macos-arm64.tar.gz",  # Metal built in
    ("darwin", "macos-x64"): "llama-{tag}-bin-macos-x64.tar.gz",
}


def llama_variant(system: str | None = None, machine: str | None = None, vulkan: bool | None = None) -> str:
    """Which prebuilt llama.cpp fits this computer."""
    system = system or sys.platform
    machine = (machine or platform.machine()).lower()
    if system == "darwin":
        return "macos-arm64" if machine in ("arm64", "aarch64") else "macos-x64"
    if machine not in ("x86_64", "amd64"):
        raise RuntimeError("prebuilt llama.cpp binaries are only fetched for x86_64; build llama.cpp yourself")
    gpu = has_vulkan_gpu() if vulkan is None else vulkan
    if system == "win32":
        return "win-vulkan" if gpu else "win-cpu"
    return "vulkan" if gpu else "cpu"


def llama_asset(variant: str, system: str | None = None) -> tuple[str, str]:
    """(asset file name, lock key) for a variant."""
    asset = LLAMA_ASSETS[(system or sys.platform, variant)].format(tag=LLAMA_TAG)
    ext = "zip" if asset.endswith(".zip") else "tar.gz"
    return asset, f"llama-{LLAMA_TAG}-{variant}.{ext}"


def llama_server_bin(configured: str = "auto") -> Path | None:
    if configured != "auto":
        p = Path(configured).expanduser()
        found = shutil.which(str(p)) if not p.is_absolute() else (str(p) if p.is_file() else None)
        return Path(found) if found else None
    local = _llama_root() / _exe("llama-server")
    if local.is_file() and (sys.platform == "win32" or os.access(local, os.X_OK)):
        return local
    found = shutil.which("llama-server")
    return Path(found) if found else None


def llama_server_has_gpu_backend(binary: Path) -> bool:
    if sys.platform == "darwin":
        return platform.machine().lower() == "arm64"  # the arm64 build uses Metal
    d = binary.resolve().parent
    return any(any(d.glob(f"{p}{ext}")) for p in ("libggml-vulkan*", "libggml-cuda*", "ggml-vulkan*", "ggml-cuda*")
               for ext in (".so*", ".dll"))


def install_llama_server(variant: str | None = None, progress: ProgressCb | None = None) -> Path:
    variant = variant if variant is not None else llama_variant()
    asset, lock_key = llama_asset(variant)
    spec = REGISTRY["llama-server"]
    assert spec.url is not None
    url = spec.url.format(asset=asset)
    exp = pinned_sha256("llama-server", lock_key)
    if exp is None:
        raise RuntimeError(f"no pinned sha256 for {lock_key}: refusing an unchecked binary")
    target = paths.bin_dir() / f"llama-{LLAMA_TAG}-{variant}"
    with tempfile.TemporaryDirectory(dir=paths.data_dir() if paths.data_dir().exists() else None) as tmp:
        archive = Path(tmp) / lock_key
        _download_url(url, archive, progress)
        digest = sha256_file(archive)
        if digest != exp:
            raise RuntimeError(f"llama.cpp archive sha256 mismatch: expected {exp}, got {digest}")
        unpack = Path(tmp) / "x"
        if lock_key.endswith(".zip"):
            import zipfile

            with zipfile.ZipFile(archive) as z:
                for m in z.infolist():  # no absolute paths or "..": the same rule as tarfile's "data" filter
                    if m.filename.startswith(("/", "\\")) or ".." in Path(m.filename).parts:
                        raise RuntimeError(f"unsafe path in the llama.cpp archive: {m.filename}")
                z.extractall(unpack)
        else:
            with tarfile.open(archive) as tar:
                tar.extractall(unpack, filter="data")
        entries = list(unpack.iterdir())
        inner = entries[0] if len(entries) == 1 and entries[0].is_dir() else unpack  # Windows zips are flat
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(inner), target)
    link = _llama_root()
    if link.is_symlink() or link.exists():
        link.unlink() if link.is_symlink() else shutil.rmtree(link)
    if sys.platform == "win32":  # symlinks need admin rights or developer mode there
        target.rename(link)
    else:
        link.symlink_to(target.name)
    log.info("installed llama-server", variant=variant, path=str(link / _exe("llama-server")))
    return link / _exe("llama-server")


def default_models() -> list[str]:
    return [n for n, s in REGISTRY.items() if s.default]


load_user_models()
