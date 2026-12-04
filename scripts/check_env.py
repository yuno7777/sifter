"""Phase 0 hardware & environment probe for Sifter.

Inspects host OS, Python, CPU/RAM, CUDA GPU/VRAM, Docker daemon, PDF renderer,
and downloads the recommended base model snapshot locally. Saves verified
telemetry to ``artifacts/hardware_profile.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PROFILE_PATH = ARTIFACTS_DIR / "hardware_profile.json"

GPU_MODEL_PRIMARY = "Qwen/Qwen2.5-1.5B-Instruct"
CPU_MODEL_SMOKE = "HuggingFaceTB/SmolLM2-135M-Instruct"


def _get_ram_gb() -> float:
    try:
        import psutil

        return round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        return 0.0


def _get_docker_version() -> str | None:
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return None


def _check_pdf_renderer() -> dict[str, Any]:
    """Verify either Playwright Chromium or WeasyPrint can render a 1-line PDF."""
    result: dict[str, Any] = {"engine": "none", "ok": False, "error": None}
    try:
        from playwright.sync_api import sync_playwright

        with tempfile.TemporaryDirectory() as tmpdir:
            out_pdf = Path(tmpdir) / "smoke.pdf"
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page()
                page.set_content("<html><body><h1>Sifter PDF Smoke Test</h1></body></html>")
                page.pdf(path=str(out_pdf), format="A4")
                browser.close()
            if out_pdf.exists() and out_pdf.stat().st_size > 100:
                result["engine"] = "playwright_chromium"
                result["ok"] = True
                return result
    except Exception as exc:
        result["error"] = f"playwright: {exc}"

    try:
        import weasyprint  # type: ignore

        with tempfile.TemporaryDirectory() as tmpdir:
            out_pdf = Path(tmpdir) / "smoke.pdf"
            weasyprint.HTML(string="<h1>Sifter PDF Smoke Test</h1>").write_pdf(str(out_pdf))
            if out_pdf.exists() and out_pdf.stat().st_size > 100:
                result["engine"] = "weasyprint"
                result["ok"] = True
                result["error"] = None
                return result
    except Exception as exc:
        prev = result["error"] or ""
        result["error"] = f"{prev}; weasyprint: {exc}".strip("; ")

    return result


def probe_hardware() -> dict[str, Any]:
    """Collect host hardware and accelerator telemetry."""
    cuda_available = False
    gpu_name = "None (CPU Mode)"
    vram_gb = 0.0
    torch_version = "not_installed"
    cuda_version = None
    bnb_available = False
    unsloth_available = False

    try:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = round(props.total_memory / (1024**3), 2)
            cuda_version = torch.version.cuda
    except Exception:
        pass

    try:
        import bitsandbytes  # noqa: F401

        bnb_available = True
    except Exception:
        bnb_available = False

    try:
        import unsloth  # noqa: F401

        unsloth_available = True
    except Exception:
        unsloth_available = False

    selected_profile = "gpu_8gb" if (cuda_available and vram_gb >= 6.5) else "cpu_smoke"
    recommended_base_model = GPU_MODEL_PRIMARY if selected_profile == "gpu_8gb" else CPU_MODEL_SMOKE

    return {
        "os": platform.platform(),
        "python_version": sys.version,
        "cpu_count": os.cpu_count() or 1,
        "ram_gb": _get_ram_gb(),
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "bitsandbytes_available": bnb_available,
        "unsloth_available": unsloth_available,
        "docker_server_version": _get_docker_version(),
        "selected_profile": selected_profile,
        "recommended_base_model": recommended_base_model,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


def download_base_model(model_id: str) -> dict[str, Any]:
    """Download model snapshot to local HF cache and verify tokenizer + config load."""
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer

    local_dir = snapshot_download(
        repo_id=model_id,
        ignore_patterns=["*.msgpack", "*.h5", "original/*"],
    )
    config = AutoConfig.from_pretrained(local_dir, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)

    # Estimate parameter count from config if not directly stored
    vocab_size = getattr(config, "vocab_size", 0)
    hidden_size = getattr(config, "hidden_size", 0)
    num_layers = getattr(config, "num_hidden_layers", 0)
    intermediate_size = getattr(config, "intermediate_size", 0)
    approx_params = (
        vocab_size * hidden_size * 2
        + num_layers * (4 * hidden_size * hidden_size + 3 * hidden_size * intermediate_size)
    )

    return {
        "model_id": model_id,
        "local_snapshot_path": str(Path(local_dir).resolve()),
        "vocab_size": int(len(tokenizer)),
        "hidden_size": int(hidden_size),
        "num_hidden_layers": int(num_layers),
        "approx_param_count": int(approx_params),
        "local_load_verified": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe host hardware and verify Sifter Phase 0.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify base model local cache and PDF renderer, failing on errors.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading the base model snapshot.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override base model repo ID to download.",
    )
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    profile = probe_hardware()
    model_id = args.model or profile["recommended_base_model"]

    if not args.skip_download:
        print(f"[check_env] Downloading/verifying base model: {model_id}")
        profile["base_model_info"] = download_base_model(model_id)

    pdf_status = _check_pdf_renderer()
    profile["pdf_renderer"] = pdf_status

    PROFILE_PATH.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"[check_env] Saved hardware profile -> {PROFILE_PATH}")
    print(json.dumps(profile, indent=2))

    if args.verify:
        assert profile["selected_profile"] in {"gpu_8gb", "cpu_smoke"}
        if not args.skip_download:
            assert profile.get("base_model_info", {}).get("local_load_verified") is True
        if not pdf_status["ok"]:
            print(f"[check_env] ERROR: PDF renderer failed: {pdf_status['error']}", file=sys.stderr)
            return 1
        print("[check_env] Phase 0 verification PASSED.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
