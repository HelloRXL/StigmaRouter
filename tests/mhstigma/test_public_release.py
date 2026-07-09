import re
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_core_pipeline_script_dry_run_uses_public_module_names():
    script = PROJECT_ROOT / "scripts" / "run_stigmarouter_core_pipeline.sh"

    completed = subprocess.run(
        [
            "bash",
            str(script),
            "--dry-run",
            "--repo-dir",
            "/tmp/mhstigma-corpus",
            "--output-root",
            "out/stigmarouter_core_pipeline",
            "--api-base",
            "http://127.0.0.1:8000/v1",
            "--api-key",
            "1",
            "--model",
            "mhstigma-vllm",
            "--embedding-model",
            "sentence-transformers/all-MiniLM-L6-v2",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "run_stigmarouter_srw_debug.py" in completed.stdout
    assert "build_stigmarouter_route_targets.py" in completed.stdout
    assert "train_stigmarouter_cached_router.py" in completed.stdout
    assert "sweep_mhstigma_offline_route_policy.py" in completed.stdout
    assert not _contains_legacy_ace_name(completed.stdout)


def test_public_tracked_files_do_not_expose_legacy_ace_names():
    completed = subprocess.run(
        ["git", "ls-files"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr

    offenders = []
    for relative_path in completed.stdout.splitlines():
        if relative_path == "tests/mhstigma/test_public_release.py":
            continue
        path = PROJECT_ROOT / relative_path
        if _contains_legacy_ace_name(relative_path):
            offenders.append(relative_path)
            continue
        if path.suffix not in {".py", ".txt", ".md", ".yaml", ".yml", ".sh"}:
            continue
        text = path.read_text(encoding="utf-8")
        if _contains_legacy_ace_name(text):
            offenders.append(relative_path)

    assert offenders == []


def _contains_legacy_ace_name(text):
    legacy_patterns = [
        re.compile(r"\b" + "A" + r"CE\b"),
        re.compile(r"(^|[/_.-])" + "a" + r"ce([/_.-]|$)"),
        re.compile("A" + "CE-style"),
        re.compile("A" + "CE/MAS"),
    ]
    return any(pattern.search(text) for pattern in legacy_patterns)
