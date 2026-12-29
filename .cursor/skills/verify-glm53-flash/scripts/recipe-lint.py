#!/usr/bin/env python3
"""Clone-shape checks: the GitHub recipe a stranger follows. No GPU, no serve."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent
REPO = SKILL_DIR.parent.parent.parent
ARTIFACTS = SKILL_DIR / "artifacts"


def default_of(run_sh: str, var: str) -> str | None:
    m = re.search(rf'^{re.escape(var)}="\$\{{{re.escape(var)}:-(.*)\}}"', run_sh, re.M)
    return m.group(1) if m else None


def from_line(path: Path) -> str | None:
    for line in path.read_text().splitlines():
        if line.startswith("FROM "):
            return line.split(None, 1)[1].strip()
    return None


def ladder(spec_tokens: int, max_seqs: int) -> str:
    """run.sh's capture sizes: 1,2,4 plus (spec_tokens+1) x {1..max_seqs}."""
    return ",".join(["1", "2", "4"] + [str((spec_tokens + 1) * i) for i in range(1, max_seqs + 1)])


def shipped_dflash2_sizes(run_sh: str, spec_tokens: int, max_seqs: int) -> str:
    start = run_sh.find("step=$((NUM_SPECULATIVE_TOKENS + 1))")
    if start < 0:
        raise ValueError("run.sh missing dflash2 graph-size loop")
    end = run_sh.find("COMPILATION_CONFIG=", start)
    if end < 0:
        raise ValueError("run.sh graph-size loop is not followed by COMPILATION_CONFIG")
    script = (
        f"NUM_SPECULATIVE_TOKENS={spec_tokens}\n"
        f"MAX_NUM_SEQS={max_seqs}\n"
        f"{run_sh[start:end]}\n"
        "printf '%s\\n' \"$sizes\"\n"
    )
    proc = subprocess.run(
        ["bash", "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "graph-size snippet failed")
    return proc.stdout.strip()


def main() -> int:
    failures: list[str] = []
    warnings: list[str] = []

    def need(path: Path) -> None:
        if not path.exists():
            failures.append(f"missing {path.relative_to(REPO)}")

    need(REPO / "README.md")
    need(REPO / "LICENSE")
    need(REPO / "run.sh")
    need(REPO / "stop.sh")
    need(REPO / "bench_decode.py")
    need(REPO / "smoke_vision.py")
    need(REPO / "chat_template.jinja")
    for name in (
        "Dockerfile.sm121-v8",
        "Dockerfile.sm121-v9",
        "Dockerfile.sm121-v10",
        "Dockerfile.sm121-v11",
        "Dockerfile.sm121-v13",
        "dflash2_backport.diff",
        "patch_v10_dflash_glm5.py",
        "patch_v11_dflash_kv_groups.py",
    ):
        need(REPO / "docker" / name)

    run_sh_path = REPO / "run.sh"
    stop_sh_path = REPO / "stop.sh"
    if run_sh_path.exists() and not os.access(run_sh_path, os.X_OK):
        failures.append("run.sh is not executable")
    if stop_sh_path.exists() and not os.access(stop_sh_path, os.X_OK):
        failures.append("stop.sh is not executable")

    readme = (REPO / "README.md").read_text() if (REPO / "README.md").exists() else ""
    run_sh = run_sh_path.read_text() if run_sh_path.exists() else ""
    license_txt = (REPO / "LICENSE").read_text() if (REPO / "LICENSE").exists() else ""
    bench = (REPO / "bench_decode.py").read_text() if (REPO / "bench_decode.py").exists() else ""

    if "MIT License" not in license_txt:
        failures.append("LICENSE is not MIT")
    if "Recipe scripts are MIT" not in readme:
        failures.append("README missing recipe MIT line")
    if "CC BY-NC-ND" not in readme:
        failures.append("README missing DFlash2 CC BY-NC-ND note")

    for snippet in (
        "docker build -f docker/Dockerfile.sm121-v8",
        "docker build -f docker/Dockerfile.sm121-v9",
        "docker build -f docker/Dockerfile.sm121-v10",
        "docker build -f docker/Dockerfile.sm121-v11",
        "docker build -f docker/Dockerfile.sm121-v13",
        'docker save glm53-sm121-v13 | ssh "$WORKER_HOST" docker load',
        "./run.sh",
        "./stop.sh",
        "python3 bench_decode.py",
        "http://127.0.0.1:8000/v1/chat/completions",
        "SPEC=mtp",
        "nvidia/GLM-5.3-Flash-NVFP4",
        "LibertAIDAI/GLM-5.3-Flash-NVFP4",
        "glm53-sm121-v11",
        "Say hello in one sentence.",
        "enable_thinking",
        "python3 smoke_vision.py",
        "nvfp4_ds_mla",
        "LANGUAGE_MODEL_ONLY",
    ):
        if snippet not in readme:
            failures.append(f"README missing {snippet!r}")

    expected = {
        "IMAGE": "glm53-sm121-v13",
        "PORT": "8000",
        "MAX_MODEL_LEN": "327680",
        "MAX_NUM_SEQS": "2",
        "KV_CACHE_MEMORY": "4445787956",
        "BLOCK_SIZE": "2304",
        "SPEC": "dflash2",
        "SERVED_NAME": "$MODEL",
        "LANGUAGE_MODEL_ONLY": "0",
        "FORCE_UNSAFE_VISION": "0",
        "CONTAINER_NAME": "glm53-flash-nvfp4",
        "KV_CACHE_DTYPE": "fp8_e4m3",
        "LINEAR_BACKEND": "marlin",
        "MM_PROCESSOR_CACHE_GB": "1",
        "MAX_NEW_TOKENS": "65536",
    }
    for var, want in expected.items():
        got = default_of(run_sh, var)
        if got != want:
            failures.append(f"run.sh default {var}={got!r} want {want!r}")
        if want not in readme:
            failures.append(f"README does not mention run.sh default {var}={want}")

    pin = "09b04e5e74bca08ca8549fc736d4cdd8624bfde3"
    if f'SNAPSHOT_REV="${{SNAPSHOT_REV:-{pin}}}"' not in run_sh and f"snapshots/{pin}" not in run_sh:
        failures.append(f"run.sh SNAPSHOT_REV default is no longer {pin}")
    if 'hub_slug="models--${MODEL//\\//--}"' not in run_sh:
        failures.append("run.sh no longer derives SNAPSHOT from MODEL")
    if "models--LibertAIDAI--GLM-5.3-Flash-NVFP4/snapshots/" in run_sh:
        failures.append("run.sh still hardcodes the LibertAI SNAPSHOT path")
    if "limit-mm-per-prompt" not in run_sh:
        failures.append("run.sh no longer passes --limit-mm-per-prompt")
    if '"${mm_args[@]}"' not in run_sh:
        failures.append("run.sh docker run no longer expands mm_args")
    if 'MOE_BACKEND="${MOE_BACKEND:-marlin}"' not in run_sh:
        failures.append("run.sh MOE_BACKEND default is no longer marlin")
    if '--moe-backend "$MOE_BACKEND"' not in run_sh and "--moe-backend marlin" not in run_sh:
        failures.append("run.sh no longer passes --moe-backend from MOE_BACKEND")
    if '--linear-backend "$LINEAR_BACKEND"' not in run_sh:
        failures.append("run.sh no longer passes --linear-backend from LINEAR_BACKEND")
    if '--mm-processor-cache-gb "$MM_PROCESSOR_CACHE_GB"' not in run_sh:
        failures.append("run.sh no longer passes --mm-processor-cache-gb")
    if "--override-generation-config" not in run_sh or "max_new_tokens" not in run_sh:
        failures.append("run.sh no longer caps max_new_tokens via --override-generation-config")
    if "FORWARD_ENVS=(" not in run_sh or 'ssh "$WORKER_HOST" "$(worker_command)"' not in run_sh:
        failures.append("run.sh worker launch is no longer driven by FORWARD_ENVS")
    if 'REASONING_PARSER="${REASONING_PARSER:-glm45}"' not in run_sh:
        failures.append("run.sh REASONING_PARSER default is no longer glm45")
    if '--reasoning-parser "$REASONING_PARSER"' not in run_sh and "--reasoning-parser glm45" not in run_sh:
        failures.append("run.sh no longer passes --reasoning-parser from REASONING_PARSER")
    if "VLLM_GLM53_MOE_INPUT_SCALE" in run_sh:
        failures.append("run.sh must not set VLLM_GLM53_MOE_INPUT_SCALE (1.0 underflows per-block fp8 scales)")
    if 'if [[ -d "$SNAPSHOT" ]]; then' not in run_sh:
        failures.append("run.sh ensure_weights no longer short-circuits on a present SNAPSHOT directory")
    if "`marlin`" not in readme:
        failures.append("README defaults table no longer lists --moe-backend marlin")
    if "`glm45`" not in readme:
        failures.append("README defaults table no longer lists glm45")

    if 'Do not use stock vllm/vllm-openai on sm_121' not in run_sh:
        failures.append("run.sh no longer refuses the stock image")
    if "FORCE_UNSAFE_CTX" not in run_sh or "cannot hold --max-model-len" not in run_sh:
        failures.append("run.sh no longer refuses a 1M window on the fp8 pin")
    tpl = (REPO / "chat_template.jinja").read_text() if (REPO / "chat_template.jinja").exists() else ""
    if "(_thinking is none and _enable_thinking is none) or _thinking or _enable_thinking" not in tpl:
        failures.append("chat_template.jinja no longer gates <think> on enable_thinking / thinking (glm45 parser rule)")
    if "{{- '<think></think>' -}}" not in tpl:
        failures.append("chat_template.jinja thinking-off path no longer closes an empty think block")
    if "$NUM_SPECULATIVE_TOKENS" not in run_sh:
        failures.append("run.sh dflash2 spec is not driven by NUM_SPECULATIVE_TOKENS")
    if '"method":"dflash"' not in run_sh:
        failures.append("run.sh missing dflash speculative method")

    chain = {
        REPO / "docker/Dockerfile.sm121-v8": "vllm/vllm-openai:glm53-flash-arm64-cu130",
        REPO / "docker/Dockerfile.sm121-v9": "glm53-sm121-v8",
        REPO / "docker/Dockerfile.sm121-v10": "glm53-sm121-v9",
        REPO / "docker/Dockerfile.sm121-v11": "glm53-sm121-v10",
        REPO / "docker/Dockerfile.sm121-v13": "glm53-sm121-v11",
    }
    for path, want in chain.items():
        if not path.exists():
            continue
        got = from_line(path)
        if got != want:
            failures.append(f"{path.name} FROM {got!r} want {want!r}")

    if 'RULER_VERSION = "v2"' not in bench or "chat/completions" not in bench:
        failures.append("bench_decode.py missing ruler v2 or completions URL")
    if 'DEFAULT_CELLS = "A,' not in bench:
        failures.append("bench_decode.py default cells no longer start with published prose cell A")

    recipe = (REPO / "recipe.yaml").read_text() if (REPO / "recipe.yaml").exists() else ""
    if "id: &model nvidia/GLM-5.3-Flash-NVFP4" not in recipe:
        failures.append("recipe.yaml model.id is no longer nvidia/GLM-5.3-Flash-NVFP4")
    measured = recipe.split("measured:", 1)[-1] if "measured:" in recipe else ""
    for m in re.finditer(r"phase:\s*([A-Za-z0-9_-]+)", measured):
        if m.group(1) != "prose":
            failures.append(f"recipe.yaml measured decode row is {m.group(1)!r}, published score must be prose only")

    vision = REPO / "smoke_vision.py"
    if vision.exists():
        # smoke_vision.py wraps quality/vision.py (client in quality/common.py).
        src = "".join(p.read_text() for p in (vision, REPO / "quality/vision.py", REPO / "quality/common.py")
                      if p.exists())
        if "from PIL" in src or "import PIL" in src:
            failures.append("smoke_vision.py must not import PIL")
        if "image_url" not in src or "is not a multimodal model" not in src:
            failures.append("smoke_vision.py missing image_url or not-multimodal gate")
        if "nvidia/GLM-5.3-Flash-NVFP4" not in src and "/v1/models" not in src:
            failures.append("smoke_vision.py neither defaults to nvidia/GLM-5.3-Flash-NVFP4 nor reads /v1/models")

    scripts = SKILL_DIR / "scripts"
    thinking = scripts / "thinking_off_probe.py"
    tools = scripts / "tool_call_probe.py"
    needle = scripts / "needle_probe.py"
    hermes = scripts / "hermes_probe.py"
    need(thinking)
    need(tools)
    need(needle)
    need(hermes)
    smoke = scripts / "smoke.sh"
    if smoke.exists() and '"temperature": 0' not in smoke.read_text():
        failures.append("smoke.sh missing temperature 0")
    if thinking.exists():
        src = thinking.read_text()
        if "enable_thinking" not in src or "leaked_think" not in src:
            failures.append("thinking_off_probe.py does not assert a think leak")
        if '"content"' not in src:
            failures.append("thinking_off_probe.py does not read message content")
    if tools.exists():
        src = tools.read_text()
        if "tool_calls" not in src or "get_weather" not in src:
            failures.append("tool_call_probe.py does not assert a parsed get_weather call")
        if "tool_choice" not in src:
            failures.append("tool_call_probe.py missing tool_choice")
    if hermes.exists():
        src = hermes.read_text()
        if '"role": "tool"' not in src or "tool_call_id" not in src:
            failures.append("hermes_probe.py missing role=tool follow-up")
        if "get_weather" not in src:
            failures.append("hermes_probe.py missing get_weather")
    if needle.exists():
        src = needle.read_text()
        if "prefill_tok_s" not in src or "--salt" not in src or "ttft_s" not in src:
            failures.append("needle_probe.py missing prefill_tok_s, ttft_s, or --salt")
        if "--concurrency" not in src or "serve_alive" not in src:
            failures.append("needle_probe.py missing --concurrency or serve_alive")
        dry = subprocess.run(
            [sys.executable, str(needle), "--prompt-tokens", "100", "--salt", "lint", "--dry-run"],
            check=False,
            capture_output=True,
            text=True,
        )
        if dry.returncode != 0 or "dry_run=1" not in dry.stdout:
            failures.append(f"needle_probe.py --dry-run failed: {dry.stderr.strip() or dry.stdout.strip()}")
        dry2 = subprocess.run(
            [
                sys.executable,
                str(needle),
                "--prompt-tokens",
                "100",
                "--salt",
                "lint",
                "--concurrency",
                "2",
                "--dry-run",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if dry2.returncode != 0 or "dry_run=1" not in dry2.stdout or "n=2" not in dry2.stdout:
            failures.append(
                f"needle_probe.py --concurrency 2 --dry-run failed: {dry2.stderr.strip() or dry2.stdout.strip()}"
            )

    # Derive the ladder from run.sh's own defaults so a NUM_SPECULATIVE_TOKENS edit does not fail lint.
    spec_tokens = int(default_of(run_sh, "NUM_SPECULATIVE_TOKENS") or 7)
    max_seqs = int(default_of(run_sh, "MAX_NUM_SEQS") or 2)
    default_ladder = ladder(spec_tokens, max_seqs)
    try:
        for k, seqs in ((spec_tokens, max_seqs), (5, 4)):
            got = shipped_dflash2_sizes(run_sh, k, seqs)
            if got != ladder(k, seqs):
                failures.append(f"dflash2 graph sizes spec={k} seqs={seqs} got {got!r} want {ladder(k, seqs)!r}")
    except (ValueError, RuntimeError) as exc:
        failures.append(f"dflash2 graph-size snippet: {exc}")

    val = subprocess.run(
        ["bash", str(run_sh_path)],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "VALIDATE_ONLY": "1", "ORCHESTRATE": "0"},
    )
    if val.returncode != 0 or "validate-only" not in val.stdout:
        failures.append(
            f"VALIDATE_ONLY=1 ./run.sh failed: rc={val.returncode} {val.stderr.strip() or val.stdout.strip()}"
        )
    elif f'"cudagraph_capture_sizes":[{default_ladder}]' not in val.stdout:
        failures.append(f"VALIDATE_ONLY=1 ./run.sh did not print cudagraph_capture_sizes [{default_ladder}]")
    refuse = subprocess.run(
        ["bash", str(run_sh_path)],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "VALIDATE_ONLY": "1", "ORCHESTRATE": "0", "MAX_MODEL_LEN": "1048576"},
    )
    if refuse.returncode == 0 or "cannot hold --max-model-len" not in refuse.stderr:
        failures.append("VALIDATE_ONLY=1 MAX_MODEL_LEN=1048576 did not refuse the fp8 1M window")
    tiny_kv = subprocess.run(
        ["bash", str(run_sh_path)],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "VALIDATE_ONLY": "1", "ORCHESTRATE": "0", "KV_CACHE_MEMORY": "3221225472"},
    )
    if tiny_kv.returncode == 0 or "3.62 GiB" not in tiny_kv.stderr:
        failures.append("VALIDATE_ONLY=1 KV_CACHE_MEMORY=3221225472 did not refuse the 3.0 GiB pin")
    min_kv = subprocess.run(
        ["bash", str(run_sh_path)],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "VALIDATE_ONLY": "1", "ORCHESTRATE": "0", "KV_CACHE_MEMORY": "3886945403"},
    )
    if min_kv.returncode == 0 or "327168" not in min_kv.stderr:
        failures.append("VALIDATE_ONLY=1 KV_CACHE_MEMORY=3886945403 did not refuse the 3.62 GiB display pin")
    cutlass = subprocess.run(
        ["bash", str(run_sh_path)],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "VALIDATE_ONLY": "1", "ORCHESTRATE": "0", "MOE_BACKEND": "flashinfer_cutlass"},
    )
    if cutlass.returncode == 0 or "Stay on marlin" not in cutlass.stderr:
        failures.append(
            "VALIDATE_ONLY=1 MOE_BACKEND=flashinfer_cutlass did not refuse the cutlass UMA OOM path"
        )
    hide_vision = subprocess.run(
        ["bash", str(run_sh_path)],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "VALIDATE_ONLY": "1", "ORCHESTRATE": "0", "LANGUAGE_MODEL_ONLY": "1"},
    )
    if hide_vision.returncode == 0 or "FORCE_UNSAFE_VISION=1" not in hide_vision.stderr:
        failures.append(
            "VALIDATE_ONLY=1 LANGUAGE_MODEL_ONLY=1 did not refuse hiding the vision tower"
        )

    for extra, want in (
        ({"LINEAR_BACKEND": "flashinfer_cutlass"}, "FORCE_UNSAFE_LINEAR=1"),
        ({"SPEC": "mtp"}, "FORCE_UNSAFE_SPEC=1"),
    ):
        proc = subprocess.run(
            ["bash", str(run_sh_path)],
            check=False,
            capture_output=True,
            text=True,
            env={**os.environ, "VALIDATE_ONLY": "1", "ORCHESTRATE": "0", **extra},
        )
        if proc.returncode == 0 or want not in proc.stderr:
            failures.append(f"VALIDATE_ONLY=1 {extra} was not refused")

    print(f"repo={REPO}")
    for w in warnings:
        print(f"WARN {w}")
    if failures:
        for f in failures:
            print(f"FAIL {f}")
        print(f"result=fail n={len(failures)}")
        return 1
    print("result=pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
