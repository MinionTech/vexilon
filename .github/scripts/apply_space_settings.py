#!/usr/bin/env python3
"""Apply Hugging Face Space settings (.github/space.toml) + CLI overrides."""

from __future__ import annotations

import argparse
import os
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "space.toml"
CPU_BASIC_DEFAULT_SLEEP_SECONDS = 172800


class ApplyError(Exception):
    """A required input or Space setting is invalid."""


def _load_secrets(environ: Mapping[str, str], names: list[str]) -> dict[str, str]:
    if "HF_TOKEN" in names:
        raise ApplyError("HF_TOKEN is the deploy credential and cannot be synced to the Space")
    missing = [name for name in names if name not in environ]
    if missing:
        raise ApplyError("Missing Space secret(s) in environment: " + ", ".join(missing))
    return {name: environ[name] for name in names}


def _committed_variables(config: dict[str, Any], repo: str) -> dict[str, str]:
    """Variables that space.toml sets for this Space."""
    spaces = config.get("spaces") or {}
    if repo not in spaces:
        raise ApplyError(f"No [spaces.\"{repo}\"] section in the Space config")
    variables = (spaces.get(repo) or {}).get("variables") or {}
    not_text = sorted(name for name, value in variables.items() if not isinstance(value, str))
    if not_text:
        raise ApplyError("Space config variable(s) must be quoted text: " + ", ".join(not_text))
    if "HF_TOKEN" in variables:
        raise ApplyError("HF_TOKEN is the deploy credential and cannot be synced to the Space")
    return dict(variables)


def _hw_name(value: Any) -> str | None:
    return value.value if hasattr(value, "value") else (None if value is None else str(value))


def apply_space_settings(
    *,
    repo: str,
    config: dict[str, Any],
    secret_names: list[str],
    dry_run: bool,
    environ: Mapping[str, str],
    api: Any = None,
) -> list[str]:
    visibility = config["visibility"]
    hardware = config["hardware"]
    sleep_seconds = int(config["sleep_seconds"])
    upgraded = hardware != "cpu-basic"

    if not upgraded and sleep_seconds != CPU_BASIC_DEFAULT_SLEEP_SECONDS:
        raise ApplyError(f"Cannot set sleep_seconds={sleep_seconds} on cpu-basic ({repo}); fixed at {CPU_BASIC_DEFAULT_SLEEP_SECONDS}")

    variables = _committed_variables(config, repo)
    secrets = _load_secrets(environ, secret_names)
    if dry_run:
        items = [f"visibility={visibility}", f"hardware={hardware}", *(f"var:{k}" for k in sorted(variables)), *(f"secret:{k}" for k in sorted(secrets))]
        if upgraded:
            items.insert(2, f"sleep_seconds={sleep_seconds}")
        print(f"Dry-run for {repo}: {', '.join(items)}")
        return items

    if api is None:
        token = environ.get("HF_TOKEN")
        if not token:
            raise ApplyError("HF_TOKEN is required unless --dry-run is set")
        from huggingface_hub import HfApi

        api = HfApi(token=token)

    info = api.space_info(repo_id=repo)
    runtime = api.get_space_runtime(repo_id=repo)
    cur_vis = getattr(info, "visibility", None) or ("private" if getattr(info, "private", False) else "public")
    cur_hw = _hw_name(getattr(runtime, "requested_hardware", None)) or _hw_name(getattr(runtime, "hardware", None))
    cur_sleep = getattr(runtime, "sleep_time", None)
    if cur_sleep is None and isinstance(getattr(runtime, "raw", None), dict):
        cur_sleep = runtime.raw.get("gcTimeout")
    cur_vars = {k: (v if isinstance(v, str) else getattr(v, "value", "")) for k, v in api.get_space_variables(repo_id=repo).items()}

    applied: list[str] = []
    if cur_vis != visibility:
        api.update_repo_settings(repo_id=repo, visibility=visibility, repo_type="space")
        applied.append(f"visibility={visibility}")
    if cur_hw != hardware:
        api.request_space_hardware(repo_id=repo, hardware=hardware)
        applied.append(f"hardware={hardware}")
    if upgraded and cur_sleep != sleep_seconds:
        api.set_space_sleep_time(repo_id=repo, sleep_time=sleep_seconds)
        applied.append(f"sleep_seconds={sleep_seconds}")
    for name, value in sorted(variables.items()):
        if cur_vars.get(name) != value:
            api.add_space_variable(repo_id=repo, key=name, value=value)
            applied.append(f"var:{name}")
    for name, value in sorted(secrets.items()):
        api.add_space_secret(repo_id=repo, key=name, value=value)
        applied.append(f"secret:{name}")

    print(f"Applied to {repo}: {', '.join(applied)}" if applied else f"No Space setting changes for {repo}.")
    return applied


def main(argv: list[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--visibility", choices=("public", "private"))
    parser.add_argument("--hardware")
    parser.add_argument("--sleep-seconds", type=int)
    parser.add_argument("--secret", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not args.config.is_file():
            raise ApplyError(f"Config file not found: {args.config}")
        with args.config.open("rb") as fh:
            config = tomllib.load(fh)
        for key, val in (("visibility", args.visibility), ("hardware", args.hardware), ("sleep_seconds", args.sleep_seconds)):
            if val is not None:
                config[key] = val
        apply_space_settings(
            repo=args.repo,
            config=config,
            secret_names=args.secret,
            dry_run=args.dry_run,
            environ=environ if environ is not None else os.environ,
        )
        return 0
    except ApplyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
