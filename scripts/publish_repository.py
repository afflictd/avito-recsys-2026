#!/usr/bin/env python3
"""Create the private competition repository and push an existing main commit.

Run this explicitly only after authorizing GitHub CLI with repository creation and
write access. No token values or raw command diagnostics are printed. This script
does not commit files, change visibility, rewrite history, or invoke force-push.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit


REPOSITORY = "afflictd/avito-recsys-2026"
WEB_URL = f"https://github.com/{REPOSITORY}"
GIT_URL = f"{WEB_URL}.git"


def _run(root: Path, arguments: list[str]) -> subprocess.CompletedProcess:
    environment = {**os.environ, "GH_PROMPT_DISABLED": "1", "GIT_TERMINAL_PROMPT": "0"}
    try:
        return subprocess.run(arguments, cwd=root, env=environment, text=True,
                              capture_output=True, check=False)
    except OSError as exc:
        raise RuntimeError("Cannot execute Git or GitHub CLI; verify both are installed.") from exc


def _expected_url(value: str) -> bool:
    """Accept only credential-free GitHub URLs for the one intended repository."""
    if value.startswith("git@github.com:"):
        path = value[len("git@github.com:"):]
    else:
        try:
            parsed = urlsplit(value)
            if parsed.hostname != "github.com" or parsed.query or parsed.fragment or parsed.port is not None:
                return False
            if parsed.scheme == "https":
                if parsed.username is not None or parsed.password is not None:
                    return False
            elif parsed.scheme == "ssh":
                if parsed.username != "git" or parsed.password is not None:
                    return False
            else:
                return False
            path = parsed.path.lstrip("/")
        except ValueError:
            return False
    if path.endswith(".git"):
        path = path[:-4]
    return path.lower() == REPOSITORY.lower()


def _check_origin(root: Path) -> bool:
    remotes = _run(root, ["git", "remote"])
    if remotes.returncode:
        raise RuntimeError("Cannot inspect repository remotes.")
    if "origin" not in remotes.stdout.splitlines():
        return False
    for flag in ([], ["--push"]):
        urls = _run(root, ["git", "remote", "get-url", *flag, "--all", "origin"])
        if urls.returncode or not urls.stdout.strip():
            raise RuntimeError("Cannot inspect origin fetch/push URLs.")
        if any(not _expected_url(url) for url in urls.stdout.splitlines()):
            raise RuntimeError("Refusing a foreign or credential-bearing origin URL; inspect origin locally.")
    return True


def _repository_info(root: Path) -> dict | None:
    result = _run(root, ["gh", "repo", "view", REPOSITORY, "--json", "nameWithOwner,isPrivate,url"])
    if result.returncode:
        return None
    try:
        info = json.loads(result.stdout)
    except (ValueError, TypeError) as exc:
        raise RuntimeError("GitHub returned invalid repository metadata.") from exc
    if not isinstance(info, dict) or str(info.get("nameWithOwner", "")).lower() != REPOSITORY.lower():
        raise RuntimeError("GitHub returned an unexpected repository identity.")
    if info.get("isPrivate") is not True:
        raise RuntimeError("Refusing a public repository. Visibility will not be changed automatically.")
    if not _expected_url(info.get("url", "")):
        raise RuntimeError("GitHub returned an unexpected repository URL.")
    return info


def publish(root: Path) -> str:
    root = root.resolve()
    top = _run(root, ["git", "rev-parse", "--show-toplevel"])
    if top.returncode or Path(top.stdout.strip()).resolve() != root:
        raise RuntimeError("--repo-dir must identify the existing solution repository root.")
    main = _run(root, ["git", "rev-parse", "--verify", "refs/heads/main^{commit}"])
    if main.returncode:
        raise RuntimeError("A committed local main branch is required; commit the reviewed solution first.")
    status = _run(root, ["git", "status", "--porcelain"])
    if status.returncode or status.stdout.strip():
        raise RuntimeError("Working tree must be clean; this script publishes existing commits only.")
    origin_exists = _check_origin(root)
    login = _run(root, ["gh", "api", "user", "--jq", ".login"])
    if login.returncode or login.stdout.strip().lower() != "afflictd":
        raise RuntimeError("Authenticate GitHub CLI as afflictd with repository creation/write access and retry.")
    if _repository_info(root) is None:
        created = _run(root, ["gh", "repo", "create", REPOSITORY, "--private", "--description",
                              "Versioned solutions for Avito ML Cup 2026 personalized ranking"])
        if created.returncode:
            raise RuntimeError("Cannot create the private repository. Check GitHub CLI repository creation permissions and retry.")
        if _repository_info(root) is None:
            raise RuntimeError("Cannot verify newly created repository visibility; refusing to push.")
    if not origin_exists:
        added = _run(root, ["git", "remote", "add", "origin", GIT_URL])
        if added.returncode:
            raise RuntimeError("Private repository exists, but adding origin failed; inspect remotes locally.")
    # Recheck the effective fetch and push URLs immediately before publishing.
    _check_origin(root)
    git = ["git", "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
           "-c", "remote.origin.mirror=false", "-c", "push.followTags=false"]
    pushed = _run(root, [*git, "push", "--porcelain", "--set-upstream", "origin",
                         "refs/heads/main:refs/heads/main"])
    if pushed.returncode:
        raise RuntimeError("Normal main push failed. Check write access and remote history; no force-push was attempted.")
    remote = _run(root, [*git, "ls-remote", "--exit-code", "origin", "refs/heads/main"])
    remote_fields = remote.stdout.split()
    if remote.returncode or not remote_fields or remote_fields[0] != main.stdout.strip():
        raise RuntimeError("Push completed, but remote main could not be verified; inspect it before retrying.")
    return main.stdout.strip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    try:
        revision = publish(args.repo_dir)
    except RuntimeError as exc:
        # Do not print captured stdout/stderr: credentials may appear in remote errors.
        print(f"Publish failed: {exc}", file=sys.stderr)
        return 2
    print(f"Published private repository {WEB_URL} at {revision[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
