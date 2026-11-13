"""Build a code-only ZIP, with provenance, for a private Kaggle dataset.

Only README.md, pyproject.toml, and Python/JSON files under src/configs/scripts are
eligible. Data, run artifacts, credential paths, and symbolic links are excluded.
Filename filters cannot recognize arbitrary secrets embedded in ordinary source;
credentials must always stay in the environment or ignored credential files.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED


_EXCLUDED_DIRECTORIES = {
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".aws", ".kaggle",
    ".codex", ".agents", "data", "datasets", "runs", "artifacts", "materials",
    "secrets", "credentials", "tokens", "node_modules", "build", "dist",
}
_EXCLUDED_NAMES = {
    "kaggle.json", "auth.json", "token.json", "tokens.json", "id_rsa", "id_ed25519",
    "bundle_manifest.json",
}


def _eligible(path, root):
    relative = path.relative_to(root)
    lowered_parts = [part.lower() for part in relative.parts]
    if any(part in _EXCLUDED_DIRECTORIES or part.endswith(".egg-info") for part in lowered_parts[:-1]):
        return False
    name = path.name.lower()
    if (name in _EXCLUDED_NAMES or name.startswith(".env")
            or any(marker in name for marker in ("secret", "credential", "private_key", "api_token", "access_token"))):
        return False
    # Reject symlinks rather than following a link to data outside the code tree.
    if any(candidate.is_symlink() for candidate in [path, *path.parents] if candidate != root):
        return False
    return path.is_file()


def _git_provenance(root):
    def query(*arguments):
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *arguments], capture_output=True, text=True,
                timeout=10, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    revision = query("rev-parse", "HEAD")
    status = query("status", "--porcelain=v1", "--untracked-files=normal")
    return {"git_revision": revision, "git_dirty": bool(status) if status is not None else None}


def build(output, *, root=None):
    """Snapshot eligible bytes once and include their SHA256 in the manifest.

    ``git_dirty`` is null only when Git status is unavailable; a dirty working tree
    is supported because file hashes identify the actual bundled snapshot. The
    generated manifest does not hash itself.
    """
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    files = [root / "pyproject.toml", root / "README.md"]
    for directory in ("src", "configs", "scripts"):
        files.extend(path for path in (root / directory).rglob("*") if path.suffix in {".py", ".json"})
    contents = {}
    for path in sorted(set(files)):
        if _eligible(path, root):
            contents[path.relative_to(root).as_posix()] = path.read_bytes()
    if not {"pyproject.toml", "README.md"}.issubset(contents):
        raise FileNotFoundError("Both pyproject.toml and README.md are required.")
    manifest = {
        "format_version": 1,
        "content": "code-only",
        **_git_provenance(root),
        "files": [
            {"path": name, "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
            for name, content in contents.items()
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", ZIP_DEFLATED) as archive:
        for name, content in contents.items():
            archive.writestr(name, content)
        archive.writestr("bundle_manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    print(build(parser.parse_args().output))
