from __future__ import annotations

import argparse
import getpass
import os
import posixpath
import sys
from dataclasses import dataclass
from pathlib import Path

import paramiko


DEFAULT_HOST = "10.82.34.5"
DEFAULT_PORT = 15654
DEFAULT_USER = "shenxiang"
DEFAULT_REMOTE_ROOT = "/data/Lab105/huangjiapeng/bldb"
DEFAULT_PASSWORD_ENV = "SYNC_SSH_PASSWORD"

DEFAULT_EXCLUDE_TOP_DIRS = ["ckpt", "logs", "results", "picture", "__pycache__"]
DEFAULT_CREATE_EMPTY_DIRS = ["ckpt", "logs", "results", "picture", "__pycache__"]
DEFAULT_EXCLUDE_NAMES = ["__pycache__", ".git", ".idea", ".vscode", "project_context.txt"]
DEFAULT_EXCLUDE_SUFFIXES = [".pyc", ".pyo"]


@dataclass
class SyncSummary:
    scanned: int = 0
    uploaded: int = 0
    skipped: int = 0
    created_dirs: int = 0
    bytes_sent: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Incrementally sync this project to the lab server via SFTP."
    )
    parser.add_argument("--local-root", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--user", default=DEFAULT_USER)
    parser.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    parser.add_argument("--password", default=None)
    parser.add_argument(
        "--password-env",
        default=DEFAULT_PASSWORD_ENV,
        help=f"Read password from this env var before prompting. Default: {DEFAULT_PASSWORD_ENV}",
    )
    parser.add_argument(
        "--exclude-top-dir",
        action="append",
        default=[],
        help="Top-level directory to skip. Can be repeated.",
    )
    parser.add_argument(
        "--include-top-dir",
        action="append",
        default=[],
        help="Top-level directory to force-include even if excluded by default.",
    )
    parser.add_argument(
        "--with-ckpt",
        action="store_true",
        help="Include the top-level ckpt directory in the sync.",
    )
    parser.add_argument(
        "--create-empty-dir",
        action="append",
        default=[],
        help="Create this remote directory even when it is excluded from upload.",
    )
    parser.add_argument(
        "--exclude-name",
        action="append",
        default=[],
        help="File or directory name to skip anywhere in the tree.",
    )
    parser.add_argument(
        "--exclude-suffix",
        action="append",
        default=[],
        help="File suffix to skip, for example .pth. Can be repeated.",
    )
    parser.add_argument("--force", action="store_true", help="Upload even if the remote copy looks unchanged.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions without connecting.")
    return parser.parse_args()


def normalize_names(values: list[str]) -> set[str]:
    return {value.strip() for value in values if value and value.strip()}


def normalize_suffixes(values: list[str]) -> set[str]:
    normalized = set()
    for value in values:
        if not value:
            continue
        value = value.strip()
        if not value:
            continue
        normalized.add(value if value.startswith(".") else f".{value}")
    return normalized


def build_file_list(
    local_root: Path,
    exclude_top_dirs: set[str],
    include_top_dirs: set[str],
    exclude_names: set[str],
    exclude_suffixes: set[str],
) -> list[Path]:
    files: list[Path] = []
    for path in local_root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(local_root)
        parts = relative.parts
        if any(part in exclude_names for part in parts):
            continue
        if path.suffix.lower() in exclude_suffixes:
            continue
        if parts and parts[0] in exclude_top_dirs and parts[0] not in include_top_dirs:
            continue
        files.append(path)
    return sorted(files)


def resolve_password(args: argparse.Namespace) -> str | None:
    if args.password:
        return args.password
    if args.password_env:
        env_password = os.getenv(args.password_env)
        if env_password:
            return env_password
    if args.dry_run:
        return None
    return getpass.getpass(f"Password for {args.user}@{args.host}:{args.port}: ")


def ensure_remote_dir(sftp: paramiko.SFTPClient, remote_dir: str) -> int:
    remote_dir = remote_dir.rstrip("/")
    if not remote_dir:
        return 0

    created = 0
    current = "/"
    for part in [part for part in remote_dir.split("/") if part]:
        current = posixpath.join(current, part) if current != "/" else f"/{part}"
        try:
            sftp.stat(current)
        except OSError:
            sftp.mkdir(current)
            created += 1
    return created


def remote_needs_upload(
    sftp: paramiko.SFTPClient, local_path: Path, remote_path: str, force: bool
) -> bool:
    if force:
        return True

    try:
        remote_stat = sftp.stat(remote_path)
    except OSError:
        return True

    local_stat = local_path.stat()
    if local_stat.st_size != remote_stat.st_size:
        return True
    if int(local_stat.st_mtime) > int(remote_stat.st_mtime):
        return True
    return False


def print_plan(files: list[Path], local_root: Path, empty_dirs: set[str]) -> None:
    print(f"Local root: {local_root}")
    print(f"Files selected: {len(files)}")
    for path in files[:50]:
        print(f"  FILE {path.relative_to(local_root).as_posix()}")
    if len(files) > 50:
        print(f"  ... {len(files) - 50} more files")
    if empty_dirs:
        for directory in sorted(empty_dirs):
            print(f"  EMPTY_DIR {directory}")


def main() -> int:
    args = parse_args()
    local_root = Path(args.local_root).resolve()
    if not local_root.exists() or not local_root.is_dir():
        print(f"Local root does not exist or is not a directory: {local_root}", file=sys.stderr)
        return 1

    exclude_top_dirs = normalize_names(DEFAULT_EXCLUDE_TOP_DIRS + args.exclude_top_dir)
    include_top_dirs = normalize_names(args.include_top_dir)
    if args.with_ckpt:
        include_top_dirs.add("ckpt")
    exclude_names = normalize_names(DEFAULT_EXCLUDE_NAMES + args.exclude_name)
    exclude_suffixes = normalize_suffixes(DEFAULT_EXCLUDE_SUFFIXES + args.exclude_suffix)
    empty_dirs = normalize_names(DEFAULT_CREATE_EMPTY_DIRS + args.create_empty_dir)

    files = build_file_list(
        local_root=local_root,
        exclude_top_dirs=exclude_top_dirs,
        include_top_dirs=include_top_dirs,
        exclude_names=exclude_names,
        exclude_suffixes=exclude_suffixes,
    )

    if args.dry_run:
        print_plan(files, local_root, empty_dirs)
        return 0

    password = resolve_password(args)
    summary = SyncSummary(scanned=len(files))

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(args.host, port=args.port, username=args.user, password=password, timeout=20)
    sftp = ssh.open_sftp()
    try:
        summary.created_dirs += ensure_remote_dir(sftp, args.remote_root)
        for directory in sorted(empty_dirs):
            remote_dir = posixpath.join(args.remote_root, directory)
            summary.created_dirs += ensure_remote_dir(sftp, remote_dir)
            print(f"DIR {directory}")

        for local_path in files:
            relative = local_path.relative_to(local_root).as_posix()
            remote_path = posixpath.join(args.remote_root, relative)
            summary.created_dirs += ensure_remote_dir(sftp, posixpath.dirname(remote_path))
            if not remote_needs_upload(sftp, local_path, remote_path, args.force):
                summary.skipped += 1
                print(f"SKIP {relative}")
                continue

            sftp.put(str(local_path), remote_path)
            local_stat = local_path.stat()
            try:
                sftp.utime(remote_path, (int(local_stat.st_atime), int(local_stat.st_mtime)))
            except OSError:
                pass
            summary.uploaded += 1
            summary.bytes_sent += local_stat.st_size
            print(f"UPLOAD {relative}")
    finally:
        sftp.close()
        ssh.close()

    print("--- SUMMARY ---")
    print(f"scanned={summary.scanned}")
    print(f"uploaded={summary.uploaded}")
    print(f"skipped={summary.skipped}")
    print(f"created_dirs={summary.created_dirs}")
    print(f"bytes_sent={summary.bytes_sent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
