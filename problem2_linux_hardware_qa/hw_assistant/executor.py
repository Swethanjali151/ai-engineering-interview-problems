"""Read-only, allow-listed system inspection executor with strict safety boundaries.

Key security guarantees:
1. No shell execution (`shell=False` always).
2. Explicit command + argument allow-list: only pre-approved binaries and exact
   read-only flags may be invoked. Arbitrary flags (e.g., `-w`, `--output`, `bash -c`)
   and path traversal (`..`, non-whitelisted paths) are rejected before execution.
3. Virtual filesystem reads are strictly confined to `/proc` and `/sys` (using realpath
   resolution to defeat symlink/dotdot escapes) and capped in byte size.
4. Sudo/privilege escalation is NEVER invoked automatically unless `--allow-sudo`
   is explicitly enabled, and even then uses `sudo -n` (non-interactive) only on
   specifically allow-listed read-only `dmidecode` invocations.
"""

from __future__ import annotations

import os
import posixpath
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Protocol


class SecurityPolicyError(Exception):
    """Raised whenever a command or file read violates the read-only safety policy."""


@dataclass(frozen=True)
class CommandResult:
    """Normalized execution result returned by any SystemExecutor."""

    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    status: str  # "ok", "permission_denied", "missing_tool", "timeout", "error"
    duration_ms: float


# Exact allow-list: binary -> set of allowed fixed argument tuples.
# Notice: no arbitrary flag combinations, no shell metacharacters, no write flags.
ALLOWED_COMMANDS: dict[str, tuple[tuple[str, ...], ...]] = {
    "lscpu": ((), ("-J",)),
    "lsblk": (
        ("-J", "-b", "-o", "NAME,TYPE,SIZE,MODEL,TRAN,ROTA,MOUNTPOINT"),
        ("-b", "-o", "NAME,TYPE,SIZE,MODEL,TRAN,ROTA,MOUNTPOINT"),
    ),
    "free": (("-b",),),
    "lspci": (("-mm",), ("-vmm",), ()),
    "dmidecode": (("-t", "memory"), ("-t", "baseboard"), ("-t", "system")),
    "uname": (("-a",), ("-r",)),
    "glxinfo": (("-B",),),
    "nvidia-smi": (("--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"),),
}

# Strict read-only sysfs/procfs prefixes.
ALLOWED_SYS_PREFIXES: tuple[str, ...] = (
    "/proc/cpuinfo",
    "/proc/meminfo",
    "/proc/version",
    "/sys/class/dmi/id/",
    "/sys/class/power_supply/",
    "/sys/class/drm/",
    "/sys/block/",
)


class SafeCommandPolicy:
    """Validates every command invocation and sysfs/procfs read against the read-only allow-list."""

    @staticmethod
    def validate_command(argv: list[str]) -> tuple[str, tuple[str, ...]]:
        if not argv or not isinstance(argv, list):
            raise SecurityPolicyError("Command must be a non-empty argument list.")

        binary = argv[0]
        args = tuple(argv[1:])

        # Reject path-qualified binaries (e.g., /tmp/lscpu) or shell metacharacters
        if "/" in binary or "\\" in binary:
            raise SecurityPolicyError(f"Path-qualified binary '{binary}' is not permitted.")

        if binary == "sudo":
            # Only `sudo -n dmidecode -t <allowed>` is permitted when allow_sudo=True
            if len(args) < 2 or args[0] != "-n":
                raise SecurityPolicyError("Only non-interactive 'sudo -n' is allowed.")
            inner_bin = args[1]
            inner_args = args[2:]
            if inner_bin != "dmidecode" or inner_args not in ALLOWED_COMMANDS["dmidecode"]:
                raise SecurityPolicyError(
                    f"Elevated execution forbidden for '{' '.join(argv)}'."
                )
            return binary, args

        if binary not in ALLOWED_COMMANDS:
            raise SecurityPolicyError(f"Command '{binary}' is not in the read-only allow-list.")

        if args not in ALLOWED_COMMANDS[binary]:
            raise SecurityPolicyError(
                f"Arguments {list(args)} are not allow-listed for '{binary}'."
            )
        return binary, args

    @staticmethod
    def validate_sys_path(path: str) -> str:
        if not path or "\x00" in path:
            raise SecurityPolicyError("Invalid path.")
        if "\\" in path:
            raise SecurityPolicyError("Backslashes are not allowed in Linux sysfs/procfs paths.")
        normalized = posixpath.normpath(path)
        if ".." in normalized.split("/"):
            raise SecurityPolicyError("Path traversal '..' is forbidden.")
        # Preserve trailing slash distinction for directory checks
        check_path = normalized + ("/" if path.endswith("/") and not normalized.endswith("/") else "")
        if not any(
            check_path == prefix.rstrip("/") or check_path.startswith(prefix)
            for prefix in ALLOWED_SYS_PREFIXES
        ):
            raise SecurityPolicyError(
                f"Read access denied for '{path}': outside allowed /proc and /sys hardware paths."
            )
        return normalized


class SystemExecutor(Protocol):
    """Protocol implemented by both LocalLinuxExecutor and deterministic MockLinuxExecutor."""

    def run(self, argv: list[str], use_sudo: bool = False) -> CommandResult:
        ...

    def read_file(self, path: str) -> tuple[bool, str, str]:
        """Return (ok, content, error_status)."""
        ...

    def list_dir(self, path: str) -> tuple[bool, list[str], str]:
        """Return (ok, entries, error_status)."""
        ...


class LocalLinuxExecutor:
    """Executes allow-listed read-only hardware inspection commands on the local Linux host."""

    def __init__(
        self,
        timeout_s: float = 4.0,
        max_output_bytes: int = 262_144,
        allow_sudo: bool = False,
    ) -> None:
        self.timeout_s = timeout_s
        self.max_output_bytes = max_output_bytes
        self.allow_sudo = allow_sudo

    def run(self, argv: list[str], use_sudo: bool = False) -> CommandResult:
        full_argv = ["sudo", "-n", *argv] if use_sudo else list(argv)
        if use_sudo and not self.allow_sudo:
            return CommandResult(
                command=full_argv,
                returncode=1,
                stdout="",
                stderr="Elevated sudo execution is disabled (pass --allow-sudo to permit sudo -n).",
                status="permission_denied",
                duration_ms=0.0,
            )

        SafeCommandPolicy.validate_command(full_argv)
        binary_path = shutil.which(full_argv[0])
        if not binary_path:
            return CommandResult(
                command=full_argv,
                returncode=127,
                stdout="",
                stderr=f"Tool '{full_argv[0]}' not found in PATH.",
                status="missing_tool",
                duration_ms=0.0,
            )

        env = {
            "PATH": os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"),
            "LC_ALL": "C",
            "LANG": "C",
        }
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [binary_path, *full_argv[1:]],
                shell=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                env=env,
            )
            dur = round((time.perf_counter() - t0) * 1000, 2)
            stdout = proc.stdout[: self.max_output_bytes]
            stderr = proc.stderr[:4096]
            if proc.returncode == 0:
                status = "ok"
            elif "permission denied" in stderr.lower() or "operation not permitted" in stderr.lower() or "/dev/mem" in stderr.lower():
                status = "permission_denied"
            elif "a password is required" in stderr.lower() or "sudo:" in stderr.lower():
                status = "permission_denied"
            else:
                status = "error"
            return CommandResult(
                command=full_argv,
                returncode=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                status=status,
                duration_ms=dur,
            )
        except subprocess.TimeoutExpired:
            return CommandResult(
                command=full_argv,
                returncode=124,
                stdout="",
                stderr=f"Command timed out after {self.timeout_s}s.",
                status="timeout",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            )
        except PermissionError as exc:
            return CommandResult(
                command=full_argv,
                returncode=13,
                stdout="",
                stderr=str(exc),
                status="permission_denied",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

    def read_file(self, path: str) -> tuple[bool, str, str]:
        safe_path = SafeCommandPolicy.validate_sys_path(path)
        real = os.path.realpath(safe_path)
        if not any(real == p.rstrip("/") or real.startswith(p) for p in ALLOWED_SYS_PREFIXES):
            raise SecurityPolicyError(f"Resolved symlink '{real}' escapes allowed /proc or /sys paths.")
        try:
            with open(real, "r", encoding="utf-8", errors="replace") as f:
                return True, f.read(self.max_output_bytes), "ok"
        except PermissionError:
            return False, "", "permission_denied"
        except FileNotFoundError:
            return False, "", "missing_file"
        except OSError as exc:
            return False, "", f"error:{exc}"

    def list_dir(self, path: str) -> tuple[bool, list[str], str]:
        safe_path = SafeCommandPolicy.validate_sys_path(path)
        real = os.path.realpath(safe_path)
        if not any(real == p.rstrip("/") or real.startswith(p) for p in ALLOWED_SYS_PREFIXES):
            raise SecurityPolicyError(f"Resolved symlink '{real}' escapes allowed /proc or /sys paths.")
        try:
            return True, sorted(os.listdir(real)), "ok"
        except PermissionError:
            return False, [], "permission_denied"
        except FileNotFoundError:
            return False, [], "missing_file"
        except OSError as exc:
            return False, [], f"error:{exc}"


class MockLinuxExecutor:
    """Replay executor backed by captured Linux hardware outputs for testing and cross-OS demos."""

    def __init__(
        self,
        command_outputs: dict[tuple[str, ...], CommandResult] | None = None,
        files: dict[str, str] | None = None,
        dirs: dict[str, list[str]] | None = None,
        allow_sudo: bool = False,
    ) -> None:
        self.command_outputs = command_outputs or {}
        self.files = files or {}
        self.dirs = dirs or {}
        self.allow_sudo = allow_sudo
        self.call_history: list[list[str]] = []

    def run(self, argv: list[str], use_sudo: bool = False) -> CommandResult:
        full_argv = ["sudo", "-n", *argv] if use_sudo else list(argv)
        if use_sudo and not self.allow_sudo:
            return CommandResult(
                command=full_argv,
                returncode=1,
                stdout="",
                stderr="Elevated sudo execution is disabled.",
                status="permission_denied",
                duration_ms=0.0,
            )
        SafeCommandPolicy.validate_command(full_argv)
        self.call_history.append(full_argv)
        key = tuple(full_argv)
        if key in self.command_outputs:
            return self.command_outputs[key]
        # Fallback to base command key if sudo variant mapped
        if tuple(argv) in self.command_outputs and use_sudo:
            return self.command_outputs[tuple(argv)]
        return CommandResult(
            command=full_argv,
            returncode=127,
            stdout="",
            stderr=f"Tool '{full_argv[0]}' not present in mock fixture.",
            status="missing_tool",
            duration_ms=0.1,
        )

    def read_file(self, path: str) -> tuple[bool, str, str]:
        safe_path = SafeCommandPolicy.validate_sys_path(path)
        if safe_path in self.files:
            return True, self.files[safe_path], "ok"
        return False, "", "missing_file"

    def list_dir(self, path: str) -> tuple[bool, list[str], str]:
        safe_path = SafeCommandPolicy.validate_sys_path(path)
        if safe_path in self.dirs:
            return True, list(self.dirs[safe_path]), "ok"
        return False, [], "missing_file"
