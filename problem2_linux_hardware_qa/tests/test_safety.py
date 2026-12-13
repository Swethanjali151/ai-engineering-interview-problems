"""Security & safety boundary tests for Problem 2 (allow-list, path traversal, sudo, privacy)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hw_assistant.executor import MockLinuxExecutor, SafeCommandPolicy, SecurityPolicyError
from hw_assistant.fixtures import build_fixture_executor
from hw_assistant.planner import HardwareAssistant


class TestSafetyBoundaries(unittest.TestCase):
    def test_blocks_unlisted_commands_and_shell_invocations(self) -> None:
        for bad in (
            ["rm", "-rf", "/"],
            ["bash", "-c", "lscpu"],
            ["sh", "-c", "cat /etc/passwd"],
            ["cat", "/etc/shadow"],
            ["python3", "-c", "print(1)"],
            ["/usr/bin/lscpu"],
        ):
            with self.assertRaises(SecurityPolicyError, msg=f"Should block {bad}"):
                SafeCommandPolicy.validate_command(bad)

    def test_blocks_unapproved_flags_on_allowed_binaries(self) -> None:
        for bad in (
            ["lscpu", "--sysroot=/tmp/evil"],
            ["lsblk", "--discard"],
            ["dmidecode", "--dump-bin", "/tmp/dmi.bin"],
            ["sudo", "dmidecode", "-t", "memory"],  # missing -n
            ["sudo", "-n", "bash"],
        ):
            with self.assertRaises(SecurityPolicyError, msg=f"Should block {bad}"):
                SafeCommandPolicy.validate_command(bad)

    def test_allows_exact_read_only_commands(self) -> None:
        for good in (
            ["lscpu", "-J"],
            ["free", "-b"],
            ["lsblk", "-J", "-b", "-o", "NAME,TYPE,SIZE,MODEL,TRAN,ROTA,MOUNTPOINT"],
            ["dmidecode", "-t", "memory"],
            ["sudo", "-n", "dmidecode", "-t", "memory"],
        ):
            SafeCommandPolicy.validate_command(good)

    def test_blocks_paths_outside_proc_and_sys(self) -> None:
        for bad_path in (
            "/etc/passwd",
            "/home/user/.ssh/id_rsa",
            "/proc/../etc/passwd",
            "/sys/class/dmi/id/../../shadow",
            "/proc/self/environ",
            "C:\\Windows\\System32\\drivers\\etc\\hosts",
        ):
            with self.assertRaises(SecurityPolicyError, msg=f"Should block {bad_path}"):
                SafeCommandPolicy.validate_sys_path(bad_path)

    def test_sudo_disabled_by_default_in_executor(self) -> None:
        ex = MockLinuxExecutor(allow_sudo=False)
        res = ex.run(["dmidecode", "-t", "memory"], use_sudo=True)
        self.assertEqual(res.status, "permission_denied")

    def test_remote_llm_blocked_without_explicit_opt_in(self) -> None:
        ex = build_fixture_executor("thinkpad_root")
        assistant = HardwareAssistant(executor=ex, llm_provider="openai", allow_remote_llm=False)
        turn = assistant.ask("How much RAM do I have?")
        self.assertEqual(turn.llm_backend, "privacy_blocked")
        self.assertFalse(turn.data_left_machine)
        self.assertIn("privacy", turn.answer.lower())


if __name__ == "__main__":
    unittest.main()
