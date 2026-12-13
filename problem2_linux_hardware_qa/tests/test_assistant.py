"""End-to-end Q&A, follow-up, permission-degradation, and CLI tests for Problem 2."""

from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hw_assistant.cli import main as cli_main
from hw_assistant.fixtures import build_fixture_executor
from hw_assistant.planner import HardwareAssistant


class TestHardwareAssistant(unittest.TestCase):
    def test_core_questions_and_followup_on_thinkpad_fixture(self) -> None:
        ex = build_fixture_executor("thinkpad_root")
        assistant = HardwareAssistant(executor=ex, llm_provider="deterministic")

        # 1. How much RAM do I have?
        t1 = assistant.ask("How much RAM do I have?")
        self.assertIn("inspect_memory", t1.tools_called)
        self.assertIn("15.6", t1.answer)

        # 2. Is my SSD NVMe?
        t2 = assistant.ask("Is my SSD NVMe?")
        self.assertIn("inspect_storage", t2.tools_called)
        self.assertIn("Yes", t2.answer)
        self.assertIn("NVMe", t2.answer)

        # 3. Can I add more RAM, and how much? (PDF example!)
        t3 = assistant.ask("Can I add more RAM, and how much?")
        self.assertIn("inspect_memory_slots", t3.tools_called)
        self.assertIn("16 GB in 1 of 2 slots", t3.answer)
        self.assertIn("64 GB", t3.answer)
        self.assertIn("32 GB", t3.answer)

        # 4. Follow-up: "and what about the GPU?"
        t4 = assistant.ask("and what about the GPU?")
        self.assertIn("inspect_gpu", t4.tools_called)
        self.assertIn("RTX 4060", t4.answer)
        self.assertIn("Iris Xe", t4.answer)

    def test_graceful_permission_denied_says_i_dont_know(self) -> None:
        ex = build_fixture_executor("ubuntu_unprivileged", allow_sudo=False)
        assistant = HardwareAssistant(executor=ex, llm_provider="deterministic")

        turn = assistant.ask("Can I add more RAM, and how much?")
        self.assertEqual(turn.observations["inspect_memory_slots"].status, "permission_denied")
        self.assertIn("I don't know", turn.answer)
        self.assertIn("root privileges", turn.answer)

    def test_unknown_question_does_not_hallucinate(self) -> None:
        ex = build_fixture_executor("thinkpad_root")
        assistant = HardwareAssistant(executor=ex, llm_provider="deterministic")
        turn = assistant.ask("What is the ambient room temperature?")
        self.assertEqual(turn.tools_called, [])
        self.assertIn("I don't know", turn.answer)

    def test_cli_one_shot_fixture_mode(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--fixture", "thinkpad_root", "--ask", "Can I add more RAM, and how much?"])
        self.assertEqual(code, 0)
        out = buf.getvalue()
        self.assertIn("16 GB in 1 of 2 slots", out)
        self.assertIn("32 GB", out)


if __name__ == "__main__":
    unittest.main()
