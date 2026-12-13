"""Interactive CLI chat interface for the Linux Hardware Q&A Assistant."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .executor import LocalLinuxExecutor
from .fixtures import build_fixture_executor
from .planner import HardwareAssistant


def _print_turn(turn, verbose_tools: bool = False) -> None:
    if verbose_tools and turn.tools_called:
        print(f"  [tools: {', '.join(turn.tools_called)} | backend={turn.llm_backend} | local_only={not turn.data_left_machine}]")
        for tname, obs in turn.observations.items():
            print(f"    - {tname} ({obs.status}) sources={obs.sources}")
    print(f"Assistant: {turn.answer}\n")


def run_repl(assistant: HardwareAssistant, verbose_tools: bool = True) -> None:
    print("Linux Hardware Q&A Assistant (read-only, local-first)")
    print("Commands: /tools, /inspect <tool>, /privacy, /clear, /help, /exit\n")

    while True:
        try:
            line = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/help":
            print(
                "  /tools          List allow-listed read-only inspection tools\n"
                "  /inspect <name> Run a single tool and print structured JSON output\n"
                "  /privacy        Show privacy & LLM routing settings\n"
                "  /clear          Clear conversation history & cached tool results\n"
                "  /exit           Exit chat\n"
            )
            continue
        if line == "/tools":
            for spec in assistant.registry.list_tools():
                print(
                    f"  - {spec.name:22s} [{spec.privilege:17s}] "
                    f"cmds={spec.underlying_commands} — {spec.description}"
                )
            print()
            continue
        if line == "/privacy":
            print(json.dumps(assistant.privacy_status(), indent=2), "\n")
            continue
        if line == "/clear":
            assistant.clear_state()
            print("Conversation history and tool cache cleared.\n")
            continue
        if line.startswith("/inspect "):
            tool_name = line.split(None, 1)[1].strip()
            obs = assistant.registry.execute(tool_name, assistant.executor)
            print(json.dumps(obs.to_dict(), indent=2), "\n")
            continue

        turn = assistant.ask(line)
        _print_turn(turn, verbose_tools=verbose_tools)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local Linux Hardware Q&A Assistant")
    parser.add_argument("--ask", help="Ask a single question and exit")
    parser.add_argument(
        "--fixture",
        choices=["thinkpad_root", "ubuntu_unprivileged"],
        help="Replay a captured Linux hardware fixture (useful for testing on non-Linux hosts)",
    )
    parser.add_argument(
        "--llm",
        choices=["auto", "ollama", "openai", "deterministic"],
        default=os.getenv("HW_ASSISTANT_LLM", "auto"),
        help="LLM backend: 'auto' tries local Ollama then grounded deterministic fallback",
    )
    parser.add_argument("--ollama-model", default=os.getenv("OLLAMA_MODEL", "llama3.2"))
    parser.add_argument("--allow-sudo", action="store_true", help="Permit non-interactive `sudo -n dmidecode`")
    parser.add_argument(
        "--allow-remote-llm",
        action="store_true",
        help="Explicit opt-in required before sending hardware info to a remote OpenAI-compatible API",
    )
    parser.add_argument("--quiet-tools", action="store_true", help="Hide tool provenance lines")
    parser.add_argument("--serve", action="store_true", help="Start local web chat UI server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args(argv)

    if args.fixture:
        executor = build_fixture_executor(args.fixture, allow_sudo=args.allow_sudo)
    else:
        if sys.platform != "linux":
            print(
                "[Note] Host OS is not Linux; run on Linux or pass `--fixture thinkpad_root` "
                "to replay real Linux outputs.",
                file=sys.stderr,
            )
        executor = LocalLinuxExecutor(allow_sudo=args.allow_sudo)

    assistant = HardwareAssistant(
        executor=executor,
        llm_provider=args.llm,
        ollama_model=args.ollama_model,
        allow_remote_llm=args.allow_remote_llm,
    )

    if args.serve:
        from .web_ui import serve_web_ui

        serve_web_ui(assistant, host=args.host, port=args.port)
        return 0

    if args.ask:
        turn = assistant.ask(args.ask)
        _print_turn(turn, verbose_tools=not args.quiet_tools)
        return 0

    run_repl(assistant, verbose_tools=not args.quiet_tools)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
