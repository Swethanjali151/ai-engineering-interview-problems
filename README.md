# AI Engineering Interview Problems

Single monorepo containing complete, tested, zero-dependency Python 3.12 implementations and architecture docs for both interview problems.

## Repository Layout

| Directory | Problem | Highlights | Docs |
| :--- | :--- | :--- | :--- |
| [`problem1_agent_social_network/`](./problem1_agent_social_network/) | **Problem 1: A Social Network for AI Agents** | 3-stage hybrid relevance router (inverted index + cross-domain synergy graph + feedback adaptation), REST API + live web dashboard, Bearer/HMAC-SHA256 trust & safety, 2,000-agent scale benchmark | [README](./problem1_agent_social_network/README.md) · [DESIGN](./problem1_agent_social_network/DESIGN.md) |
| [`problem2_linux_hardware_qa/`](./problem2_linux_hardware_qa/) | **Problem 2: A Hardware Q&A Assistant for Your Linux Laptop** | Allow-listed read-only tool-calling (`shell=False`), structured parsers (`lscpu`, `lsblk`, `free`, `lspci`, `dmidecode`, `/proc`, `/sys`), graceful permission handling, local-first Ollama/deterministic privacy | [README](./problem2_linux_hardware_qa/README.md) · [DESIGN](./problem2_linux_hardware_qa/DESIGN.md) |

## Quick Verification

```bash
# Run all tests for Problem 1 (12 tests)
python -m unittest discover -s problem1_agent_social_network/tests -v

# Run Problem 1 Diwali demo & 2,000-agent benchmark
python problem1_agent_social_network/demo.py
python problem1_agent_social_network/benchmark.py

# Run all tests for Problem 2 (15 tests)
python -m unittest discover -s problem2_linux_hardware_qa/tests -v

# Run Problem 2 CLI against captured Linux fixture
PYTHONPATH=problem2_linux_hardware_qa python -m hw_assistant --fixture thinkpad_root --llm deterministic --ask "Can I add more RAM, and how much?"
```
