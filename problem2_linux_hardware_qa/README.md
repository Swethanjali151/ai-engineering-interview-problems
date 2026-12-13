# Problem 2: A Hardware Q&A Assistant for Your Linux Laptop

Local, privacy-first CLI hardware assistant powered by allow-listed read-only system tools (`lscpu`, `lsblk`, `free`, `lspci`, `dmidecode`, `/proc`, `/sys`), structured parsers, and grounded tool-calling.

## Quick Start

### 1. Run on a Linux Laptop
```bash
PYTHONPATH=problem2_linux_hardware_qa python -m hw_assistant
```
Optional flags:
- `--allow-sudo` — Permit non-interactive `sudo -n dmidecode -t ...` for RAM slot/board capacity inspection
- `--llm ollama --ollama-model llama3.2` — Use local Ollama tool-calling (default `auto` tries Ollama, then falls back to local deterministic grounded mode)
- `--ask "Can I add more RAM, and how much?"` — Single-question mode

### 2. Replay Captured Linux Hardware Fixtures (Cross-Platform Demo)
```bash
# Full root/SMBIOS fixture (reproduces the 16 GB in 1 of 2 slots / 64 GB max / add up to 32 GB example)
PYTHONPATH=problem2_linux_hardware_qa python -m hw_assistant --fixture thinkpad_root --llm deterministic --ask "Can I add more RAM, and how much?"

# Unprivileged fixture (demonstrates honest "I don't know" degradation when dmidecode lacks root)
PYTHONPATH=problem2_linux_hardware_qa python -m hw_assistant --fixture ubuntu_unprivileged --llm deterministic --ask "Can I add more RAM, and how much?"
```

### 3. Run Unit & Safety Tests
```bash
python -m unittest discover -s problem2_linux_hardware_qa/tests -v
```

See [DESIGN.md](./DESIGN.md) for the security allow-list, permissions strategy, portability fallbacks, and privacy model.
