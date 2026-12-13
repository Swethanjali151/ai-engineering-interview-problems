# Problem 2 — Architecture & Design: Hardware Q&A Assistant for Your Linux Laptop

## 1. Design Philosophy: Tool-Calling & Safety First
In local hardware inspection, the LLM is **never** trusted as a source of hardware facts or arbitrary shell execution. All signal lives in:
1. **Strict Read-Only Allow-List (`hw_assistant/executor.py`)**
2. **Typed, Schema-Driven Tool Layer with Fallback Chains (`hw_assistant/tools.py`)**
3. **Deterministic Structured Parsers (`hw_assistant/parsers.py`)**
4. **Honest Grounding & Privacy Controls (`hw_assistant/planner.py`)**

---

## 2. Safety Architecture (`SafeCommandPolicy` & `LocalLinuxExecutor`)
- **Zero shell execution:** `subprocess.run(..., shell=False)` is enforced everywhere. Even if an LLM hallucinates `; rm -rf /`, `bash -c`, or `$(...)`, it cannot execute.
- **Exact `(binary, args_tuple)` allow-list (`ALLOWED_COMMANDS`):** Only approved binaries (`lscpu`, `lsblk`, `free`, `lspci`, `dmidecode`, `uname`, `glxinfo`, `nvidia-smi`) with exact read-only argument tuples are accepted. Path-qualified binaries (`/tmp/lscpu`) and unapproved flags (`lscpu --sysroot=...`, `dmidecode --dump-bin`) raise `SecurityPolicyError`.
- **Confined virtual filesystem reads:** `read_file` / `list_dir` resolve symlinks via `os.path.realpath()` and only allow reads under `/proc/cpuinfo`, `/proc/meminfo`, `/proc/version`, `/sys/class/dmi/id/`, `/sys/class/power_supply/`, `/sys/class/drm/`, and `/sys/block/`. Traversal (`..`) and backslash paths are blocked.
- **Resource bounds:** Every command runs with `LC_ALL=C` (locale-independent parsing), a `4.0s` timeout, and a `256 KiB` stdout cap.

---

## 3. Permissions Handling (`dmidecode` vs Unprivileged Sources)
Some hardware questions (total RAM, CPU, disks, GPU, laptop model) never need root:
- Total RAM comes from `/proc/meminfo` + `free -b`.
- Board/laptop model comes from `/sys/class/dmi/id/*` (readable unprivileged on modern Linux).
- Storage & NVMe status come from `lsblk -J -b` (or `/sys/block/*`).

However, **RAM DIMM slots (used/free) and maximum supported board RAM** come from SMBIOS tables (`dmidecode -t memory`), which require root (`CAP_SYS_RAWIO` / `/dev/mem` or `/sys/firmware/dmi/tables/*`).
- **Default behavior (`allow_sudo=False`):** Never prompts for a password or silently escalates. When `dmidecode` returns `permission_denied`, `inspect_memory_slots` reports `status="permission_denied"` and the assistant answers honestly with what it *does* know (e.g., total RAM from `/proc/meminfo`) and explicitly says **"I don't know how many RAM slots are free or the maximum board capacity because `dmidecode -t memory` requires root privileges."**
- **Explicit opt-in (`--allow-sudo`):** Uses `sudo -n dmidecode -t memory` (non-interactive only — fails safely if NOPASSWD sudoers isn't configured for that exact read-only command).

---

## 4. Portability Across Linux Distros & Missing Tools
Every tool implements a tiered fallback chain:
- **CPU:** `lscpu -J` -> `lscpu` (text) -> `/proc/cpuinfo`
- **Memory:** `/proc/meminfo` + `free -b`
- **Storage:** `lsblk -J -b` -> `/sys/block/<dev>/{size,queue/rotational,device/model}`
- **GPU:** `lspci -mm` -> `lspci` + optional `nvidia-smi` + `/sys/class/drm/`
- **Board/DMI:** `/sys/class/dmi/id/*` -> `dmidecode -t baseboard`

For testing and cross-OS verification (e.g., on Windows or CI without root), `SystemExecutor` swaps cleanly between `LocalLinuxExecutor` and `MockLinuxExecutor` (`fixtures.py`).

---

## 5. Privacy & Anti-Hallucination
- **Local-first by default:** `--llm auto` tries a local **Ollama** server (`http://127.0.0.1:11434`) and falls back to the 100% local `deterministic_grounded` planner & synthesizer.
- **Remote LLM blocked by default:** Setting `--llm openai` is rejected with `privacy_blocked` unless `--allow-remote-llm` is explicitly passed.
- **Anti-hallucination:** The deterministic synthesizer formats answers strictly from parsed `ToolObservation` fields and refuses to guess on missing tools, permission errors, or out-of-scope questions.
