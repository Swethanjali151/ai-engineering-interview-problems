"""Tool-calling planner, privacy gate, follow-up resolver, and grounded answer synthesizer."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .executor import SystemExecutor
from .tools import ToolObservation, ToolRegistry


@dataclass
class AssistantTurn:
    """Structured result of answering a user's hardware question."""

    question: str
    tools_called: list[str]
    observations: dict[str, ToolObservation]
    answer: str
    llm_backend: str
    data_left_machine: bool


_TOPIC_TO_TOOLS: list[tuple[re.Pattern[str], list[str], str]] = [
    (
        re.compile(r"\b(add\s+more\s+ram|upgrade\s+ram|ram\s+slots?|dimm|sodimm|max\s+ram|maximum\s+ram|memory\s+slots?|how\s+much\s+more\s+ram)\b", re.I),
        ["inspect_memory", "inspect_memory_slots"],
        "memory_upgrade",
    ),
    (
        re.compile(r"\b(ram|memory|swap)\b", re.I),
        ["inspect_memory"],
        "memory",
    ),
    (
        re.compile(r"\b(ssd|nvme|hdd|disk|drive|storage|sata)\b", re.I),
        ["inspect_storage"],
        "storage",
    ),
    (
        re.compile(r"\b(gpu|graphics|vga|nvidia|radeon|integrated\s+graphics|vram)\b", re.I),
        ["inspect_gpu"],
        "gpu",
    ),
    (
        re.compile(r"\b(cpu|processor|cores?|threads?|clock|mhz|architecture|x86|arm)\b", re.I),
        ["inspect_cpu"],
        "cpu",
    ),
    (
        re.compile(r"\b(laptop|model|motherboard|board|bios|vendor|manufacturer|serial)\b", re.I),
        ["inspect_board_dmi"],
        "board",
    ),
    (
        re.compile(r"\b(battery|charge|charging|health|wear|power)\b", re.I),
        ["inspect_battery"],
        "battery",
    ),
    (
        re.compile(r"\b(kernel|os|linux|distro|uname)\b", re.I),
        ["inspect_os_kernel"],
        "os",
    ),
    (
        re.compile(r"\b(all\s+specs|full\s+specs|hardware\s+summary|overview|everything)\b", re.I),
        [
            "inspect_board_dmi",
            "inspect_cpu",
            "inspect_memory",
            "inspect_storage",
            "inspect_gpu",
            "inspect_os_kernel",
        ],
        "overview",
    ),
]


class HardwareAssistant:
    """Privacy-first Linux hardware Q&A assistant with tool calling and anti-hallucination grounding."""

    def __init__(
        self,
        executor: SystemExecutor,
        registry: ToolRegistry | None = None,
        llm_provider: str = "auto",
        ollama_model: str = "llama3.2",
        ollama_url: str = "http://127.0.0.1:11434",
        allow_remote_llm: bool = False,
        openai_model: str = "gpt-4o-mini",
        openai_base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self.executor = executor
        self.registry = registry or ToolRegistry()
        self.llm_provider = llm_provider
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url.rstrip("/")
        self.allow_remote_llm = allow_remote_llm
        self.openai_model = openai_model
        self.openai_base_url = openai_base_url.rstrip("/")

        self.history: list[dict[str, str]] = []
        self.tool_cache: dict[str, ToolObservation] = {}
        self.last_topic: str | None = None

    def clear_state(self) -> None:
        self.history.clear()
        self.tool_cache.clear()
        self.last_topic = None

    def privacy_status(self) -> dict[str, Any]:
        return {
            "llm_provider": self.llm_provider,
            "allow_remote_llm": self.allow_remote_llm,
            "local_only": not self.allow_remote_llm,
            "ollama_url": self.ollama_url,
        }

    def _plan_tools_deterministic(self, question: str) -> tuple[list[str], str | None]:
        planned: list[str] = []
        matched_topic: str | None = None

        for pattern, tools, topic in _TOPIC_TO_TOOLS:
            if pattern.search(question):
                for t in tools:
                    if t not in planned:
                        planned.append(t)
                if matched_topic is None:
                    matched_topic = topic

        # Handle conversational follow-ups like "and what about slots?" / "how much?" / "is it fast?"
        q_lower = question.lower()
        if not planned and self.last_topic:
            if any(w in q_lower for w in ("slot", "upgrade", "add", "max", "expand")) and self.last_topic in (
                "memory",
                "memory_upgrade",
            ):
                planned = ["inspect_memory", "inspect_memory_slots"]
                matched_topic = "memory_upgrade"
            elif any(w in q_lower for w in ("how about", "what about", "tell me more", "details")):
                # Re-use last topic if no new entity named
                for _, tools, topic in _TOPIC_TO_TOOLS:
                    if topic == self.last_topic:
                        planned = list(tools)
                        matched_topic = topic
                        break

        return planned, matched_topic

    def _execute_tool(self, tool_name: str, refresh: bool = False) -> ToolObservation:
        if not refresh and tool_name in self.tool_cache:
            return self.tool_cache[tool_name]
        obs = self.registry.execute(tool_name, self.executor)
        self.tool_cache[tool_name] = obs
        return obs

    def _try_ollama_tool_loop(self, question: str) -> tuple[list[str], dict[str, ToolObservation], str] | None:
        """Attempt local Ollama function-calling loop (zero data leaves the machine)."""
        system_msg = (
            "You are a local Linux hardware assistant. NEVER guess or invent hardware specifications. "
            "Always call the read-only inspection tools first to gather facts. If a tool returns "
            "permission_denied or unavailable, explicitly state that you cannot verify that detail and why."
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_msg}]
        for turn in self.history[-6:]:
            messages.append(turn)
        messages.append({"role": "user", "content": question})

        called: list[str] = []
        obs_map: dict[str, ToolObservation] = {}

        for _ in range(4):
            payload = {
                "model": self.ollama_model,
                "stream": False,
                "messages": messages,
                "tools": self.registry.openai_tool_schemas(),
            }
            req = urllib.request.Request(
                f"{self.ollama_url}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, ValueError, OSError):
                return None

            msg = body.get("message", {})
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                content = (msg.get("content") or "").strip()
                if content and called:
                    return called, obs_map, content
                return None

            messages.append(msg)
            for tc in tool_calls:
                fn_name = tc.get("function", {}).get("name", "")
                if not self.registry.get(fn_name):
                    obs = ToolObservation(fn_name, "unavailable", {}, notes=["Tool not allow-listed."])
                else:
                    obs = self._execute_tool(fn_name)
                    if fn_name not in called:
                        called.append(fn_name)
                    obs_map[fn_name] = obs
                messages.append(
                    {
                        "role": "tool",
                        "content": json.dumps(obs.to_dict()),
                    }
                )
        return None

    def _try_remote_openai_tool_loop(self, question: str) -> tuple[list[str], dict[str, ToolObservation], str] | None:
        """Optional remote OpenAI-compatible tool-calling loop; blocked unless allow_remote_llm=True."""
        api_key = os.getenv("OPENAI_API_KEY")
        if not self.allow_remote_llm or not api_key:
            return None

        system_msg = (
            "You are a Linux hardware assistant. Answer ONLY from tool observations. "
            "If a tool fails or lacks root permissions, state what you do not know and why."
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_msg}]
        for turn in self.history[-6:]:
            messages.append(turn)
        messages.append({"role": "user", "content": question})

        called: list[str] = []
        obs_map: dict[str, ToolObservation] = {}

        for _ in range(4):
            payload = {
                "model": self.openai_model,
                "temperature": 0.0,
                "messages": messages,
                "tools": self.registry.openai_tool_schemas(),
            }
            req = urllib.request.Request(
                f"{self.openai_base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, ValueError, OSError):
                return None

            choice = body["choices"][0]["message"]
            tool_calls = choice.get("tool_calls") or []
            if not tool_calls:
                content = (choice.get("content") or "").strip()
                if content and called:
                    return called, obs_map, content
                return None

            messages.append(choice)
            for tc in tool_calls:
                fn_name = tc.get("function", {}).get("name", "")
                obs = (
                    self._execute_tool(fn_name)
                    if self.registry.get(fn_name)
                    else ToolObservation(fn_name, "unavailable", {}, notes=["Tool not allow-listed."])
                )
                if fn_name not in called:
                    called.append(fn_name)
                obs_map[fn_name] = obs
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", fn_name),
                        "content": json.dumps(obs.to_dict()),
                    }
                )
        return None

    def _synthesize_grounded_answer(
        self, question: str, obs_map: dict[str, ToolObservation]
    ) -> str:
        """Produce a plain-language, strictly grounded answer directly from ToolObservations."""
        if not obs_map:
            return (
                "I don't know because that question doesn't map to any allow-listed read-only "
                "hardware inspection tool (CPU, RAM/slots, storage, GPU, motherboard, battery, or OS kernel)."
            )

        parts: list[str] = []

        # RAM + Upgrade / Slots
        if "inspect_memory_slots" in obs_map:
            mem_obs = obs_map.get("inspect_memory")
            slots_obs = obs_map["inspect_memory_slots"]
            if slots_obs.status == "ok":
                d = slots_obs.data
                installed = d.get("installed_gb")
                used = d.get("slots_used")
                total = d.get("slots_total")
                max_cap = d.get("max_capacity_gb")
                add_stick = d.get("max_single_stick_addable_gb")
                free_slots = d.get("slots_free")

                if free_slots == 0:
                    parts.append(
                        f"You have {installed:g} GB installed across all {used} of {total} slots "
                        f"(the board supports up to {max_cap:g} GB, so adding another stick requires "
                        f"replacing an existing DIMM)."
                    )
                elif installed is not None and used is not None and total is not None and max_cap is not None:
                    parts.append(
                        f"You have {installed:g} GB in {used} of {total} slots. "
                        f"The board supports up to {max_cap:g} GB, so you can add a stick of up to {add_stick:g} GB."
                    )
                else:
                    parts.append(
                        f"I inspected SMBIOS memory slots ({', '.join(slots_obs.sources)}), "
                        "but some fields were missing from firmware tables."
                    )
            else:
                ram_part = ""
                if mem_obs and mem_obs.status == "ok":
                    gib = mem_obs.data.get("ram_total_gib")
                    nom = mem_obs.data.get("ram_total_gb_nominal")
                    ram_part = f"You currently have {nom or gib} GB ({gib} GiB) of total RAM. "
                parts.append(
                    f"{ram_part}I don't know how many RAM slots are free or the maximum board capacity "
                    f"because {'; '.join(slots_obs.notes)}"
                )
        elif "inspect_memory" in obs_map:
            mem = obs_map["inspect_memory"]
            if mem.status == "ok":
                d = mem.data
                gib = d.get("ram_total_gib")
                nom = d.get("ram_total_gb_nominal")
                avail = d.get("ram_available_gib")
                swap = d.get("swap_total_gib")
                parts.append(
                    f"You have {nom or gib} GB ({gib} GiB) of RAM"
                    + (f", with {avail} GiB currently available" if avail is not None else "")
                    + (f" and {swap} GiB swap" if swap is not None else "")
                    + "."
                )
            else:
                parts.append("I don't know how much RAM you have because memory inspection failed.")

        # Storage
        if "inspect_storage" in obs_map:
            st = obs_map["inspect_storage"]
            if st.status in ("ok", "partial"):
                disks = st.data.get("disks", [])
                if not disks:
                    parts.append("No physical block disks were reported by the system.")
                else:
                    desc_list = []
                    for disk in disks:
                        model = disk.get("model") or disk["name"]
                        nvme_tag = "NVMe SSD" if disk.get("is_nvme") else disk.get("media_type", "disk")
                        desc_list.append(
                            f"{disk['name']} ({model}, {disk['size_gb']} GB / {disk['size_gib']} GiB, {nvme_tag})"
                        )
                    q_lower = question.lower()
                    if "nvme" in q_lower:
                        nvme_disks = [d for d in disks if d.get("is_nvme")]
                        if nvme_disks:
                            parts.append("Yes — your storage includes NVMe SSD(s): " + "; ".join(desc_list) + ".")
                        else:
                            parts.append("No NVMe drives detected. Detected disks: " + "; ".join(desc_list) + ".")
                    else:
                        parts.append("Storage drives: " + "; ".join(desc_list) + ".")
            else:
                parts.append("I don't know your storage details: " + "; ".join(st.notes))

        # GPU
        if "inspect_gpu" in obs_map:
            gpu = obs_map["inspect_gpu"]
            if gpu.status == "ok":
                pci_gpus = gpu.data.get("pci_gpus", [])
                nv_gpus = gpu.data.get("nvidia_gpus", [])
                lines = []
                for g in pci_gpus:
                    vendor = f"{g['vendor']} " if g.get("vendor") else ""
                    lines.append(f"{vendor}{g.get('device')} ({g.get('class')})")
                for ng in nv_gpus:
                    lines.append(f"{ng['name']} ({ng['vram']} VRAM, driver {ng['driver_version']})")
                if lines:
                    parts.append("Detected GPU(s): " + "; ".join(lines) + ".")
                else:
                    parts.append(
                        f"DRM card entries found ({', '.join(gpu.data.get('drm_cards', []))}), "
                        "but detailed PCI GPU names were unavailable."
                    )
            else:
                parts.append("I don't know your GPU specs: " + "; ".join(gpu.notes))

        # CPU
        if "inspect_cpu" in obs_map:
            cpu = obs_map["inspect_cpu"]
            if cpu.status in ("ok", "partial"):
                d = cpu.data
                model = d.get("model_name") or "Unknown CPU"
                cores = d.get("physical_cores")
                threads = d.get("logical_cpus")
                arch = d.get("architecture")
                parts.append(
                    f"CPU: {model}"
                    + (f" ({arch})" if arch else "")
                    + (f", {cores} physical cores / {threads} logical CPUs" if cores and threads else "")
                    + "."
                )
            else:
                parts.append("I don't know your CPU specs: " + "; ".join(cpu.notes))

        # Board / DMI
        if "inspect_board_dmi" in obs_map:
            bd = obs_map["inspect_board_dmi"]
            if bd.status == "ok":
                d = bd.data
                vendor = d.get("sys_vendor") or d.get("board_vendor") or d.get("manufacturer") or "Unknown"
                prod = d.get("product_name") or d.get("board_name") or "Unknown"
                bios = d.get("bios_version")
                parts.append(
                    f"System/Board: {vendor} {prod}" + (f" (BIOS {bios})" if bios else "") + "."
                )
            else:
                parts.append("I don't know the motherboard/system model: " + "; ".join(bd.notes))

        # Battery
        if "inspect_battery" in obs_map:
            bat = obs_map["inspect_battery"]
            if bat.status == "ok":
                bats = bat.data.get("batteries", [])
                if not bats:
                    parts.append("No battery detected (AC-only or desktop system).")
                else:
                    b_strs = []
                    for b in bats:
                        s = f"{b['name']}: {b.get('capacity', '?')}% ({b.get('status', 'unknown')})"
                        if "health_percent" in b:
                            s += f", health ~{b['health_percent']}%"
                        b_strs.append(s)
                    parts.append("Battery: " + "; ".join(b_strs) + ".")
            else:
                parts.append("I don't know the battery state: " + "; ".join(bat.notes))

        # OS / Kernel
        if "inspect_os_kernel" in obs_map:
            os_obs = obs_map["inspect_os_kernel"]
            if os_obs.status == "ok":
                parts.append(f"OS/Kernel: {os_obs.data.get('uname') or os_obs.data.get('proc_version')}.")
            else:
                parts.append("I don't know the kernel version: " + "; ".join(os_obs.notes))

        return " ".join(parts)

    def ask(self, question: str, refresh: bool = False) -> AssistantTurn:
        """Answer a natural-language hardware question using allow-listed read-only tools."""
        q = question.strip()
        if not q:
            return AssistantTurn(q, [], {}, "Please enter a hardware question.", "deterministic", False)

        # 1. Try local Ollama tool-calling if requested or auto-available
        if self.llm_provider in ("ollama", "auto"):
            res = self._try_ollama_tool_loop(q)
            if res is not None:
                called, obs_map, answer = res
                self._record_history(q, answer)
                return AssistantTurn(q, called, obs_map, answer, f"ollama:{self.ollama_model}", False)

        # 2. Try remote OpenAI tool-calling ONLY if explicitly opted in
        if self.llm_provider == "openai":
            if not self.allow_remote_llm:
                return AssistantTurn(
                    q,
                    [],
                    {},
                    "Remote LLM is disabled for privacy (hardware data must not leave this machine). "
                    "Pass `--allow-remote-llm` only if you explicitly consent, or use local Ollama / deterministic mode.",
                    "privacy_blocked",
                    False,
                )
            res = self._try_remote_openai_tool_loop(q)
            if res is not None:
                called, obs_map, answer = res
                self._record_history(q, answer)
                return AssistantTurn(q, called, obs_map, answer, f"openai:{self.openai_model}", True)

        # 3. Deterministic intent planner + grounded synthesis (100% local, zero hallucinations)
        planned_tools, topic = self._plan_tools_deterministic(q)
        if topic:
            self.last_topic = topic

        obs_map: dict[str, ToolObservation] = {}
        for t in planned_tools:
            obs_map[t] = self._execute_tool(t, refresh=refresh)

        answer = self._synthesize_grounded_answer(q, obs_map)
        self._record_history(q, answer)
        return AssistantTurn(q, planned_tools, obs_map, answer, "deterministic_grounded", False)

    def _record_history(self, question: str, answer: str) -> None:
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer})
