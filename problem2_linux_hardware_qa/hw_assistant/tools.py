"""Typed, read-only system-inspection tools with fallback chains and provenance tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .executor import CommandResult, SystemExecutor
from .parsers import (
    extract_gpus_from_pci,
    parse_dmidecode_baseboard,
    parse_dmidecode_memory,
    parse_free_bytes,
    parse_lscpu_json,
    parse_lscpu_text,
    parse_lsblk_json,
    parse_lspci,
    parse_nvidia_smi,
    parse_proc_cpuinfo,
    parse_proc_meminfo,
)


@dataclass
class ToolObservation:
    """Structured tool output with provenance and explicit error/permission status."""

    tool_name: str
    status: str  # "ok", "partial", "permission_denied", "unavailable"
    data: dict[str, Any]
    sources: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "status": self.status,
            "data": self.data,
            "sources": self.sources,
            "notes": self.notes,
        }


@dataclass
class ToolSpec:
    """Schema & metadata exposed to the LLM planner and `/tools` command."""

    name: str
    description: str
    privilege: str  # "unprivileged" | "elevated_optional"
    underlying_commands: list[str]
    handler: Callable[[SystemExecutor], ToolObservation]

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        }


def inspect_cpu(executor: SystemExecutor) -> ToolObservation:
    res_j = executor.run(["lscpu", "-J"])
    if res_j.status == "ok" and res_j.stdout.strip():
        try:
            return ToolObservation(
                tool_name="inspect_cpu",
                status="ok",
                data=parse_lscpu_json(res_j.stdout),
                sources=["lscpu -J"],
            )
        except ValueError:
            pass

    res_t = executor.run(["lscpu"])
    if res_t.status == "ok" and res_t.stdout.strip():
        return ToolObservation(
            tool_name="inspect_cpu",
            status="ok",
            data=parse_lscpu_text(res_t.stdout),
            sources=["lscpu"],
        )

    ok, content, err = executor.read_file("/proc/cpuinfo")
    if ok and content:
        return ToolObservation(
            tool_name="inspect_cpu",
            status="partial",
            data=parse_proc_cpuinfo(content),
            sources=["/proc/cpuinfo"],
            notes=["lscpu unavailable; fell back to /proc/cpuinfo."],
        )

    return ToolObservation(
        tool_name="inspect_cpu",
        status="unavailable",
        data={},
        notes=[f"lscpu failed ({res_t.status}) and /proc/cpuinfo unreadable ({err})."],
    )


def inspect_memory(executor: SystemExecutor) -> ToolObservation:
    data: dict[str, Any] = {}
    sources: list[str] = []
    notes: list[str] = []

    ok, meminfo, _ = executor.read_file("/proc/meminfo")
    if ok and meminfo:
        data.update(parse_proc_meminfo(meminfo))
        sources.append("/proc/meminfo")

    res_free = executor.run(["free", "-b"])
    if res_free.status == "ok" and res_free.stdout.strip():
        data.update(parse_free_bytes(res_free.stdout))
        sources.append("free -b")
    elif not data:
        notes.append(f"free failed ({res_free.status}).")

    if data:
        return ToolObservation("inspect_memory", "ok", data, sources, notes)
    return ToolObservation(
        "inspect_memory",
        "unavailable",
        {},
        sources,
        notes or ["Neither /proc/meminfo nor free returned memory info."],
    )


def inspect_memory_slots(executor: SystemExecutor) -> ToolObservation:
    """Inspect DIMM slots, installed sticks, and maximum supported board RAM via dmidecode."""
    res: CommandResult = executor.run(["dmidecode", "-t", "memory"], use_sudo=False)
    used_cmd = "dmidecode -t memory"

    if res.status == "permission_denied":
        # Only attempts sudo -n if the executor was explicitly configured with allow_sudo=True
        sudo_res = executor.run(["dmidecode", "-t", "memory"], use_sudo=True)
        if sudo_res.status == "ok":
            res = sudo_res
            used_cmd = "sudo -n dmidecode -t memory"

    if res.status == "ok" and res.stdout.strip():
        parsed = parse_dmidecode_memory(res.stdout)
        return ToolObservation(
            tool_name="inspect_memory_slots",
            status="ok",
            data=parsed,
            sources=[used_cmd],
        )

    if res.status == "permission_denied":
        return ToolObservation(
            tool_name="inspect_memory_slots",
            status="permission_denied",
            data={},
            sources=[],
            notes=[
                "Reading SMBIOS memory slot layout and maximum board RAM capacity via `dmidecode -t memory` "
                "requires root privileges (permission denied). Start with `--allow-sudo` (with passwordless "
                "sudo configured for `dmidecode`) or run `sudo dmidecode -t memory` locally."
            ],
        )

    return ToolObservation(
        tool_name="inspect_memory_slots",
        status="unavailable",
        data={},
        notes=[f"`dmidecode -t memory` unavailable ({res.status}): {res.stderr.strip()}"],
    )


def inspect_storage(executor: SystemExecutor) -> ToolObservation:
    res = executor.run(["lsblk", "-J", "-b", "-o", "NAME,TYPE,SIZE,MODEL,TRAN,ROTA,MOUNTPOINT"])
    if res.status == "ok" and res.stdout.strip():
        try:
            disks = parse_lsblk_json(res.stdout)
            return ToolObservation(
                tool_name="inspect_storage",
                status="ok",
                data={"disks": disks},
                sources=["lsblk -J -b"],
            )
        except ValueError:
            pass

    # Portable sysfs fallback: inspect /sys/block/*
    ok_dir, entries, err = executor.list_dir("/sys/block/")
    if ok_dir and entries:
        disks: list[dict[str, Any]] = []
        for dev in entries:
            if dev.startswith(("loop", "ram", "dm-")):
                continue
            ok_s, size_s, _ = executor.read_file(f"/sys/block/{dev}/size")
            ok_r, rota_s, _ = executor.read_file(f"/sys/block/{dev}/queue/rotational")
            ok_m, model_s, _ = executor.read_file(f"/sys/block/{dev}/device/model")
            sectors = int(size_s.strip()) if ok_s and size_s.strip().isdigit() else 0
            size_b = sectors * 512
            is_rot = rota_s.strip() == "1" if ok_r else False
            is_nvme = dev.startswith("nvme")
            disks.append(
                {
                    "name": dev,
                    "model": model_s.strip() if ok_m else None,
                    "size_bytes": size_b,
                    "size_gb": round(size_b / (1000 ** 3), 1),
                    "transport": "nvme" if is_nvme else "unknown",
                    "is_nvme": is_nvme,
                    "rotational": is_rot,
                    "media_type": "HDD" if is_rot else ("NVMe SSD" if is_nvme else "SSD"),
                    "mountpoints": [],
                }
            )
        return ToolObservation(
            tool_name="inspect_storage",
            status="partial",
            data={"disks": disks},
            sources=["/sys/block/*"],
            notes=["lsblk failed; fell back to /sys/block."],
        )

    return ToolObservation(
        tool_name="inspect_storage",
        status="unavailable",
        data={},
        notes=[f"lsblk failed ({res.status}) and /sys/block unreadable ({err})."],
    )


def inspect_gpu(executor: SystemExecutor) -> ToolObservation:
    sources: list[str] = []
    notes: list[str] = []
    pci_gpus: list[dict[str, Any]] = []
    nvidia_gpus: list[dict[str, Any]] = []

    res_pci = executor.run(["lspci", "-mm"])
    if res_pci.status != "ok":
        res_pci = executor.run(["lspci"])
    if res_pci.status == "ok" and res_pci.stdout.strip():
        pci_devices = parse_lspci(res_pci.stdout)
        pci_gpus = extract_gpus_from_pci(pci_devices)
        sources.append(" ".join(res_pci.command))
    else:
        notes.append(f"lspci unavailable ({res_pci.status}).")

    res_nv = executor.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    )
    if res_nv.status == "ok" and res_nv.stdout.strip():
        nvidia_gpus = parse_nvidia_smi(res_nv.stdout)
        sources.append("nvidia-smi")

    # Also check /sys/class/drm for active display connectors / card entries
    ok_drm, drm_entries, _ = executor.list_dir("/sys/class/drm/")
    drm_cards = [e for e in drm_entries if e.startswith("card") and "-" not in e] if ok_drm else []
    if drm_cards:
        sources.append("/sys/class/drm/")

    if pci_gpus or nvidia_gpus or drm_cards:
        return ToolObservation(
            tool_name="inspect_gpu",
            status="ok",
            data={
                "pci_gpus": pci_gpus,
                "nvidia_gpus": nvidia_gpus,
                "drm_cards": drm_cards,
            },
            sources=sources,
            notes=notes,
        )

    return ToolObservation(
        tool_name="inspect_gpu",
        status="unavailable",
        data={},
        sources=sources,
        notes=notes or ["No GPU inspection tools or DRM sysfs entries were available."],
    )


def inspect_board_dmi(executor: SystemExecutor) -> ToolObservation:
    """Read motherboard/system model unprivileged from /sys/class/dmi/id/, falling back to dmidecode."""
    dmi_fields = {
        "sys_vendor": "/sys/class/dmi/id/sys_vendor",
        "product_name": "/sys/class/dmi/id/product_name",
        "product_version": "/sys/class/dmi/id/product_version",
        "board_vendor": "/sys/class/dmi/id/board_vendor",
        "board_name": "/sys/class/dmi/id/board_name",
        "bios_version": "/sys/class/dmi/id/bios_version",
    }
    data: dict[str, str] = {}
    sources: list[str] = []
    for key, path in dmi_fields.items():
        ok, val, _ = executor.read_file(path)
        if ok and val.strip():
            data[key] = val.strip()
    if data:
        sources.append("/sys/class/dmi/id/*")
        return ToolObservation("inspect_board_dmi", "ok", data, sources)

    res = executor.run(["dmidecode", "-t", "baseboard"])
    if res.status == "permission_denied":
        res = executor.run(["dmidecode", "-t", "baseboard"], use_sudo=True)
    if res.status == "ok" and res.stdout.strip():
        return ToolObservation(
            "inspect_board_dmi",
            "ok",
            parse_dmidecode_baseboard(res.stdout),
            [" ".join(res.command)],
        )
    return ToolObservation(
        "inspect_board_dmi",
        "permission_denied" if res.status == "permission_denied" else "unavailable",
        {},
        notes=["DMI sysfs unavailable and dmidecode lacked permission or is missing."],
    )


def inspect_battery(executor: SystemExecutor) -> ToolObservation:
    ok_dir, entries, err = executor.list_dir("/sys/class/power_supply/")
    if not ok_dir:
        return ToolObservation(
            "inspect_battery",
            "unavailable",
            {},
            notes=[f"/sys/class/power_supply unreadable ({err})."],
        )

    batteries: list[dict[str, Any]] = []
    for name in entries:
        if not name.startswith("BAT"):
            continue
        bat: dict[str, Any] = {"name": name}
        for attr in ("status", "capacity", "energy_full", "energy_full_design", "manufacturer", "model_name"):
            ok, val, _ = executor.read_file(f"/sys/class/power_supply/{name}/{attr}")
            if ok and val.strip():
                bat[attr] = val.strip()
        if "energy_full" in bat and "energy_full_design" in bat:
            try:
                health = round(100.0 * int(bat["energy_full"]) / int(bat["energy_full_design"]), 1)
                bat["health_percent"] = health
            except (ValueError, ZeroDivisionError):
                pass
        batteries.append(bat)

    if batteries:
        return ToolObservation("inspect_battery", "ok", {"batteries": batteries}, ["/sys/class/power_supply/*"])
    return ToolObservation(
        "inspect_battery",
        "ok",
        {"batteries": []},
        ["/sys/class/power_supply/*"],
        ["No battery detected (desktop or AC-only machine)."],
    )


def inspect_os_kernel(executor: SystemExecutor) -> ToolObservation:
    res = executor.run(["uname", "-a"])
    ok_ver, proc_ver, _ = executor.read_file("/proc/version")
    data: dict[str, Any] = {}
    sources: list[str] = []
    if res.status == "ok" and res.stdout.strip():
        data["uname"] = res.stdout.strip()
        sources.append("uname -a")
    if ok_ver and proc_ver.strip():
        data["proc_version"] = proc_ver.strip()
        sources.append("/proc/version")
    if data:
        return ToolObservation("inspect_os_kernel", "ok", data, sources)
    return ToolObservation("inspect_os_kernel", "unavailable", {}, notes=["uname and /proc/version unavailable."])


class ToolRegistry:
    """Registry of all read-only hardware inspection tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        for spec in [
            ToolSpec(
                name="inspect_cpu",
                description="Inspect CPU model, architecture, physical cores, logical threads, and cache.",
                privilege="unprivileged",
                underlying_commands=["lscpu -J", "lscpu", "/proc/cpuinfo"],
                handler=inspect_cpu,
            ),
            ToolSpec(
                name="inspect_memory",
                description="Inspect installed total/used/available RAM and swap.",
                privilege="unprivileged",
                underlying_commands=["/proc/meminfo", "free -b"],
                handler=inspect_memory,
            ),
            ToolSpec(
                name="inspect_memory_slots",
                description="Inspect RAM DIMM slots (used/free), installed sticks, and maximum supported board RAM.",
                privilege="elevated_optional",
                underlying_commands=["dmidecode -t memory"],
                handler=inspect_memory_slots,
            ),
            ToolSpec(
                name="inspect_storage",
                description="Inspect physical disks, capacity, NVMe vs SATA transport, and rotational (SSD vs HDD) flags.",
                privilege="unprivileged",
                underlying_commands=["lsblk -J -b", "/sys/block/*"],
                handler=inspect_storage,
            ),
            ToolSpec(
                name="inspect_gpu",
                description="Inspect integrated and discrete GPUs via lspci, nvidia-smi, and /sys/class/drm.",
                privilege="unprivileged",
                underlying_commands=["lspci -mm", "nvidia-smi", "/sys/class/drm/"],
                handler=inspect_gpu,
            ),
            ToolSpec(
                name="inspect_board_dmi",
                description="Inspect laptop/motherboard vendor, product model, and BIOS version.",
                privilege="unprivileged",
                underlying_commands=["/sys/class/dmi/id/*", "dmidecode -t baseboard"],
                handler=inspect_board_dmi,
            ),
            ToolSpec(
                name="inspect_battery",
                description="Inspect laptop battery charge level, status, and wear/health percentage.",
                privilege="unprivileged",
                underlying_commands=["/sys/class/power_supply/*"],
                handler=inspect_battery,
            ),
            ToolSpec(
                name="inspect_os_kernel",
                description="Inspect Linux kernel release and OS version string.",
                privilege="unprivileged",
                underlying_commands=["uname -a", "/proc/version"],
                handler=inspect_os_kernel,
            ),
        ]:
            self._tools[spec.name] = spec

    def list_tools(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def openai_tool_schemas(self) -> list[dict[str, Any]]:
        return [t.to_openai_schema() for t in self._tools.values()]

    def execute(self, name: str, executor: SystemExecutor) -> ToolObservation:
        spec = self._tools.get(name)
        if not spec:
            return ToolObservation(
                tool_name=name,
                status="unavailable",
                data={},
                notes=[f"Unknown tool '{name}'."],
            )
        return spec.handler(executor)
