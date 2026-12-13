"""Deterministic parsers normalizing raw Linux hardware command/sysfs outputs into structured dicts."""

from __future__ import annotations

import json
import re
from typing import Any


def bytes_to_gib(num_bytes: int | float) -> float:
    return round(float(num_bytes) / (1024 ** 3), 2)


def bytes_to_gb_decimal(num_bytes: int | float) -> float:
    return round(float(num_bytes) / (1000 ** 3), 1)


def parse_size_to_gb(size_str: str) -> float | None:
    """Parse dmidecode memory size strings such as '16 GB', '16384 MB', '64 GB' into GB."""
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(GB|GiB|MB|MiB|KB|TB)\s*$", size_str, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).upper()
    if unit in ("GB", "GIB"):
        return round(val, 2)
    if unit in ("MB", "MIB"):
        return round(val / 1024.0, 2)
    if unit == "TB":
        return round(val * 1024.0, 2)
    if unit == "KB":
        return round(val / (1024.0 * 1024.0), 4)
    return None


def parse_lscpu_json(stdout: str) -> dict[str, Any]:
    """Parse `lscpu -J` JSON output into normalized CPU fields."""
    data = json.loads(stdout)
    entries = data.get("lscpu", [])
    kv: dict[str, str] = {}
    for item in entries:
        field = str(item.get("field", "")).rstrip(":").strip()
        val = str(item.get("data", "")).strip()
        if field:
            kv[field] = val
    return _normalize_lscpu_kv(kv)


def parse_lscpu_text(stdout: str) -> dict[str, Any]:
    """Parse plain-text `lscpu` key-value lines."""
    kv: dict[str, str] = {}
    for line in stdout.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        kv[k.strip()] = v.strip()
    return _normalize_lscpu_kv(kv)


def _normalize_lscpu_kv(kv: dict[str, str]) -> dict[str, Any]:
    def _to_int(key: str) -> int | None:
        raw = kv.get(key)
        if not raw:
            return None
        m = re.search(r"\d+", raw)
        return int(m.group(0)) if m else None

    threads_per_core = _to_int("Thread(s) per core") or 1
    cores_per_socket = _to_int("Core(s) per socket")
    sockets = _to_int("Socket(s)") or 1
    logical_cpus = _to_int("CPU(s)")
    physical_cores = (
        cores_per_socket * sockets
        if cores_per_socket is not None
        else (logical_cpus // threads_per_core if logical_cpus else None)
    )
    return {
        "architecture": kv.get("Architecture"),
        "vendor": kv.get("Vendor ID"),
        "model_name": kv.get("Model name"),
        "logical_cpus": logical_cpus,
        "physical_cores": physical_cores,
        "threads_per_core": threads_per_core,
        "sockets": sockets,
        "max_mhz": kv.get("CPU max MHz"),
        "virtualization": kv.get("Virtualization"),
        "l3_cache": kv.get("L3 cache"),
    }


def parse_proc_cpuinfo(content: str) -> dict[str, Any]:
    """Fallback CPU parser using `/proc/cpuinfo` when `lscpu` is unavailable."""
    processors = 0
    model_name = None
    vendor = None
    core_ids: set[tuple[str, str]] = set()
    phys_id = "0"
    for line in content.splitlines():
        if not line.strip():
            continue
        if ":" not in line:
            continue
        k, v = [p.strip() for p in line.split(":", 1)]
        if k == "processor":
            processors += 1
        elif k == "model name" and not model_name:
            model_name = v
        elif k == "vendor_id" and not vendor:
            vendor = v
        elif k == "physical id":
            phys_id = v
        elif k == "core id":
            core_ids.add((phys_id, v))
    return {
        "architecture": None,
        "vendor": vendor,
        "model_name": model_name,
        "logical_cpus": processors or None,
        "physical_cores": len(core_ids) if core_ids else None,
    }


def parse_free_bytes(stdout: str) -> dict[str, Any]:
    """Parse `free -b` output into normalized RAM & swap metrics."""
    out: dict[str, Any] = {}
    for line in stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        label = parts[0].rstrip(":").lower()
        if label == "mem" and len(parts) >= 4:
            total = int(parts[1])
            used = int(parts[2])
            free_b = int(parts[3])
            avail = int(parts[6]) if len(parts) >= 7 else free_b
            out["ram_total_bytes"] = total
            out["ram_total_gib"] = bytes_to_gib(total)
            out["ram_used_gib"] = bytes_to_gib(used)
            out["ram_available_gib"] = bytes_to_gib(avail)
        elif label == "swap" and len(parts) >= 4:
            total = int(parts[1])
            used = int(parts[2])
            out["swap_total_gib"] = bytes_to_gib(total)
            out["swap_used_gib"] = bytes_to_gib(used)
    return out


def parse_proc_meminfo(content: str) -> dict[str, Any]:
    """Parse `/proc/meminfo` (values in kB) into normalized RAM metrics."""
    vals_kb: dict[str, int] = {}
    for line in content.splitlines():
        m = re.match(r"^([^:]+):\s+(\d+)\s*kB", line)
        if m:
            vals_kb[m.group(1).strip()] = int(m.group(2))
    out: dict[str, Any] = {}
    if "MemTotal" in vals_kb:
        total_b = vals_kb["MemTotal"] * 1024
        out["ram_total_bytes"] = total_b
        out["ram_total_gib"] = bytes_to_gib(total_b)
        out["ram_total_gb_nominal"] = round(vals_kb["MemTotal"] / (1024 * 1024), 1)
    if "MemAvailable" in vals_kb:
        out["ram_available_gib"] = bytes_to_gib(vals_kb["MemAvailable"] * 1024)
    if "SwapTotal" in vals_kb:
        out["swap_total_gib"] = bytes_to_gib(vals_kb["SwapTotal"] * 1024)
    return out


def parse_dmidecode_memory(stdout: str) -> dict[str, Any]:
    """Parse `dmidecode -t memory` for slots total/used/free, max board capacity, and DIMMs."""
    blocks = re.split(r"\nHandle\s+0x[0-9A-Fa-f]+,", "\n" + stdout)
    max_capacity_gb: float | None = None
    number_of_slots: int | None = None
    dimms: list[dict[str, Any]] = []

    for block in blocks:
        if "Physical Memory Array" in block:
            m_cap = re.search(r"Maximum Capacity:\s*(.+)", block)
            if m_cap:
                max_capacity_gb = parse_size_to_gb(m_cap.group(1).strip())
            m_num = re.search(r"Number Of Devices:\s*(\d+)", block)
            if m_num:
                number_of_slots = int(m_num.group(1))
        elif "\nMemory Device" in block or block.strip().startswith("DMI type 17"):
            size_m = re.search(r"^\s*Size:\s*(.+)$", block, re.MULTILINE)
            loc_m = re.search(r"^\s*Locator:\s*(.+)$", block, re.MULTILINE)
            type_m = re.search(r"^\s*Type:\s*(.+)$", block, re.MULTILINE)
            speed_m = re.search(r"^\s*(?:Configured Memory )?Speed:\s*(.+)$", block, re.MULTILINE)
            ff_m = re.search(r"^\s*Form Factor:\s*(.+)$", block, re.MULTILINE)
            mfg_m = re.search(r"^\s*Manufacturer:\s*(.+)$", block, re.MULTILINE)

            size_raw = size_m.group(1).strip() if size_m else "Unknown"
            populated = "no module installed" not in size_raw.lower() and size_raw != "Unknown"
            size_gb = parse_size_to_gb(size_raw) if populated else 0.0
            dimms.append(
                {
                    "locator": loc_m.group(1).strip() if loc_m else None,
                    "populated": populated,
                    "size_raw": size_raw,
                    "size_gb": size_gb,
                    "type": type_m.group(1).strip() if type_m else None,
                    "speed": speed_m.group(1).strip() if speed_m else None,
                    "form_factor": ff_m.group(1).strip() if ff_m else None,
                    "manufacturer": mfg_m.group(1).strip() if mfg_m else None,
                }
            )

    slots_total = number_of_slots if number_of_slots is not None else (len(dimms) if dimms else None)
    slots_used = sum(1 for d in dimms if d["populated"]) if dimms else None
    slots_free = (slots_total - slots_used) if (slots_total is not None and slots_used is not None) else None
    installed_gb = round(sum(d["size_gb"] or 0.0 for d in dimms if d["populated"]), 2) if dimms else None

    max_addable_total_gb = (
        max(0.0, round(max_capacity_gb - installed_gb, 2))
        if (max_capacity_gb is not None and installed_gb is not None)
        else None
    )
    per_slot_cap_gb = (
        round(max_capacity_gb / slots_total, 2)
        if (max_capacity_gb is not None and slots_total)
        else None
    )
    max_single_stick_gb = (
        min(max_addable_total_gb, per_slot_cap_gb)
        if (max_addable_total_gb is not None and per_slot_cap_gb is not None and slots_free and slots_free > 0)
        else 0.0 if slots_free == 0 else None
    )

    return {
        "max_capacity_gb": max_capacity_gb,
        "installed_gb": installed_gb,
        "slots_total": slots_total,
        "slots_used": slots_used,
        "slots_free": slots_free,
        "per_slot_max_gb": per_slot_cap_gb,
        "max_addable_total_gb": max_addable_total_gb,
        "max_single_stick_addable_gb": max_single_stick_gb,
        "dimms": dimms,
    }


def parse_lsblk_json(stdout: str) -> list[dict[str, Any]]:
    """Parse `lsblk -J -b -o ...` output into normalized physical disks & partitions."""
    data = json.loads(stdout)
    devices: list[dict[str, Any]] = []
    for dev in data.get("blockdevices", []):
        dev_type = str(dev.get("type", ""))
        if dev_type not in ("disk", "nvme"):
            continue
        name = str(dev.get("name", ""))
        size_b = int(dev.get("size") or 0)
        tran = (dev.get("tran") or "").strip().lower() or None
        if not tran and name.startswith("nvme"):
            tran = "nvme"
        rota = dev.get("rota")
        is_rotational = bool(int(rota)) if rota is not None and str(rota).isdigit() else bool(rota)
        media_type = "HDD" if is_rotational else ("NVMe SSD" if tran == "nvme" else "SSD")

        children = dev.get("children") or []
        mounts = [c.get("mountpoint") for c in children if c.get("mountpoint")]
        if dev.get("mountpoint"):
            mounts.append(dev.get("mountpoint"))

        devices.append(
            {
                "name": name,
                "model": (dev.get("model") or "").strip() or None,
                "size_bytes": size_b,
                "size_gb": bytes_to_gb_decimal(size_b),
                "size_gib": bytes_to_gib(size_b),
                "transport": tran,
                "is_nvme": tran == "nvme" or name.startswith("nvme"),
                "rotational": is_rotational,
                "media_type": media_type,
                "mountpoints": mounts,
            }
        )
    return devices


def parse_lspci(stdout: str) -> list[dict[str, Any]]:
    """Parse `lspci -mm` or standard `lspci` output into categorized PCI devices."""
    devices: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        # Handle `lspci -mm`: 00:02.0 "VGA compatible controller" "Intel Corporation" "Iris Xe Graphics" ...
        if '"' in line:
            parts = re.findall(r'^(\S+)\s+"([^"]*)"\s+"([^"]*)"\s+"([^"]*)"', line)
            if parts:
                slot, dev_class, vendor, device = parts[0]
                devices.append(
                    {
                        "slot": slot,
                        "class": dev_class,
                        "vendor": vendor,
                        "device": device,
                    }
                )
                continue
        # Fallback standard `lspci`: 00:02.0 VGA compatible controller: Intel Corporation ...
        m = re.match(r"^(\S+)\s+([^:]+):\s+(.+)$", line)
        if m:
            devices.append(
                {
                    "slot": m.group(1),
                    "class": m.group(2).strip(),
                    "vendor": None,
                    "device": m.group(3).strip(),
                }
            )
    return devices


def extract_gpus_from_pci(pci_devices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter PCI devices for VGA / 3D / Display controllers."""
    gpu_keywords = ("vga", "3d controller", "display controller", "graphics")
    gpus: list[dict[str, Any]] = []
    for dev in pci_devices:
        cls_lower = str(dev.get("class", "")).lower()
        if any(k in cls_lower for k in gpu_keywords):
            gpus.append(dev)
    return gpus


def parse_nvidia_smi(stdout: str) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader`."""
    gpus: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append({"name": parts[0], "vram": parts[1], "driver_version": parts[2]})
    return gpus


def parse_dmidecode_baseboard(stdout: str) -> dict[str, str]:
    """Parse `dmidecode -t baseboard` / `dmidecode -t system` fields."""
    fields: dict[str, str] = {}
    for key in ("Manufacturer", "Product Name", "Version", "Serial Number"):
        m = re.search(rf"^\s*{re.escape(key)}:\s*(.+)$", stdout, re.MULTILINE)
        if m:
            fields[key.lower().replace(" ", "_")] = m.group(1).strip()
    return fields
