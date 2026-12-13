"""Realistic captured Linux hardware fixtures for testing and cross-platform replay."""

from __future__ import annotations

import json

from .executor import CommandResult, MockLinuxExecutor


_LSCPU_JSON = json.dumps(
    {
        "lscpu": [
            {"field": "Architecture:", "data": "x86_64"},
            {"field": "Vendor ID:", "data": "GenuineIntel"},
            {"field": "Model name:", "data": "13th Gen Intel(R) Core(TM) i7-13700H"},
            {"field": "CPU(s):", "data": "20"},
            {"field": "Thread(s) per core:", "data": "2"},
            {"field": "Core(s) per socket:", "data": "14"},
            {"field": "Socket(s):", "data": "1"},
            {"field": "CPU max MHz:", "data": "5000.0000"},
            {"field": "Virtualization:", "data": "VT-x"},
            {"field": "L3 cache:", "data": "24 MiB"},
        ]
    }
)

_MEMINFO = """MemTotal:       16384000 kB
MemFree:         6120000 kB
MemAvailable:   11240000 kB
SwapTotal:       4194304 kB
SwapFree:        4194304 kB
"""

_FREE_B = """               total        used        free      shared  buff/cache   available
Mem:     16777216000  5670000000  6266880000   210000000  4840336000 11509760000
Swap:     4294967296           0  4294967296
"""

_DMIDECODE_MEMORY = """# dmidecode 3.5
Getting SMBIOS data from sysfs.
SMBIOS 3.4 present.

Handle 0x0010, DMI type 16, 23 bytes
Physical Memory Array
\tLocation: System Board Or Motherboard
\tUse: System Memory
\tError Correction Type: None
\tMaximum Capacity: 64 GB
\tNumber Of Devices: 2

Handle 0x0011, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0010
\tSize: 16 GB
\tForm Factor: SODIMM
\tLocator: DIMM 0
\tType: DDR5
\tSpeed: 4800 MT/s
\tManufacturer: Samsung

Handle 0x0012, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0010
\tSize: No Module Installed
\tForm Factor: Unknown
\tLocator: DIMM 1
\tType: Unknown
"""

_LSBLK_JSON = json.dumps(
    {
        "blockdevices": [
            {
                "name": "nvme0n1",
                "type": "disk",
                "size": 1000204886016,
                "model": "SAMSUNG MZVL21T0HCLR-00BL7",
                "tran": "nvme",
                "rota": 0,
                "mountpoint": None,
                "children": [
                    {"name": "nvme0n1p1", "type": "part", "size": 536870912, "mountpoint": "/boot/efi"},
                    {"name": "nvme0n1p2", "type": "part", "size": 999666966528, "mountpoint": "/"},
                ],
            }
        ]
    }
)

_LSPCI_MM = """00:02.0 "VGA compatible controller" "Intel Corporation" "Raptor Lake-P [Iris Xe Graphics]" -r04 "Lenovo" "Device 2300"
01:00.0 "3D controller" "NVIDIA Corporation" "AD107M [GeForce RTX 4060 Max-Q / Mobile]" -ra1 "Lenovo" "Device 2301"
00:14.3 "Network controller" "Intel Corporation" "Raptor Lake PCH CNVi WiFi" -r01 "Intel Corporation" "Device 0094"
"""

_NVIDIA_SMI = "NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 550.90.07\n"


def build_fixture_executor(name: str = "thinkpad_root", allow_sudo: bool = False) -> MockLinuxExecutor:
    """Create a realistic MockLinuxExecutor for `thinkpad_root` or `ubuntu_unprivileged`."""
    base_cmds = {
        ("lscpu", "-J"): CommandResult(["lscpu", "-J"], 0, _LSCPU_JSON, "", "ok", 4.1),
        ("free", "-b"): CommandResult(["free", "-b"], 0, _FREE_B, "", "ok", 2.0),
        (
            "lsblk",
            "-J",
            "-b",
            "-o",
            "NAME,TYPE,SIZE,MODEL,TRAN,ROTA,MOUNTPOINT",
        ): CommandResult(
            ["lsblk", "-J", "-b", "-o", "NAME,TYPE,SIZE,MODEL,TRAN,ROTA,MOUNTPOINT"],
            0,
            _LSBLK_JSON,
            "",
            "ok",
            3.5,
        ),
        ("lspci", "-mm"): CommandResult(["lspci", "-mm"], 0, _LSPCI_MM, "", "ok", 5.2),
        (
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ): CommandResult(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            0,
            _NVIDIA_SMI,
            "",
            "ok",
            12.3,
        ),
        ("uname", "-a"): CommandResult(
            ["uname", "-a"],
            0,
            "Linux thinkpad-p1 6.8.0-45-generic #45-Ubuntu SMP PREEMPT_DYNAMIC x86_64 GNU/Linux",
            "",
            "ok",
            1.2,
        ),
    }

    if name == "ubuntu_unprivileged":
        base_cmds[("dmidecode", "-t", "memory")] = CommandResult(
            ["dmidecode", "-t", "memory"],
            1,
            "",
            "/dev/mem: Permission denied",
            "permission_denied",
            1.4,
        )
    else:
        base_cmds[("dmidecode", "-t", "memory")] = CommandResult(
            ["dmidecode", "-t", "memory"],
            0,
            _DMIDECODE_MEMORY,
            "",
            "ok",
            3.0,
        )

    files = {
        "/proc/meminfo": _MEMINFO,
        "/proc/version": "Linux version 6.8.0-45-generic (buildd@lcy02-amd64-044)",
        "/sys/class/dmi/id/sys_vendor": "LENOVO\n",
        "/sys/class/dmi/id/product_name": "ThinkPad P1 Gen 6\n",
        "/sys/class/dmi/id/board_vendor": "LENOVO\n",
        "/sys/class/dmi/id/board_name": "21FVS01000\n",
        "/sys/class/dmi/id/bios_version": "N3ZET33W (1.20 )\n",
        "/sys/class/power_supply/BAT0/status": "Discharging\n",
        "/sys/class/power_supply/BAT0/capacity": "84\n",
        "/sys/class/power_supply/BAT0/energy_full": "81200000\n",
        "/sys/class/power_supply/BAT0/energy_full_design": "90010000\n",
        "/sys/class/power_supply/BAT0/manufacturer": "Celxpert\n",
    }
    dirs = {
        "/sys/class/power_supply/": ["AC", "BAT0"],
        "/sys/class/drm/": ["card0", "card0-eDP-1", "card1"],
    }
    return MockLinuxExecutor(
        command_outputs=base_cmds,
        files=files,
        dirs=dirs,
        allow_sudo=allow_sudo,
    )
