"""Unit tests for Problem 2 deterministic hardware output parsers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hw_assistant.fixtures import _DMIDECODE_MEMORY, _FREE_B, _LSBLK_JSON, _LSCPU_JSON, _LSPCI_MM, _MEMINFO
from hw_assistant.parsers import (
    extract_gpus_from_pci,
    parse_dmidecode_memory,
    parse_free_bytes,
    parse_lsblk_json,
    parse_lscpu_json,
    parse_lspci,
    parse_proc_meminfo,
)


class TestParsers(unittest.TestCase):
    def test_parse_lscpu_json(self) -> None:
        cpu = parse_lscpu_json(_LSCPU_JSON)
        self.assertEqual(cpu["architecture"], "x86_64")
        self.assertEqual(cpu["logical_cpus"], 20)
        self.assertEqual(cpu["physical_cores"], 14)
        self.assertIn("i7-13700H", cpu["model_name"])

    def test_parse_meminfo_and_free(self) -> None:
        mem = parse_proc_meminfo(_MEMINFO)
        self.assertEqual(mem["ram_total_gb_nominal"], 15.6)
        free_d = parse_free_bytes(_FREE_B)
        self.assertGreater(free_d["ram_total_gib"], 15.0)
        self.assertEqual(free_d["swap_total_gib"], 4.0)

    def test_parse_dmidecode_memory_example_case(self) -> None:
        dmi = parse_dmidecode_memory(_DMIDECODE_MEMORY)
        self.assertEqual(dmi["installed_gb"], 16.0)
        self.assertEqual(dmi["slots_used"], 1)
        self.assertEqual(dmi["slots_total"], 2)
        self.assertEqual(dmi["slots_free"], 1)
        self.assertEqual(dmi["max_capacity_gb"], 64.0)
        self.assertEqual(dmi["max_single_stick_addable_gb"], 32.0)

    def test_parse_lsblk_nvme(self) -> None:
        disks = parse_lsblk_json(_LSBLK_JSON)
        self.assertEqual(len(disks), 1)
        self.assertTrue(disks[0]["is_nvme"])
        self.assertEqual(disks[0]["media_type"], "NVMe SSD")
        self.assertEqual(disks[0]["size_gb"], 1000.2)

    def test_parse_lspci_and_filter_gpus(self) -> None:
        devs = parse_lspci(_LSPCI_MM)
        self.assertEqual(len(devs), 3)
        gpus = extract_gpus_from_pci(devs)
        self.assertEqual(len(gpus), 2)
        self.assertTrue(any("RTX 4060" in g["device"] for g in gpus))


if __name__ == "__main__":
    unittest.main()
