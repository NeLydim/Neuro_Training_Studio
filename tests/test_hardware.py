from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from neuro_trainer.hardware import GPUInfo, detect_hardware, parse_nvidia_smi


class HardwareTests(unittest.TestCase):
    def test_parse_nvidia_smi_row(self) -> None:
        info = parse_nvidia_smi("NVIDIA GeForce RTX 5070 Ti, 16303, 617.14\n")
        self.assertIsNotNone(info)
        assert info is not None
        self.assertEqual(info.name, "NVIDIA GeForce RTX 5070 Ti")
        self.assertEqual(info.vram_mib, 16303)
        self.assertEqual(info.driver, "617.14")

    def test_parse_empty_or_malformed_output(self) -> None:
        self.assertIsNone(parse_nvidia_smi(""))
        self.assertIsNone(parse_nvidia_smi("not,a,valid,row,extra"))

    def test_detect_hardware_keeps_unknown_gpu_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            info = detect_hardware(Path(temporary), gpu_probe=lambda: None)
        self.assertGreater(info.ram_total_mib or 0, 0)
        self.assertGreaterEqual(info.disk_free_mib or 0, 0)
        self.assertIsNone(info.gpu)
        self.assertTrue(info.python_version)

    def test_detect_hardware_uses_injected_gpu_without_requiring_nvidia(self) -> None:
        gpu = GPUInfo("Test GPU", 16303, "test-driver")
        with tempfile.TemporaryDirectory() as temporary:
            info = detect_hardware(Path(temporary), gpu_probe=lambda: gpu)
        self.assertEqual(info.gpu, gpu)

    def test_gpu_probe_failure_is_not_a_startup_failure(self) -> None:
        def fail() -> None:
            raise RuntimeError("synthetic probe failure")

        with tempfile.TemporaryDirectory() as temporary:
            info = detect_hardware(Path(temporary), gpu_probe=fail)
        self.assertIsNone(info.gpu)


if __name__ == "__main__":
    unittest.main()
