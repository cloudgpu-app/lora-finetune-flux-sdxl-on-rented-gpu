import tempfile
import unittest
from pathlib import Path

from vram_preflight import estimate_lora_vram
from scripts.validate_dataset import validate_dataset


class TestPreflight(unittest.TestCase):
    def test_flux_fp8_fits_24gb(self):
        r = estimate_lora_vram(model="flux-dev", dtype="fp8", resolution=1024, batch_size=1, rank=16)
        self.assertLess(r["estimated_vram_gb"], 22.0)
        self.assertIn("24 GB", r["recommended_gpu"])

    def test_flux_bf16_needs_48gb_or_more(self):
        r = estimate_lora_vram(model="flux-dev", dtype="bf16", resolution=1024, batch_size=2, rank=32, cache_text_encoder=False)
        self.assertGreater(r["estimated_vram_gb"], 32.0)

    def test_sdxl_fits_24gb(self):
        r = estimate_lora_vram(model="sdxl", dtype="bf16", resolution=1024, batch_size=2, rank=32)
        self.assertLess(r["estimated_vram_gb"], 22.0)

    def test_invalid_resolution_raises(self):
        with self.assertRaises(ValueError):
            estimate_lora_vram(resolution=500)

    def test_dataset_validator(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "sample_01.png").write_bytes(b"fake")
            (d / "sample_01.txt").write_text("a studio product photo of a ceramic mug", encoding="utf-8")
            rep = validate_dataset(d)
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["valid_pairs"], 1)

            (d / "sample_02.jpg").write_bytes(b"fake")
            rep2 = validate_dataset(d)
            self.assertFalse(rep2["ok"])
            self.assertEqual(rep2["missing_captions"], ["sample_02.jpg"])


if __name__ == "__main__":
    unittest.main()
