"""Checkpoint pin checks: the 1214 EXL3 v3 default, and (RUN_HF_PIN_CHECK=1) its pin on the public Hub."""
import json
import os
from pathlib import Path
import re
import unittest
import urllib.request

CONFIG = (Path(__file__).resolve().parent / "config.sh").read_text()
PINS = dict(re.findall(r"(Mia-AiLab/DeepSeek-V4\.1-Flash-1214-EXL3-v3-2\.9bpw)\) _mrev=([0-9a-f]{40})", CONFIG))


class DefaultCheckpointTest(unittest.TestCase):
    def test_1214_pin_is_the_default(self):
        self.assertIn('MODEL_ID="${MODEL_ID-Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw}"', CONFIG)
        self.assertIn('_mrev=8aa45ea4118eefed38765e226634c1ea4e34279a', CONFIG)


@unittest.skipUnless(os.environ.get("RUN_HF_PIN_CHECK") == "1", "requires public Hugging Face access")
class CheckpointPinTest(unittest.TestCase):
    def test_pins_resolve_with_checkpoint_files(self):
        self.assertEqual(len(PINS), 1)
        for repo, revision in PINS.items():
            url = f"https://huggingface.co/api/models/{repo}/revision/{revision}"
            with urllib.request.urlopen(url, timeout=30) as response:
                metadata = json.loads(response.read(16 * 1024 * 1024))
            self.assertEqual(metadata["sha"], revision)
            names = {item["rfilename"] for item in metadata["siblings"]}
            self.assertTrue({"config.json", "tokenizer_config.json", "model.safetensors.index.json"} <= names)
            self.assertEqual(len([name for name in names if re.fullmatch(r"model-\d{5}-of-00041\.safetensors", name)]), 41)


if __name__ == "__main__":
    unittest.main()
