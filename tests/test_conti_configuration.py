"""Local configuration setup must preserve personal experiments across updates."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from robots.conti import settings


_TEMPLATE = b'''# Example experiment\r
Settings = {"seed": 42, "kwargs": {"depth": 3}}\r
def get_config():\r
    return Settings.copy()\r
'''


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.template = self.root / "config_template.py"
        self.template.write_bytes(_TEMPLATE)
        self.local = self.root / "config.py"
        self.baseline = self.root / "config_baseline.py"
        self.baseline.write_bytes(_TEMPLATE.replace(b"42", b"77"))
        self.enterContext(patch.object(settings, "_DIR", self.root))

    def test_reward_summary_uses_local_values_and_preserves_the_file(self):
        from robots.conti import config_template

        source = Path(config_template.__file__).read_bytes()
        self.template.write_bytes(source)
        self.local.write_bytes(source + b'\nSettings["crash_reward"] = 123.5\n')
        original = self.local.read_bytes()
        module = self.root / "settings.py"
        module.write_bytes(Path(settings.__file__).read_bytes())
        with patch.object(sys, "argv", ["settings.py", "--rewards"]), redirect_stdout(StringIO()) as output:
            runpy.run_path(str(module), run_name="__main__")
        self.assertRegex(output.getvalue(), r"crash_reward\s+123\.5\s+floor_crash_reward")
        self.assertEqual(self.local.read_bytes(), original)

    def test_import_has_no_side_effect_and_first_use_copies_verbatim(self):
        module = self.root / "settings.py"
        module.write_bytes(Path(settings.__file__).read_bytes())
        namespace = runpy.run_path(str(module))
        self.assertFalse(self.local.exists())
        config = namespace["get_config"]()
        self.assertEqual(config["seed"], 42)
        self.assertEqual(self.local.read_bytes(), _TEMPLATE)
        self.assertEqual(runpy.run_path(str(self.baseline))["Settings"]["seed"], 77)
        config["kwargs"]["depth"] = 0
        self.assertEqual(settings.get_config()["kwargs"]["depth"], 3)

    def test_keeps_existing_local_file_and_reloads_edits(self):
        for value in (11, 99):
            source = _TEMPLATE.replace(b"42", str(value).encode())
            self.local.write_bytes(source)
            self.assertEqual(settings.get_config()["seed"], value)
            self.assertEqual(self.local.read_bytes(), source)
        self.assertEqual(self.template.read_bytes(), _TEMPLATE)

    def test_new_template_reports_missing_keys_without_merging(self):
        self.local.write_bytes(_TEMPLATE)
        self.template.write_bytes(_TEMPLATE.replace(b'"depth": 3', b'"depth": 3, "width": 4')
                                   .replace(b'"seed": 42', b'"seed": 42, "torque": 1'))
        with self.assertRaisesRegex(ValueError, r"torque.*kwargs\.width.*config_template.py"):
            settings.get_config()
        self.assertEqual(self.local.read_bytes(), _TEMPLATE)

    def test_incomplete_local_file_never_gets_replaced(self):
        for source in (b"", b"def get_config(): return None"):
            with self.subTest(source=source):
                self.local.write_bytes(source)
                with self.assertRaisesRegex(ValueError, "get_config"):
                    settings.get_config()
                self.assertEqual(self.local.read_bytes(), source)

    def test_parallel_initialization_has_one_complete_winner(self):
        sources = [self.root / f"source_{i}.py" for i in range(8)]
        for i, source in enumerate(sources):
            source.write_bytes(_TEMPLATE.replace(b"42", str(i).encode()))

        def copy_and_read(template):
            settings._initialize(template, self.local)
            return self.local.read_bytes()

        with ThreadPoolExecutor(max_workers=8) as pool:
            copies = list(pool.map(copy_and_read, sources))
            configs = list(pool.map(lambda _: settings.get_config(), sources))
        self.assertEqual(len(set(copies)), 1)
        self.assertIn(copies[0], [source.read_bytes() for source in sources])
        self.assertEqual({config["seed"] for config in configs}, {runpy.run_path(str(self.local))["Settings"]["seed"]})
        self.assertEqual(set(self.root.iterdir()), {*sources, self.template, self.baseline, self.local})


if __name__ == "__main__":
    unittest.main()
