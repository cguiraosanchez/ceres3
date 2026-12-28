import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class DirectImportTests(unittest.TestCase):
    def test_direct_script_uses_utilities_from_its_own_checkout(self):
        root = Path(__file__).resolve().parents[1]
        for instrument in ("baches", "whapos"):
            with self.subTest(instrument=instrument):
                self._check_direct_import(root, instrument)

    def _check_direct_import(self, root, instrument):
        script = root / "instruments" / f"{instrument}AIpipe.py"
        with tempfile.TemporaryDirectory() as directory:
            fake_root = Path(directory)
            fake_package = fake_root / "ceres3"
            fake_instruments = fake_package / "instruments"
            fake_instruments.mkdir(parents=True)
            (fake_package / "__init__.py").write_text(
                f"__path__.append({str(root)!r})\n", encoding="utf-8"
            )
            (fake_instruments / "__init__.py").write_text(
                f"__path__.append({str(root / 'instruments')!r})\n", encoding="utf-8"
            )
            (fake_instruments / f"{instrument}AIutils.py").write_text(
                "# Outdated installed utility module\n", encoding="utf-8"
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = str(fake_root)
            env["OPENBLAS_NUM_THREADS"] = "1"
            code = (
                "import runpy, sys; "
                "ns = runpy.run_path(sys.argv[1]); "
                f"u = ns['{instrument}AIutils']; "
                "print('UTILITY_PATH=' + u.__file__); "
                "print('HAS_HELPER=' + str(hasattr(u, 'Initial_Wav_Calibration')))"
            )
            result = subprocess.run(
                [sys.executable, "-c", code, str(script)], cwd=script.parent,
                env=env, text=True, capture_output=True, timeout=120, check=True,
            )
        self.assertIn(f"UTILITY_PATH={root / 'instruments' / f'{instrument}AIutils.py'}",
                      result.stdout)
        self.assertIn("HAS_HELPER=True", result.stdout)


if __name__ == "__main__":
    unittest.main()
