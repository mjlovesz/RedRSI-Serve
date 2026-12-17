import unittest

from redrsi_serve.runtime.lifecycle import (
    first_boot_timeout_for,
    reload_timeout_for,
    startup_stall_timeout_for,
)


class FirstBootTimeoutTests(unittest.TestCase):
    def test_ppu_gets_extended_cold_boot_budget(self):
        self.assertEqual(first_boot_timeout_for("ppu"), 3600.0)
        self.assertEqual(first_boot_timeout_for("PPU"), 3600.0)

    def test_other_vendors_keep_legacy_cap(self):
        self.assertEqual(first_boot_timeout_for("nvidia"), 900.0)
        self.assertEqual(first_boot_timeout_for("ascend"), 900.0)
        self.assertEqual(first_boot_timeout_for(""), 900.0)

    def test_env_override_wins(self):
        self.assertEqual(first_boot_timeout_for("ppu", "1800"), 1800.0)
        self.assertEqual(first_boot_timeout_for("nvidia", "2700.5"), 2700.5)

    def test_invalid_env_ignored(self):
        self.assertEqual(first_boot_timeout_for("ppu", "not-a-number"), 3600.0)


class StartupStallTimeoutTests(unittest.TestCase):
    def test_ppu_gets_relaxed_stall_budget(self):
        self.assertEqual(startup_stall_timeout_for("ppu"), 600.0)
        self.assertEqual(startup_stall_timeout_for("PPU"), 600.0)

    def test_other_vendors_keep_legacy_85s(self):
        self.assertEqual(startup_stall_timeout_for("nvidia"), 85.0)
        self.assertEqual(startup_stall_timeout_for("ascend"), 85.0)
        self.assertEqual(startup_stall_timeout_for(""), 85.0)

    def test_env_override_wins(self):
        self.assertEqual(startup_stall_timeout_for("ppu", "900"), 900.0)
        self.assertEqual(startup_stall_timeout_for("ppu", "bad"), 600.0)


class ReloadTimeoutTests(unittest.TestCase):
    def test_ppu_reload_uses_full_first_boot_budget(self):
        # Structural PPU reloads must not be capped to the ~1015s baseline-scaled
        # value; JIT of new kernel shapes can take far longer than the cold baseline.
        self.assertEqual(reload_timeout_for("ppu", 3600.0), 3600.0)
        self.assertEqual(reload_timeout_for("PPU", 3600.0), 3600.0)

    def test_other_vendors_keep_540s_cap(self):
        self.assertEqual(reload_timeout_for("nvidia", 900.0), 540.0)
        self.assertEqual(reload_timeout_for("ascend", 900.0), 540.0)
        self.assertEqual(reload_timeout_for("", 900.0), 540.0)

    def test_env_override_wins(self):
        self.assertEqual(reload_timeout_for("ppu", 3600.0, "1800"), 1800.0)
        self.assertEqual(reload_timeout_for("nvidia", 900.0, "1200"), 1200.0)

    def test_invalid_env_ignored(self):
        self.assertEqual(reload_timeout_for("ppu", 3600.0, "bad"), 3600.0)


if __name__ == "__main__":
    unittest.main()
