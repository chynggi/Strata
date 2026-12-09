"""`strata launch --kv-ssd`: opt-in flags, and nothing in the engine command without them."""
from __future__ import annotations

import argparse
import unittest

from strata_cli.launch import cmd as launch_cmd, settings as S
from strata_cli.launch.runner import LaunchError, derive_config

BASE = {"exe": "component:strata-engine", "args": ["--native", "m.gguf", "--max-context", "32768", "--kv", "int8"], "backend": "cuda"}
KV_SSD_FLAGS = ("--kv-ssd", "--kv-ram-mib", "--kv-ssd-dir")


def parse(*argv: str) -> argparse.Namespace:
    top = argparse.ArgumentParser()
    launch_cmd.add_parsers(top.add_subparsers(dest="command"))
    return top.parse_args(["launch", *argv])


def derive(s: S.LaunchSettings, base: dict = BASE) -> dict:
    return derive_config(base, s, bool_flags=frozenset())


class TestKvSsdCli(unittest.TestCase):
    def test_kv_ssd_flags_parsed(self):
        ns = parse("--kv", "int8", "--kv-ssd", "--kv-ram-mib", "1024", "--kv-ssd-dir", "/tmp/kv")
        self.assertTrue(ns.kv_ssd)
        self.assertEqual(ns.kv_ram_mib, 1024)
        self.assertEqual(ns.kv_ssd_dir, "/tmp/kv")

    def test_kv_ssd_defaults_off(self):
        ns = parse()
        self.assertFalse(ns.kv_ssd)
        self.assertIsNone(ns.kv_ram_mib)
        self.assertIsNone(ns.kv_ssd_dir)
        s, _ = launch_cmd.settings_from_args(ns)
        self.assertFalse(s.kv_ssd)

    def test_default_launch_has_none_of_the_flags(self):
        args = derive(S.LaunchSettings())["args"]
        self.assertFalse([f for f in KV_SSD_FLAGS if f in args])
        self.assertNotIn("--kv-ssd", S.flags_text(S.LaunchSettings()))

    def test_without_kv_ssd_the_other_two_are_ignored(self):
        args = derive(S.LaunchSettings(kv_ram_mib=512, kv_ssd_dir="/tmp/kv"))["args"]
        self.assertFalse([f for f in KV_SSD_FLAGS if f in args])

    def test_kv_ssd_goes_to_the_engine(self):
        args = derive(S.LaunchSettings(kv_ssd=True, kv_ram_mib=1024, kv_ssd_dir="/tmp/kv"))["args"]
        self.assertIn("--kv-ssd", args)
        self.assertEqual(args[args.index("--kv-ram-mib") + 1], "1024")
        self.assertEqual(args[args.index("--kv-ssd-dir") + 1], "/tmp/kv")
        self.assertEqual(args[args.index("--kv") + 1], "int8")
        bare = derive(S.LaunchSettings(kv_ssd=True))["args"]
        self.assertIn("--kv-ssd", bare)
        self.assertNotIn("--kv-ram-mib", bare)
        self.assertNotIn("--kv-ssd-dir", bare)

    def test_non_int8_is_refused_in_plain_words(self):
        with self.assertRaises(ValueError) as cm:
            launch_cmd.settings_from_args(parse("--kv", "q4_0", "--kv-ssd"))
        self.assertIn("--kv int8", str(cm.exception))
        with self.assertRaises(LaunchError) as cm2:
            derive(S.LaunchSettings(kv_ssd=True, kv="fp16"))
        self.assertIn("--kv int8", str(cm2.exception))

    def test_small_ram_cache_is_refused(self):
        with self.assertRaises(LaunchError) as cm:
            derive(S.LaunchSettings(kv_ssd=True, kv_ram_mib=32))
        self.assertIn("at least 64", str(cm.exception))
        self.assertIn("--kv-ram-mib", derive(S.LaunchSettings(kv_ssd=True, kv_ram_mib=64))["args"])

    def test_other_engines_are_refused(self):
        for exe in ("component:strata-hy4", "C:/engines/strata-inkling.exe", "component:strata-poly"):
            with self.assertRaises(LaunchError, msg=exe):
                derive(S.LaunchSettings(kv_ssd=True), {**BASE, "exe": exe})
        for exe in ("C:\\engines\\strata.exe", "/opt/strata", "component:strata-q4-lite"):
            self.assertIn("--kv-ssd", derive(S.LaunchSettings(kv_ssd=True), {**BASE, "exe": exe})["args"], exe)


if __name__ == "__main__":
    unittest.main()
