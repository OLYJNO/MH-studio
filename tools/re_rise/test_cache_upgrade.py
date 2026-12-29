"""Exercise upgrades without game assets or a configured installation."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prep_ch90
from wilds_layout import ch90_inputs, missing_ch90_inputs


class CacheUpgradeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.stm = self.root / "natives" / "STM"
        self.inputs = ch90_inputs("164", self.stm, self.root, "5000", "ch91")
        self.inputs["mdf"].parent.mkdir()
        self.inputs["mdf"].write_text("[]", encoding="utf8")
        self.old = self.root / "模型" / "wilds" / "ch91_164_5000_textures"
        self.old.mkdir(parents=True)
        (self.old / "one.png").write_bytes(b"one")
        (self.old / "two.png").write_bytes(b"two")
        self.new = self.inputs["textures"]

    def prepare(self):
        return prep_ch90.prepare("164", self.stm, self.root, "5000",
                                 char_cls="ch91", log=lambda _: None)

    def test_retry_after_interruption(self):
        def interrupt(src, dst, **kwargs):
            dst.mkdir()
            shutil.copy2(src / "one.png", dst / "one.png")
            raise OSError("copy interrupted")

        with patch.object(shutil, "copytree", interrupt):
            self.assertFalse(self.prepare()["ok"])
        self.assertFalse(self.new.exists())
        self.assertTrue(self.prepare()["ok"])
        for name in ("one.png", "two.png"):
            self.assertEqual((self.new / name).read_bytes(), (self.old / name).read_bytes())

    def test_empty_cache_and_newer_files(self):
        self.new.mkdir(parents=True)
        self.assertIn("贴图目录", missing_ch90_inputs(self.inputs))
        self.assertTrue(self.prepare()["ok"])
        (self.new / "one.png").write_bytes(b"new")
        self.assertTrue(self.prepare()["ok"])
        self.assertEqual((self.new / "one.png").read_bytes(), b"new")
        self.assertEqual((self.old / "one.png").read_bytes(), b"one")

    def test_repair_only_missing_or_truncated_outputs(self):
        import convert_textures as ct
        from PIL import Image
        from types import SimpleNamespace

        self.new.mkdir(parents=True)
        source = self.inputs["art"].parent / "textures"
        source.mkdir(parents=True)
        (source / "PartsBreak").mkdir()
        for name in ("base", "new", "PartsBreak/base"):
            (source / (name + ".tex.1")).touch()
        original = self.new / "base.png"
        Image.new("RGBA", (2, 2)).save(original)
        stamp = original.stat().st_mtime_ns
        short = self.new / "new.png"
        short.write_bytes(original.read_bytes()[:24])
        self.assertIn("贴图不完整", missing_ch90_inputs(self.inputs, self.stm))

        def tool(cmd, **kwargs):
            if cmd[0] == "chop":
                src = next(Path(cmd[1]).glob("*.tex.*"))
                (src.parent / (src.name.split(".tex.")[0] + ".dds")).touch()
            else:
                dst = Path(cmd[cmd.index("-o") + 1]) / Path(cmd[-1]).with_suffix(".png").name
                Image.new("RGBA", (2, 2)).save(dst)
            return SimpleNamespace(returncode=0)

        with patch.object(ct, "CHOPPER", "chop"), patch.object(ct, "TEXCONV", "tex"), \
                patch.object(ct.subprocess, "run", side_effect=tool) as calls:
            result = self.prepare()
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["textureStats"]["skipped"], 1)
            self.assertEqual(calls.call_count, 4)
            self.assertTrue(self.prepare()["ok"])
            self.assertEqual(calls.call_count, 4)
        self.assertEqual(original.stat().st_mtime_ns, stamp)
        self.assertEqual(short.read_bytes(), original.read_bytes())
        self.assertTrue((self.new / "PartsBreak/base.png").is_file())

    def test_partial_failure_stops_batch_and_preserves_cache(self):
        import convert_batch
        import convert_textures as ct
        from PIL import Image
        from types import SimpleNamespace

        self.new.mkdir(parents=True)
        Image.new("RGB", (2, 2)).save(self.new / "base.png")
        for key in ("art", "stream"):
            self.inputs[key].parent.mkdir(parents=True, exist_ok=True)
            self.inputs[key].touch()
        source = self.inputs["art"].parent / "textures"
        source.mkdir()
        for name in ("base", "other"):
            (source / (name + ".tex.1")).touch()
        with patch.object(ct, "available", return_value=True), \
                patch.object(ct.subprocess, "run", return_value=SimpleNamespace(returncode=1)), \
                patch.object(convert_batch, "staging_dir") as stage:
            report = self.prepare()
            self.assertFalse(report["ok"])
            self.assertEqual(report["textureStats"]["failed"], ["other.png"])
            self.assertIsNone(convert_batch.convert("164", data_root=self.stm, workspace=self.root,
                                                    subdir="5000", char_cls="ch91"))
            stage.assert_not_called()
        self.assertTrue((self.new / "base.png").exists())

    def test_available_shared_textures_and_larger_stream(self):
        from wilds_layout import texture_plan
        for key in ("art", "stream"):
            folder = self.inputs[key].parent / "textures"
            folder.mkdir(parents=True)
            (folder / "skin.tex.1").write_bytes(key.encode())
        shared = self.stm / "shared.tex.241106027"
        shared.touch()
        rows = [{"tex": [{"path": "shared.tex"}, {"path": "unpacked_later.tex"}]}]
        plan = texture_plan(self.inputs, self.stm, rows)
        self.assertEqual(plan, {Path("skin.png"): folder / "skin.tex.1", Path("shared.png"): shared})
