"""Step 3B unit tests for diagnostics baseline diffing, HTML script checking, and media/vision tools."""

import asyncio
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from advanced_analysis.safety import AuditStore
from advanced_analysis.tools import (
    Diagnostic,
    EnvProbe,
    ReadTracker,
    diagnostics,
    diff_diagnostics,
    extract_contact_sheet,
    line_edit,
    media_probe,
    read_file,
    write_file,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestDiagnosticsAndHtmlScriptCheck(unittest.TestCase):
    def test_real_example_html_passes_inline_script_check(self) -> None:
        res = asyncio.run(diagnostics(REPO_ROOT, "examples/neutron_capture_microdosimetry.html"))
        self.assertTrue(res.ok, res.data)
        self.assertTrue(res.retry_safe)
        self.assertEqual(res.data["total_diagnostics"], 0)

    @unittest.skipUnless(shutil.which("node"), "node required for JS inline script check")
    def test_broken_module_script_offset_and_non_js_ignored(self) -> None:
        html = (
            "<!DOCTYPE html>\n"
            "<html>\n"
            "<head>\n"
            '  <script type="application/json">{ not valid js: [1, 2 }</script>\n'
            '  <script type="importmap">{"imports": {"a": "/a.js"}}</script>\n'
            '  <script type="x-shader/x-vertex">void main() { gl_Position = vec4(0.0); }</script>\n'
            '  <script src="external_broken.js">ignored()</script>\n'
            "</head>\n"
            "<body>\n"
            '  <script type="module">\n'
            "    import { x } from './x.js';\n"
            "    const broken = ;\n"
            "  </script>\n"
            "</body>\n"
            "</html>\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "page.html").write_text(html, encoding="utf-8")
            res = asyncio.run(diagnostics(root, "page.html"))
            self.assertFalse(res.ok)
            self.assertTrue(res.retry_safe)
            diags = res.data["diagnostics"]
            self.assertEqual(len(diags), 1)
            self.assertEqual(diags[0]["file"], "page.html")
            self.assertEqual(diags[0]["tool"], "node")
            self.assertEqual(diags[0]["line"], 12)  # Exact HTML line of `const broken = ;`

    def test_diagnostic_diff_shift_move_and_counter_duplicates(self) -> None:
        base = [
            Diagnostic(file="a.py", line=5, col=2, code="E1", tool="ast", severity="error", message="SyntaxError at line 5, col 2"),
            Diagnostic(file="a.py", line=20, col=0, code="E2", tool="ruff", severity="error", message="Unused import foo"),
            Diagnostic(file="a.py", line=30, col=0, code="E2", tool="ruff", severity="error", message="Unused import foo"),
        ]
        # Shift first error down 3 lines and indent 4 spaces; resolve 1 duplicate of E2; keep 1 E2 at same loc
        curr = [
            Diagnostic(file="a.py", line=8, col=6, code="E1", tool="ast", severity="error", message="SyntaxError at line 8, col 6"),
            Diagnostic(file="a.py", line=20, col=0, code="E2", tool="ruff", severity="error", message="Unused import foo"),
        ]
        diff = diff_diagnostics(base, curr)
        self.assertEqual(diff["new_errors"], [])
        self.assertEqual(len(diff["resolved_errors"]), 1)
        self.assertEqual(len(diff["persisting"]), 2)
        moved_flags = {p["diagnostic"]["code"]: p["moved"] for p in diff["persisting"]}
        self.assertTrue(moved_flags["E1"])
        self.assertFalse(moved_flags["E2"])

        # Pure shift test: same error shifted 3 lines + 4 cols -> zero new/resolved, moved=True
        pure_diff = diff_diagnostics([base[0]], [curr[0]])
        self.assertEqual(pure_diff["new_errors"], [])
        self.assertEqual(pure_diff["resolved_errors"], [])
        self.assertEqual(len(pure_diff["persisting"]), 1)
        self.assertTrue(pure_diff["persisting"][0]["moved"])

    def test_auto_baseline_lifecycle_on_fs_edit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tracker = ReadTracker()
            audit = AuditStore(root)

            # Seed file with 1 valid line and 1 clean edit, then introduce a syntax error via line_edit
            w1 = asyncio.run(write_file(root, "mod.py", "x = 1\ny = 2\n", tracker=tracker, audit=audit))
            self.assertTrue(w1.ok)
            r1 = asyncio.run(read_file(root, "mod.py", tracker=tracker))
            ed = asyncio.run(line_edit(
                root, "mod.py",
                [{"start_line": 2, "end_line": 2, "target_block": "y = 2", "replacement": "y = ("}],
                expected_hash=r1.data["content_hash"], tracker=tracker, audit=audit,
            ))
            self.assertTrue(ed.ok)
            diag_res = asyncio.run(diagnostics(root, "mod.py", baseline_id=ed.tx_id))
            self.assertFalse(diag_res.ok)
            diff = diag_res.data["diff"]
            self.assertEqual(len(diff["new_errors"]), 1)
            self.assertEqual(diff["resolved_errors"], [])
            self.assertEqual(diff["persisting"], [])


class TestVisionMediaTools(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe required")
    def test_audio_only_no_video_stream_and_video_contact_sheet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio_path = root / "tone.wav"
            video_path = root / "clip.mp4"

            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=f=440:d=1.5", str(audio_path)],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:d=2",
                    "-f", "lavfi", "-i", "sine=f=440:d=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video_path),
                ],
                check=True,
            )

            # Audio-only media_probe + NO_VIDEO_STREAM rejection on extract_contact_sheet
            a_probe = asyncio.run(media_probe(root, "tone.wav", audio_metrics=True, scan_seconds=120.0))
            self.assertTrue(a_probe.ok)
            self.assertTrue(a_probe.retry_safe)
            self.assertFalse(a_probe.data["has_video"])
            self.assertTrue(a_probe.data["has_audio"])
            self.assertEqual(a_probe.data["scan_coverage"], "full")
            self.assertIn("integrated_lufs", a_probe.data["audio_metrics"])

            no_vid = asyncio.run(extract_contact_sheet(root, "tone.wav"))
            self.assertFalse(no_vid.ok)
            self.assertIn("NO_VIDEO_STREAM", no_vid.error)

            # Partial scan_coverage + real contact sheets with free_vram_mb=None
            v_probe_partial = asyncio.run(media_probe(root, "clip.mp4", audio_metrics=True, scan_seconds=1.0))
            self.assertTrue(v_probe_partial.ok)
            self.assertTrue(v_probe_partial.data["has_video"])
            self.assertEqual(v_probe_partial.data["scan_coverage"], "partial")

            sheet_desktop = asyncio.run(extract_contact_sheet(
                root, "clip.mp4", mode="uniform", num_frames=4, profile="flagship", free_vram_mb=None,
            ))
            self.assertTrue(sheet_desktop.ok, sheet_desktop.error)
            self.assertTrue(sheet_desktop.retry_safe)
            self.assertEqual(sheet_desktop.data["max_edge_px"], 768)
            self.assertTrue((root / sheet_desktop.data["sheet_path"]).is_file())

            sheet_android = asyncio.run(extract_contact_sheet(
                root, "clip.mp4", mode="uniform", num_frames=4, profile="edge_android", free_vram_mb=None,
            ))
            self.assertTrue(sheet_android.ok, sheet_android.error)
            self.assertEqual(sheet_android.data["max_edge_px"], 512)
            self.assertEqual(sheet_android.data["frames_tiled"], 2)

    def test_silencedetect_exact_argv_and_env_probe_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "fake.mp4").write_bytes(b"00")
            calls = []

            async def fake_exec(argv, cwd, timeout_s):
                calls.append(list(argv))
                if argv[0] == "ffprobe":
                    return 0, json.dumps({
                        "format": {"duration": "10.0", "size": "100"},
                        "streams": [{"codec_type": "audio", "codec_name": "aac"}],
                    }), "", False
                return 0, "", "[silencedetect @ 0x0] silence_start: 1.0\nsilence_end: 2.0 | silence_duration: 1.0\nI: -20.0 LUFS\nPeak: -1.0 dBFS\n", False

            with patch("shutil.which", return_value="/usr/bin/fake"), \
                 patch("advanced_analysis.tools.vision_tool._run_media_exec", side_effect=fake_exec):
                res = asyncio.run(media_probe(root, "fake.mp4", audio_metrics=True, scan_seconds=120.0))

            self.assertTrue(res.ok)
            self.assertEqual(res.data["scan_coverage"], "full")
            self.assertIn("silencedetect=noise=-35dB:d=0.5,ebur128=peak=true", calls[1])

            # EnvProbe.static(refresh=True) updates vision_enabled when Jan comes online mid-session
            probe = EnvProbe(root, llm_base_url="http://127.0.0.1:1337/v1", vision_enabled=False)
            with patch("urllib.request.urlopen", side_effect=OSError("offline")):
                s1 = probe.static()
            self.assertFalse(s1["llm_server"]["vision_enabled"])

            fake_resp = MagicMock()
            fake_resp.read.return_value = json.dumps({"data": [{"id": "Qwen3.5-9B"}]}).encode("utf-8")
            fake_resp.__enter__.return_value = fake_resp
            with patch("urllib.request.urlopen", return_value=fake_resp):
                s2 = probe.static(refresh=True)
            self.assertTrue(s2["llm_server"]["online"])
            self.assertTrue(s2["llm_server"]["vision_enabled"])


if __name__ == "__main__":
    unittest.main()
