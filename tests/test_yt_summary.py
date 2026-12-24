"""Run with: python -m unittest discover tests"""
import http.client
import io
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

os.environ["YT_SUMMARY_LANG"] = "en"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import transcribe  # noqa: E402
import yt_summary as y  # noqa: E402


class FakeLLM(y.Server):
    def __init__(self, reply):
        self.base, self.kind, self.model, self.guessed, self.reply = "", "openai", "m", False, reply
        self.set_ctx(4096)

    def ask(self, prompt, max_output=None):
        return self.reply(prompt, max_output)


LONG = {"lines": ["[00:00] " + "word " * 60] * 200, "title": "t", "channel": "c", "length": "1"}


class Tests(unittest.TestCase):
    def test_redirect_link_is_unwrapped(self):
        url = "https://www.google.com/url?url=https%3A%2F%2Fyoutu.be%2Fabc&usg=z"
        self.assertEqual(y.clean_url(url), "https://youtu.be/abc")

    def test_rerun_link_has_no_ampersand(self):
        for url in ("https://www.youtube.com/watch?list=x&v=jNQXAC9IVRw&t=5s", "https://youtu.be/jNQXAC9IVRw?si=a&t=1"):
            self.assertEqual(y.short_url(url), "https://youtu.be/jNQXAC9IVRw")

    def test_model_list_drops_cloud_embedding_and_shell_syntax(self):
        tags = [{"name": "qwen3.5:9b"}, {"name": "model (1)"}, {"name": "big:cloud"},
                {"name": "r", "remote_host": "h"}, {"name": "bge-m3"}, {"name": "x$(calc)"}, {"name": 'a"b'}]
        replies = {"/api/version": {"version": "1"}, "/api/tags": {"models": tags}}
        with mock.patch.object(y, "probe", lambda url: replies.get(url.removeprefix("b"))):
            self.assertEqual([c[2] for c in y.list_models("b")], ["qwen3.5:9b", "model (1)"])

    def test_zero_context_means_unknown(self):
        props = {"default_generation_settings": {"n_ctx": 0}}
        with mock.patch.object(y, "probe", lambda url: props if url.endswith("/props") else None):
            self.assertIsNone(y.context_size("b", "openai", "m"))

    def test_rejected_field_is_dropped_alone(self):
        sent = []

        def request(url, body=None, timeout=900):
            sent.append(set(body))
            if "effort" in body:
                raise urllib.error.HTTPError(url, 400, "no", {}, io.BytesIO(b""))
            return {}

        with mock.patch.object(y, "request", request):
            FakeLLM(None).post("/p", {"kwargs": 1, "effort": 2}, ("kwargs", "effort"))
        self.assertEqual(sent[-1], {"kwargs"})

    def test_long_video_is_condensed_and_cut_notes_are_flagged(self):
        llm = FakeLLM(lambda prompt, limit: "- note " * 20)
        self.assertNotIn(y.tr("cut_notes"), y.summarize(llm, LONG))
        llm = FakeLLM(lambda prompt, limit: "- n\n" + (y.tr("truncated") if limit else ""))
        self.assertTrue(y.summarize(llm, LONG).endswith(y.tr("cut_notes")))
        with self.assertRaises(RuntimeError):  # notes that never get shorter must not loop
            y.summarize(FakeLLM(lambda prompt, limit: "x" * 4000), LONG)

    def test_one_failing_video_does_not_stop_the_others(self):
        seen = []

        def fetch(url, out, *rest):
            seen.append(url)
            if url == "bad":
                raise RuntimeError("boom")
            return {"work": Path(out), "url": url}

        with tempfile.TemporaryDirectory() as out, mock.patch.object(y, "fetch", fetch), \
                mock.patch.object(sys, "argv", ["yt", "bad", "good", "--out", out]), \
                mock.patch.object(sys, "stdout", io.TextIOWrapper(io.BytesIO())), \
                mock.patch.object(sys, "stderr", io.TextIOWrapper(io.BytesIO())):
            with self.assertRaises(SystemExit) as stop:
                y.main()
        self.assertEqual((seen, stop.exception.code), (["bad", "good"], 1))

    def test_failing_summary_keeps_the_other_summaries(self):
        class Server:
            base, model, ctx, max_input = "http://127.0.0.1:1", "m", 8192, 5000

            def __init__(self, *args): pass
            def reload_ctx(self): pass
            def tokens(self, text): return 1
            def ask(self, prompt): raise RuntimeError("combined failed")

        def summarize(llm, v):
            if v["title"] == "b":
                raise RuntimeError("boom")
            return "body"

        with tempfile.TemporaryDirectory() as out:
            def fetch(url, root, *rest):
                (root / url).mkdir()
                return {"url": url, "work": root / url, "title": url, "channel": "c",
                        "length": "1", "source": "s", "lines": []}

            with mock.patch.object(y, "choose_server", lambda *a: ()), mock.patch.object(y, "Server", Server), \
                    mock.patch.object(y, "fetch", fetch), mock.patch.object(y, "summarize", summarize), \
                    mock.patch.object(sys, "argv", ["yt", "a", "b", "c", "--out", out, "--summary-model", "local"]), \
                    mock.patch.object(sys, "stdout", io.TextIOWrapper(io.BytesIO())), \
                    mock.patch.object(sys, "stderr", io.TextIOWrapper(io.BytesIO())):
                with self.assertRaises(SystemExit) as stop:
                    y.main()
            done = sorted(p.parent.name for p in Path(out).glob("*/summary.md"))
        self.assertEqual((done, stop.exception.code), (["a", "c"], 1))

    def test_gpu_is_asked_only_with_several(self):
        env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(sys, "stdin", None), \
                mock.patch.object(sys, "stdout", io.StringIO()), mock.patch.object(sys, "stderr", io.StringIO()):
            with mock.patch.object(transcribe, "list_gpus", lambda: [("0", "a")]):
                self.assertIsNone(transcribe.choose_gpu(None))
            with mock.patch.object(transcribe, "list_gpus", lambda: [("0", "a"), ("1", "b")]):
                self.assertEqual(transcribe.choose_gpu("1"), "1")
                with self.assertRaises(SystemExit) as stop:
                    transcribe.choose_gpu(None)
        self.assertEqual(stop.exception.code, transcribe.ASK_GPU)

    def test_broken_http_reply_is_not_a_crash(self):
        def request(*args, **kwargs):
            raise http.client.BadStatusLine("x")

        with mock.patch.object(y, "request", request):
            self.assertIsNone(y.context_size("b", "ollama", "m"))
            self.assertFalse(y.has_vision("b", "ollama", "m"))
            with self.assertRaises(RuntimeError):
                FakeLLM(None).post("/p", {}, ())

    def test_small_context_ends_with_a_message(self):
        def main():
            FakeLLM(None).set_ctx(2048)

        with mock.patch.object(y, "main", main), self.assertRaises(SystemExit) as stop:
            y.run()
        self.assertEqual(stop.exception.code, y.tr("small_ctx", ctx=2048))

    def test_failed_pick_removes_new_captures(self):
        with tempfile.TemporaryDirectory() as out:
            folder = Path(out)
            old, new = folder / "old.jpg", folder / "new.jpg"
            old.touch()
            new.touch()
            llm = mock.Mock(ask=mock.Mock(side_effect=RuntimeError("boom")))
            with mock.patch.object(y, "take_frames", lambda *a: (folder, [(1, old), (2, new)], {new})), \
                    mock.patch.object(y, "contact_sheet", lambda frames, first, path: path.touch()):
                with self.assertRaises(RuntimeError):
                    y.capture("u", [1, 2], folder, llm)
            self.assertEqual([p.name for p in folder.iterdir()], ["old.jpg"])


if __name__ == "__main__":
    unittest.main()
