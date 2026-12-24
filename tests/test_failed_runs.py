"""A failed run must not replace a saved predictions file. No Ollama or Anthropic call is made here."""
import asyncio
import functools
import json
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
import pandas as pd

import run_eval
import run_eval_claude

OLD = "the published file\n"
N = 5
OllamaHandler = Callable[[httpx.Request], httpx.Response]


def ok_reply() -> httpx.Response:
    return httpx.Response(200, json={"message": {"content": '{"label": "neutral"}'}, "eval_count": 7,
                                     "eval_duration": 1000})


class TempResults(unittest.TestCase):
    """Points both runners at a temporary sample and results folder."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.sample = self.dir / "sample.csv"
        pd.DataFrame({"id": range(N), "text": [f"Sentence {i} ." for i in range(N)], "label": "neutral"}).to_csv(
            self.sample, index=False)

    def patch(self, target: object, name: str, value: object) -> None:
        p = mock.patch.object(target, name, value)
        p.start()
        self.addCleanup(p.stop)


class OllamaRun(TempResults):
    def run_with(self, handler: OllamaHandler) -> Path:
        self.patch(run_eval, "OUT_DIR", self.dir)
        self.patch(run_eval, "SAMPLE", self.sample)
        self.patch(run_eval.sys, "argv", ["run_eval.py", "fake:1b"])
        self.patch(httpx, "AsyncClient", functools.partial(httpx.AsyncClient, transport=httpx.MockTransport(handler)))
        self.path = self.dir / "preds_fake_1b.csv"
        self.path.write_text(OLD, encoding="utf-8")
        asyncio.run(run_eval.main())
        return self.path

    def test_good_run_replaces_the_file(self) -> None:
        out = pd.read_csv(self.run_with(lambda request: ok_reply()))
        self.assertEqual(list(out["pred"]), ["neutral"] * N)
        self.assertEqual(list(self.dir.glob("*.tmp")), [])

    def test_failed_warm_up_stops_after_one_request(self) -> None:
        calls: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(404, json={"error": "model not found"})

        with self.assertRaises(SystemExit) as stop:
            self.run_with(handler)
        self.assertIn("warm-up failed", str(stop.exception.code))
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.path.read_text(encoding="utf-8"), OLD)

    def test_server_not_running(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        with self.assertRaises(SystemExit) as stop:
            self.run_with(handler)
        self.assertIn("connection refused", str(stop.exception.code))
        self.assertEqual(self.path.read_text(encoding="utf-8"), OLD)

    def test_one_error_row_keeps_the_old_file(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            text = json.loads(request.content)["messages"][1]["content"]
            return httpx.Response(500) if text == "Sentence 3 ." else ok_reply()

        with self.assertRaises(SystemExit) as stop:
            self.run_with(handler)
        self.assertIn(f"1 of {N} requests failed", str(stop.exception.code))
        self.assertEqual(self.path.read_text(encoding="utf-8"), OLD)
        self.assertEqual(len(pd.read_csv(self.dir / "preds_fake_1b.csv.tmp")), N)

    def test_invalid_label_is_a_wrong_answer_not_an_error(self) -> None:
        reply = httpx.Response(200, json={"message": {"content": "not json"}})
        out = pd.read_csv(self.run_with(lambda request: reply))
        self.assertEqual(int(out["pred"].isna().sum()), N)


class ClaudeRun(TempResults):
    def run_with(self, results: list[SimpleNamespace]) -> None:
        batches = SimpleNamespace(
            create=lambda requests: SimpleNamespace(id="batch_test", processing_status="ended"),
            results=lambda batch_id: iter(results),
        )
        client = SimpleNamespace(messages=SimpleNamespace(batches=batches))
        self.patch(run_eval_claude, "OUT_DIR", self.dir)
        self.patch(run_eval_claude, "SAMPLE", self.sample)
        self.patch(run_eval_claude, "load_dotenv", lambda path: False)
        self.patch(run_eval_claude.anthropic, "Anthropic", lambda: client)
        self.patch(run_eval_claude.sys, "argv", ["run_eval_claude.py"])
        env = mock.patch.dict(run_eval_claude.os.environ, {"ANTHROPIC_API_KEY": "stub"})
        env.start()
        self.addCleanup(env.stop)
        self.path = self.dir / f"preds_{run_eval_claude.MODEL}.csv"
        self.path.write_text(OLD, encoding="utf-8")
        run_eval_claude.main()

    @staticmethod
    def succeeded(item: int) -> SimpleNamespace:
        message = SimpleNamespace(content=[SimpleNamespace(type="text", text='{"label": "neutral"}')],
                                  stop_reason="end_turn", usage=SimpleNamespace(input_tokens=300, output_tokens=11))
        return SimpleNamespace(custom_id=f"item-{item}", result=SimpleNamespace(type="succeeded", message=message))

    def test_good_batch_replaces_the_file(self) -> None:
        self.run_with([self.succeeded(i) for i in range(N)])
        self.assertEqual(list(pd.read_csv(self.path)["pred"]), ["neutral"] * N)

    def test_errored_and_missing_items_keep_the_old_file(self) -> None:
        errored = SimpleNamespace(custom_id="item-1", result=SimpleNamespace(type="errored"))
        with self.assertRaises(SystemExit) as stop:
            self.run_with([self.succeeded(0), errored, self.succeeded(2), self.succeeded(3)])
        self.assertIn(f"2 of {N} requests failed", str(stop.exception.code))
        self.assertEqual(self.path.read_text(encoding="utf-8"), OLD)


if __name__ == "__main__":
    unittest.main()
