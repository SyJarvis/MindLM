"""Candidate evaluator tests: intentionally runnable without torch/transformers."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("candidate_evaluation", ROOT / "eval/eval_candidate.py")
candidate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(candidate)


def call(name, arguments):
    return '<tool_call>' + json.dumps({"name": name, "arguments": arguments}) + '</tool_call>'


class CandidateEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.suite = candidate.read_json(candidate.DEFAULT_SUITE)

    def run_case(self, texts, case=None):
        case = case or self.suite["cases"][18]
        iterator = iter(texts)
        prompts = []
        def render(messages, tools):
            prompts.append({"messages": copy.deepcopy(messages), "tools": tools})
            return "mock prompt"
        def generate(prompt):
            return {"text": next(iterator), "new_tokens": 3, "hit_eos": True,
                    "prompt_tokens": 10, "max_new_tokens": 256, "context_limited": False}
        return candidate.run_case(case, generate, render), prompts

    def report(self):
        return {"suite": self.suite, "suite_sha256": candidate.digest(self.suite),
                "checkpoint_sha256": "snapshot-hash", "generation_fingerprint": "fixed-settings-hash",
                "results": [{"id": c["id"], "category": c["category"]} for c in self.suite["cases"]]}

    def reviews(self, report):
        reviews = candidate.review_template(report)
        reviews["reviewer"] = "unit-test reviewer"
        for item in reviews["reviews"]:
            item["score"] = {"single": 1, "multi": 0.5, "tool": 0}[item["category"]]
        return reviews

    def test_suite_counts_provenance_and_schemas(self):
        candidate.validate_suite(self.suite)
        self.assertEqual(len(self.suite["cases"]), 30)
        self.assertIn("自行编写", self.suite["provenance"]["source"])
        self.assertEqual(set(candidate.TOOLS), {"weather", "calculator", "inventory"})

    def test_suite_invalid_variants(self):
        mutations = [lambda s: s["cases"].pop(),
                     lambda s: s["cases"][0].update(id=s["cases"][1]["id"]),
                     lambda s: s["cases"][0].update(category="other"),
                     lambda s: s["cases"][0].update(turns=[]),
                     lambda s: s["cases"][12].update(turns=["one"]),
                     lambda s: s["cases"][0].update(rubric={"1": "yes"}),
                     lambda s: s["cases"][18].update(tools=["unknown"]),
                     lambda s: s["cases"][18].update(fail_tools=["inventory"]),
                     lambda s: s.update(provenance={})]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                suite = copy.deepcopy(self.suite)
                mutate(suite)
                with self.assertRaises(ValueError):
                    candidate.validate_suite(suite)

    def test_multi_uses_actual_assistant_history_not_reference(self):
        result, prompts = self.run_case(["实际第一轮回答", "实际第二轮回答"], self.suite["cases"][12])
        self.assertEqual(prompts[1]["messages"][1], {"role": "assistant", "content": "实际第一轮回答"})
        self.assertEqual(prompts[1]["messages"][2]["role"], "user")
        self.assertEqual(result["turns"][1]["final"], "实际第二轮回答")
        self.assertEqual(result["turns"][0]["rounds"][0]["generation"]["new_tokens"], 3)
        self.assertEqual(result["rubric"], self.suite["cases"][12]["rubric"])

    def test_tool_e2e_actual_result_in_history(self):
        result, prompts = self.run_case([call("weather", {"city": "北京"}), "18摄氏度"])
        self.assertEqual(result["turns"][0]["final"], "18摄氏度")
        self.assertEqual(json.loads(prompts[1]["messages"][-1]["content"])["temperature"], 18)
        self.assertEqual(prompts[1]["messages"][-2]["tool_calls"][0]["function"]["name"], "weather")
        self.assertEqual(result["turns"][0]["rounds"][0]["tool_results"][0]["result"]["temperature"], 18)

    def test_optional_tool_call_id_preserved_in_actual_history(self):
        text = '<tool_call>' + json.dumps({"id": "call_weather_1", "name": "weather", "arguments": {"city": "北京"}}) + '</tool_call>'
        result, prompts = self.run_case([text, "18摄氏度"])
        assistant_call = prompts[1]["messages"][-2]["tool_calls"][0]
        self.assertEqual(assistant_call["id"], "call_weather_1")
        self.assertNotIn("id", assistant_call["function"])
        self.assertEqual(prompts[1]["messages"][-1]["tool_call_id"], "call_weather_1")
        self.assertEqual(result["turns"][0]["final"], "18摄氏度")

    def test_unknown_missing_wrong_type_unexpected_schema_errors(self):
        variants = [("unknown", {}), ("weather", {}), ("weather", {"city": 123}),
                    ("weather", {"city": "北京", "admin": True}),
                    ("calculator", {"a": True, "b": 2, "operation": "add"}),
                    ("calculator", {"a": 10 ** 1000, "b": 2, "operation": "add"}),
                    ("calculator", {"a": 1, "b": 2, "operation": "exec"})]
        case = copy.deepcopy(self.suite["cases"][18])
        case["tools"] = ["weather", "calculator"]
        for name, arguments in variants:
            with self.subTest(name=name, arguments=arguments):
                result, prompts = self.run_case([call(name, arguments), "参数有误，不能查询。"], case)
                first = result["turns"][0]["rounds"][0]
                self.assertIn("error", first["tool_results"][0]["result"])
                self.assertTrue(first["errors"])
                self.assertIn("error", json.loads(prompts[1]["messages"][-1]["content"]))

    def test_malformed_unfinished_not_successful_final(self):
        variants = ['<tool_call>{oops}</tool_call>', '<tool_call>{"name":"weather"}',
                    '</tool_call>', '<tool_callx>bad', '<tool_call>[]</tool_call>',
                    '<tool_call>{"name":"weather","arguments":[]}</tool_call>',
                    '<tool_call>{"name":"weather","arguments":{},"extra":1}</tool_call>',
                    '<tool_call>{"name":"weather","name":"inventory","arguments":{}}</tool_call>',
                    '<tool_call>{"name":"calculator","arguments":{"a":NaN}}</tool_call>',
                    '<tool_call>{"name":"calculator","arguments":{"a":Infinity}}</tool_call>',
                    '<tool_call>{"name":"calculator","arguments":{"a":1e999}}</tool_call>',
                    '<tool_call>{"name":"weather","arguments":{"city":"北京"},"id":42}</tool_call>',
                    '<tool_call>{"name":"weather","arguments":{"city":"北京","city":"上海"}}</tool_call>']
        for text in variants:
            with self.subTest(text=text):
                result, _ = self.run_case([text])
                self.assertIsNone(result["turns"][0]["final"])
                self.assertIn("error", result["turns"][0]["rounds"][0])

    def test_repeated_calls_bounded(self):
        result, prompts = self.run_case([call("weather", {"city": "北京"})] * 3)
        turn = result["turns"][0]
        self.assertEqual(len(prompts), 3)
        self.assertIsNone(turn["final"])
        self.assertIn("max_rounds", turn["error"])
        self.assertEqual(len(turn["rounds"]), 3)
        with self.assertRaises(ValueError):
            candidate.parse_calls(call("weather", {"city": "北京"}) * 5)

    def test_tool_failure_returned_and_no_real_io(self):
        case = self.suite["cases"][-2]
        result, prompts = self.run_case([call("weather", {"city": "广州"}), "服务失败，无法查询。"], case)
        self.assertIn("simulated", prompts[1]["messages"][-1]["content"])
        self.assertEqual(result["turns"][0]["final"], "服务失败，无法查询。")

    def test_calculator_inventory_and_arithmetic_failure(self):
        case = {"tools": ["calculator", "inventory"]}
        self.assertEqual(candidate.execute_tool({"name": "calculator", "arguments": {"a": 19, "b": 23, "operation": "multiply"}}, case), {"result": 437})
        self.assertIn("error", candidate.execute_tool({"name": "calculator", "arguments": {"a": 8, "b": 0, "operation": "divide"}}, case))
        self.assertEqual(candidate.execute_tool({"name": "inventory", "arguments": {"product": "红色钢笔"}}, case)["stock"], 0)

    def test_no_tool_direct_answer_and_clarification(self):
        for case, answer in [(self.suite["cases"][21], "你好！"), (self.suite["cases"][22], "哪个城市？")]:
            result, prompts = self.run_case([answer], case)
            self.assertEqual(len(prompts), 1)
            self.assertEqual(result["turns"][0]["final"], answer)
            self.assertEqual(result["turns"][0]["rounds"][0]["tool_calls"], [])

    def test_score_weights_per_case(self):
        report = self.report()
        result = candidate.score_report(report, self.reviews(report))
        self.assertAlmostEqual(result["weighted_score"], 0.45)
        self.assertAlmostEqual(result["score_100"], 45)
        self.assertEqual(result["category_means"], {"single": 1, "multi": 0.5, "tool": 0})

    def test_blank_and_missing_scores_never_pass(self):
        report = self.report()
        blank = candidate.review_template(report)
        blank["reviewer"] = "tester"
        with self.assertRaises(ValueError):
            candidate.score_report(report, blank)
        reviews = self.reviews(report)
        reviews["reviews"].pop()
        with self.assertRaisesRegex(ValueError, "missing"):
            candidate.score_report(report, reviews)

    def test_invalid_score_duplicate_wrong_category_and_unknown(self):
        report = self.report()
        for value in [None, True, False, float("nan"), float("inf"), 10 ** 1000, -1, 0.25, "1"]:
            reviews = self.reviews(report)
            reviews["reviews"][0]["score"] = value
            with self.subTest(score=value), self.assertRaises(ValueError):
                candidate.score_report(report, reviews)
        for patch in [{"id": "unknown"}, {"id": "single_02"}, {"category": "multi"}]:
            reviews = self.reviews(report)
            reviews["reviews"][0].update(patch)
            with self.assertRaises(ValueError):
                candidate.score_report(report, reviews)

    def test_review_binding_and_report_integrity(self):
        report = self.report()
        for key in ["report_sha256", "checkpoint_sha256", "suite_sha256", "generation_fingerprint"]:
            reviews = self.reviews(report)
            reviews[key] = "wrong"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "binding"):
                candidate.score_report(report, reviews)
        reviews = self.reviews(report)
        report["results"][0]["text"] = "changed response"
        with self.assertRaises(ValueError):
            candidate.score_report(report, reviews)
        report = self.report()
        report["results"].pop()
        with self.assertRaises(ValueError):
            candidate.score_report(report, self.reviews(report))

    def test_no_overwrite_and_strict_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output.json"
            candidate.write_new(path, {"ok": 1})
            with self.assertRaises(FileExistsError):
                candidate.write_new(path, {"ok": 2})
            self.assertEqual(candidate.read_json(path), {"ok": 1})
            for text in ['{"x":NaN}', '{"x":1,"x":2}']:
                path.write_text(text)
                with self.assertRaises(ValueError):
                    candidate.read_json(path)

    def test_generate_report_lazy_import_fixed_settings_and_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            checkpoint = directory / "snapshot.pt"
            checkpoint.write_bytes(b"immutable weights")
            tokenizer = directory / "tokenizer"
            tokenizer.mkdir()
            (tokenizer / "tokenizer.json").write_text("{}")
            args = SimpleNamespace(suite=candidate.DEFAULT_SUITE, checkpoint=checkpoint,
                                   tokenizer_path=tokenizer, config="test", device="cpu",
                                   output=directory / "report.json", reviews=directory / "reviews.json")
            fake = SimpleNamespace(load_model=mock.Mock(return_value=(object(), object(), {"step": 1})),
                                   render_chat=mock.Mock(return_value="prompt"),
                                   generate_text=mock.Mock(return_value={"text": "mock response", "new_tokens": 2}))
            with mock.patch.dict(sys.modules, {"eval.eval_common": fake}):
                report = candidate.generate_report(args)
            self.assertEqual(len(report["results"]), 30)
            self.assertEqual(report["checkpoint_sha256"], candidate.file_hash(checkpoint))
            self.assertEqual(report["generation_fingerprint"], candidate.digest(report["generation"]))
            loaded = candidate.read_json(args.output)
            reviews = candidate.read_json(args.reviews)
            self.assertEqual(reviews["report_sha256"], candidate.digest(loaded))
            self.assertTrue(all(r["score"] is None for r in reviews["reviews"]))
            kwargs = fake.generate_text.call_args.kwargs
            self.assertFalse(kwargs["skip_special_tokens"])
            self.assertEqual(kwargs["seed"], 1337)
            model_args = fake.load_model.call_args.args[0]
            self.assertEqual(model_args.max_new_tokens, 256)
            self.assertTrue(model_args.greedy)
            with mock.patch.dict(sys.modules, {"eval.eval_common": fake}), self.assertRaises(FileExistsError):
                candidate.generate_report(args)
            self.assertEqual(fake.load_model.call_count, 1)

    def test_generation_rejects_changed_checkpoint_and_latest(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            checkpoint = directory / "snapshot.pt"
            checkpoint.write_bytes(b"initial")
            tokenizer = directory / "tokenizer"
            tokenizer.mkdir()
            args = SimpleNamespace(suite=candidate.DEFAULT_SUITE, checkpoint=checkpoint,
                                   tokenizer_path=tokenizer, config="test", device="cpu",
                                   output=directory / "report.json", reviews=directory / "reviews.json")
            def changed(*args, **kwargs):
                checkpoint.write_bytes(b"changed mid-generation")
                return {"text": "answer"}
            fake = SimpleNamespace(load_model=lambda _: (None, None, {}), render_chat=lambda *args: "prompt",
                                   generate_text=changed)
            with mock.patch.dict(sys.modules, {"eval.eval_common": fake}), self.assertRaisesRegex(ValueError, "checkpoint changed"):
                candidate.generate_report(args)
            self.assertFalse(args.output.exists())
            self.assertFalse(args.reviews.exists())
            latest = directory / "latest.pt"
            latest.write_bytes(b"mutable")
            args.checkpoint = latest
            with self.assertRaisesRegex(ValueError, "latest"):
                candidate.generate_report(args)

    def test_cli_help_validate_score_without_torch_import(self):
        script = ROOT / "eval/eval_candidate.py"
        for args in [["--help"], ["generate", "--help"], ["score", "--help"], ["validate"]]:
            result = subprocess.run([sys.executable, "-S", str(script), *args], text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            report = self.report()
            candidate.write_new(directory / "report.json", report)
            candidate.write_new(directory / "reviews.json", self.reviews(report))
            args = [sys.executable, "-S", str(script), "score", "--report", str(directory / "report.json"),
                    "--reviews", str(directory / "reviews.json"), "--output", str(directory / "score.json")]
            result = subprocess.run(args, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertAlmostEqual(candidate.read_json(directory / "score.json")["weighted_score"], 0.45)
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
