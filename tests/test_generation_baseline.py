"""CPU contract checks for the frozen 0.3B generation comparison.

These tests check runner bookkeeping only. They are not GPU numerical or speed
results; the deployed cache-on/off processes remain the numerical gate.
"""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval" / "baseline"))
import eval_baseline_support as support
import run_generation_baseline as runner


class CacheShapeAndTimingTests(unittest.TestCase):
    def test_mini_sequence_length_is_axis_two(self):
        class Tensor:
            def __init__(self, shape):
                self.shape = shape

        cache = [(Tensor((1, 2, 17, 8)), Tensor((1, 2, 17, 8)))]
        self.assertEqual(runner.minidllm_cache_shape(cache[0]),
                         (((1, 2, 17, 8)), ((1, 2, 17, 8))))
        self.assertEqual(runner.minidllm_cache_shape(cache[0])[0][2], 17)
        with self.assertRaisesRegex(ValueError, "rank-four"):
            runner.minidllm_cache_shape((Tensor((1, 2, 17)), Tensor((1, 2, 17))))

    def test_first_finalized_block_gets_one_host_observation(self):
        calls = []
        trace = runner.BlockReadyTrace(4, lambda: calls.append("sync") or 1.25)
        trace.append({"block": 0, "remaining": 4, "committed": 2})
        self.assertEqual(calls, [])
        trace.append({"block": 0, "remaining": 2, "committed": 2})
        trace.append({"block": 1, "remaining": 4, "committed": 4})
        self.assertEqual(calls, ["sync"])
        self.assertEqual(trace.observed_block_ready_seconds, 1.25)

    def test_first_trace_must_have_consistent_accounting(self):
        trace = runner.BlockReadyTrace(4, lambda: 1.0)
        with self.assertRaisesRegex(ValueError, "accounting"):
            trace.append({"block": 0, "remaining": 2, "committed": 1})

    def test_runtime_rejects_different_host_image_gpu_and_precision(self):
        identity = {"hostname": runner.EXPECTED_HOSTNAME, "image_id": runner.EXPECTED_IMAGE_ID,
                    "physical_gpu": "GPU0", "device": "cuda:0", "gpu": "NVIDIA H100",
                    "gpu_uuid": runner.EXPECTED_GPU0_UUID}
        args = types.SimpleNamespace(precision="bf16")
        runner.require_runtime_contract(identity, args)
        for key, value in (("hostname", "other"), ("image_id", "unreported"),
                           ("physical_gpu", "GPU1"), ("gpu", "other"), ("gpu_uuid", "GPU-other")):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    runner.require_runtime_contract({**identity, key: value}, args)
        with self.assertRaises(ValueError):
            runner.require_runtime_contract(identity, types.SimpleNamespace(precision="fp32"))

    def test_host_attestation_requires_live_host_process_evidence(self):
        import verify_host_attestation as verifier
        env = {"BENCHMARK_HOSTNAME": runner.EXPECTED_HOSTNAME,
               "BENCHMARK_IMAGE_ID": runner.EXPECTED_IMAGE_ID,
               "BENCHMARK_PHYSICAL_GPU": "GPU0", "BENCHMARK_LAUNCH_ID": "launch-test",
               "BENCHMARK_ATTESTATION": "/attestation/host-attestation.json"}
        mounts = "0 1 0:1 / /attestation ro - tmpfs x ro\n0 2 0:1 / /host-proc ro - proc proc ro\n"
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("verify_host_attestation.socket.gethostname",
                           return_value=runner.EXPECTED_HOSTNAME):
            root = Path(directory)
            rooted = lambda path: root / Path(path).relative_to("/")
            run_root = root / "run-root"
            cwd = run_root / "attach" / "launch-test"
            cwd.mkdir(parents=True)
            (run_root / "code").symlink_to(runner.THIS_DIR.parents[1], target_is_directory=True)
            (root / "code").symlink_to(runner.THIS_DIR.parents[1], target_is_directory=True)
            proc = root / "host-proc" / str(os.getpid())
            proc.mkdir(parents=True)
            (proc / "ns").mkdir()
            os.symlink("mnt:[dummy]", proc / "ns" / "mnt")
            # Keep the proc link absolute as in Linux, while its target names
            # a host path rooted at this fixture's synthetic host filesystem.
            (proc / "cwd").symlink_to(Path("/") / cwd.relative_to(root),
                                      target_is_directory=True)
            (proc / "root").symlink_to(root, target_is_directory=True)
            args = ["--model", "mindlm"]
            record = {"launch_id": "launch-test", "hostname": runner.EXPECTED_HOSTNAME,
                      "image_id": runner.EXPECTED_IMAGE_ID, "physical_gpu": "GPU0",
                      "physical_gpu_uuid": runner.EXPECTED_GPU0_UUID, "visible_device_count": 1,
                      "host_pid": os.getpid(),
                      "host_mountinfo_audit": "0 1 0:1 / /proc rw - proc proc rw\n",
                      "host_launch_argv": ["/run-root/code/eval/baseline/launch_generation_run.py",
                                           "/run-root", *args],
                      "host_mount_namespace": "mnt:[audit-only]",
                      "host_proc_dev_inode": f"{(root / 'host-proc').stat().st_dev}:{(root / 'host-proc').stat().st_ino}"}
            attestation = root / "attestation" / "host-attestation.json"
            attestation.parent.mkdir()
            attestation.write_text(json.dumps(record))
            os.link(attestation, cwd / "host-attestation.json")
            (cwd / "runner-argv.json").write_text(json.dumps(args))
            (proc / "cmdline").write_bytes(
                b"python3\0/run-root/code/eval/baseline/launch_generation_run.py\0/run-root\0--model\0mindlm\0")
            self.assertEqual(verifier.validate_host_attestation(
                record, self_mountinfo=mounts, rooted_path=rooted), record)
            record["host_mount_namespace"] = "mnt:[changed-is-audit-only]"
            attestation.write_text(json.dumps(record))
            self.assertEqual(verifier.validate_host_attestation(
                record, self_mountinfo=mounts, rooted_path=rooted), record)
            for key, value in (("physical_gpu_uuid", "GPU-wrong"),
                               ("host_mountinfo_audit", "tampered"),
                               ("launch_id", "other"), ("host_launch_argv", None)):
                bad = dict(record)
                bad[key] = value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    verifier.validate_host_attestation(bad, self_mountinfo=mounts, rooted_path=rooted)

    def test_tiny_minidllm_three_block_tail_preserves_cache_mapping(self):
        sys.path.insert(0, str(runner.VENDOR))
        from minidllm.config import MiniDLLMConfig
        from minidllm.model import MiniDLLM
        import torch

        torch.manual_seed(71)
        cfg = MiniDLLMConfig(vocab_size=65, mask_token_id=64, d_model=16,
            n_heads=2, n_layers=2, head_dim=8, max_seq_len=64, dropout=0.0,
            use_time_conditioning=False, device="cpu")
        cfg.block_size = 8
        model = MiniDLLM(cfg).eval()
        device = torch.device("cpu")
        prompt = torch.tensor([9, 8, 21, 4, 17, 16, 5])
        prompt_length = len(prompt)
        block_ids = torch.arange(prompt_length, dtype=torch.long) // 8
        zero = torch.zeros((1,), device=device)
        cpu_atol = 1e-5  # CPU GEMM shapes can round the same K/V prefix differently.

        def make_mask_observer(model, records):
            attention = model.blocks[0].attn
            original = attention.forward

            def observe(x, cos, sin, **kwargs):
                past = kwargs.get("past_kv")
                past_length = 0 if past is None else past[0].size(2)
                active_length = min(8, x.size(1))
                mask = kwargs.get("block_mask")
                if past is not None:
                    kind = "cached"
                else:
                    kind = "full" if mask is not None else "uncached_unmasked"
                active_mask = None if mask is None else mask[:, :, -active_length:].detach().clone()
                records.append({"kind": kind, "past_length": past_length,
                                "active_mask": active_mask})
                return original(x, cos, sin, **kwargs)

            attention.forward = observe
            return original

        results = []
        with torch.inference_mode():
            for cache in (False, True):
                past = None
                current = prompt.clone()
                blocks = block_ids.clone()
                calls = []
                original_attention = make_mask_observer(model, calls)
                try:
                    if cache:
                        _, past = model(prompt.unsqueeze(0), zero, block_ids=blocks,
                                        use_cache=True)
                        self.assertEqual(calls[0]["kind"], "full")
                    while current.numel() < prompt_length + 24:
                        if calls:
                            calls.clear()
                        remaining = prompt_length + 24 - current.numel()
                        start = current.numel()
                        generated = torch.randint(0, 64, (size := min(8, remaining),),
                            generator=torch.Generator().manual_seed(start))
                        current = torch.cat((current, generated))
                        blocks = torch.cat((blocks, torch.full((size,), blocks[-1] + 1)))
                        if cache and past is not None:
                            logits, cached = model(current[start:].unsqueeze(0), zero,
                                                   past_key_values=past, use_cache=True)
                        else:
                            logits, cached = model(current.unsqueeze(0), zero,
                                                   block_ids=blocks, use_cache=True)
                        results.append({"cache": cache, "tokens": current.clone(),
                                        "logits": logits.detach().clone(), "cache_values": cached,
                                        "active_start": start, "calls": calls.copy()})
                        calls.clear()
                        past = cached
                finally:
                    model.blocks[0].attn.forward = original_attention
        self.assertEqual(len(results), 6)
        for block in range(3):
            off = results[block]
            on = results[block + 3]
            self.assertFalse(off["cache"])
            self.assertTrue(on["cache"])
            self.assertTrue(torch.equal(off["tokens"], on["tokens"]))
            # The actual generator fills the new B8 active block after the
            # unaligned prompt. arange(len(seq)) // B is therefore NOT the
            # generator's block-id layout and is not a valid cached-off mask.
            off_active = off["calls"][0]["active_mask"]
            self.assertIsNotNone(off_active)
            self.assertTrue(off_active.all())
            # Passing uniform active ids would yield exactly this all-visible
            # cached view. no mask is already semantically equivalent here.
            self.assertTrue(on["calls"])
            for call in on["calls"]:
                self.assertEqual(call["kind"], "cached")
                self.assertIsNone(call["active_mask"])
                self.assertEqual(call["past_length"], on["active_start"])
            self.assertTrue(torch.allclose(off["logits"][:, off["active_start"]:],
                                           on["logits"], rtol=0, atol=cpu_atol))
            for (ok, ov), (nk, nv) in zip(off["cache_values"], on["cache_values"]):
                self.assertTrue(torch.allclose(ok, nk, rtol=0, atol=cpu_atol))
                self.assertTrue(torch.allclose(ov, nv, rtol=0, atol=cpu_atol))

    def test_tiny_minidllm_cache_on_off_trace_and_adapter_cache_axis(self):
        sys.path.insert(0, str(runner.VENDOR))
        from minidllm.config import MiniDLLMConfig
        from minidllm.model import MiniDLLM
        import torch

        torch.manual_seed(7)
        cfg = MiniDLLMConfig(vocab_size=65, mask_token_id=64, d_model=16,
            n_heads=2, n_layers=1, head_dim=8, max_seq_len=64, dropout=0.0,
            use_time_conditioning=False, device="cpu")
        cfg.block_size = 4
        model = MiniDLLM(cfg).eval()
        adapter = runner.MiniDLLMAdapter.__new__(runner.MiniDLLMAdapter)
        adapter.device = torch.device("cpu")
        adapter.model = model
        args = types.SimpleNamespace(length=8, steps=2, confidence=None,
            editing_threshold=None, precision="fp32")
        results = []
        class FakeEvent:
            def __init__(self, enable_timing=True):
                pass
            def record(self):
                pass
            def synchronize(self):
                pass
            def elapsed_time(self, end):
                return 0.0
        original_event = torch.cuda.Event
        torch.cuda.Event = FakeEvent
        try:
            for cache in (False, True):
                args.cache = cache
                generated, info = adapter.generate([1, 2, 3, 4, 5, 6], args,
                                                   first_block_ready=lambda: 2.5)
                results.append((generated, info))
        finally:
            torch.cuda.Event = original_event
        self.assertEqual(results[0][0], results[1][0])
        self.assertEqual(results[0][1]["denoise_trace"], results[1][1]["denoise_trace"])
        self.assertEqual(len(results[0][0]), 8)
        self.assertNotIn(64, results[0][0])
        self.assertEqual(results[0][1]["forward_calls"], 4)
        self.assertEqual(results[1][1]["forward_calls"], 6)
        self.assertEqual(results[0][1]["cache_lengths"], [None] * 4)
        on_calls = results[1][1]["cache_lengths"]
        self.assertIsNone(on_calls[0])  # Prompt cache is created by the prefill call itself.
        for call in on_calls[1:]:
            self.assertTrue(all(k == v and k > 0 for k, v in call))
        self.assertEqual([call[0] if call else None for call in on_calls],
                         [None, (6, 6), (6, 6), (6, 6), (10, 10), (10, 10)])
        self.assertEqual(results[1][1]["first_block_output_seconds"], 2.5)


class WarmupRunnerTests(unittest.TestCase):
    def test_main_warmup_runs_v5_step_one_multi_block_generation(self):
        """Exercise main's warmup unpacking and two B8/S1 measurement rounds."""
        sys.path.insert(0, str(runner.VENDOR))
        from minidllm.config import MiniDLLMConfig
        from minidllm.model import MiniDLLM
        import torch

        torch.manual_seed(7)
        cfg = MiniDLLMConfig(vocab_size=65, mask_token_id=64, d_model=16,
            n_heads=2, n_layers=1, head_dim=8, max_seq_len=64, dropout=0.0,
            use_time_conditioning=False, device="cpu")
        cfg.block_size = 8
        real_adapter = runner.MiniDLLMAdapter.__new__(runner.MiniDLLMAdapter)
        real_adapter.device = torch.device("cpu")
        real_adapter.model = MiniDLLM(cfg).eval()
        real_adapter.meta = {"step": 4768, "model_version": runner.MODEL_VERSIONS["minidllm-v5-b8"]}

        class FakeEvent:
            def __init__(self, enable_timing=True):
                pass
            def record(self):
                pass
            def synchronize(self):
                pass
            def elapsed_time(self, end):
                return 0.0

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "weights.pt"
            tokenizer = root / "tokenizer"
            output = root / "output"
            checkpoint.write_bytes(b"fixture")
            tokenizer.mkdir()
            (tokenizer / "tokenizer.json").write_text("fixture")
            argv = ["--model", "minidllm-v5-b8", "--checkpoint", str(checkpoint),
                    "--tokenizer", str(tokenizer), "--output-dir", str(output),
                    "--cache", "off", "--steps", "1", "--length", "16",
                    "--warmup", "2", "--repeats", "2", "--prompt-selection", "0"]
            with mock.patch.object(runner, "MiniDLLMAdapter", return_value=real_adapter), \
                    mock.patch.object(runner, "runtime_identity", return_value={}), \
                    mock.patch.object(runner, "require_runtime_contract"), \
                    mock.patch.object(runner, "host_attestation", return_value={"launch_id": "test"}), \
                    mock.patch.object(runner, "source_identity", return_value={"runner": "fixture"}), \
                    mock.patch.object(runner, "file_sha256", return_value="fixture"), \
                    mock.patch.object(runner, "load_tokenizer", return_value=(None, {}, ["prompt"], [[1, 2, 3]])), \
                    mock.patch.object(runner, "MASK_ID", 64), \
                    mock.patch.object(runner, "VOCAB_SIZE", 65), \
                    mock.patch("torch.cuda.Event", FakeEvent), \
                    mock.patch("torch.cuda.set_device"), \
                    mock.patch("torch.cuda.reset_peak_memory_stats"), \
                    mock.patch("torch.cuda.max_memory_allocated", return_value=1), \
                    mock.patch("torch.cuda.max_memory_reserved", return_value=2), \
                    mock.patch("torch.cuda.synchronize"):
                self.assertEqual(runner.main(argv), 0)
            records = [json.loads(line) for line in
                       (output / "measurements.jsonl").read_text().splitlines()]
        self.assertEqual([record["rep"] for record in records], [0, 1])
        for record in records:
            self.assertEqual(record["returned_tokens"], 16)
            self.assertEqual(record["forward_calls_per_block"], [1, 1])
            self.assertEqual(record["denoise_rounds"], 2)
            self.assertEqual(record["forward_calls"], 2)
            self.assertEqual(record["cache_lengths"], [None, None])
            self.assertNotIn(64, record["token_ids"])


class AttestationOnlyTests(unittest.TestCase):
    def test_real_runner_validates_without_cuda_or_model_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "attestation"
            with mock.patch.object(runner, "host_attestation",
                                   return_value={"launch_id": "test-launch", "host_pid": 42,
                                                 "hostname": runner.EXPECTED_HOSTNAME}) as active, \
                    mock.patch("torch.cuda.is_initialized", return_value=False) as cuda_initialized, \
                    mock.patch("torch.cuda.set_device") as set_device:
                result = runner.main([
                    "--model", "mindlm", "--checkpoint", "/unused",
                    "--tokenizer", "/unused", "--output-dir", str(output),
                            "--cache", "off", "--attestation-only"])
            active.assert_called_once_with()
            verdict = json.loads((output / "attestation-verification.json").read_text())
            self.assertEqual(result, 0)
        self.assertTrue(verdict["exact"])
        self.assertFalse(verdict["cuda_initialized_before_validation"])
        cuda_initialized.assert_called_once_with()
        set_device.assert_not_called()

    def test_existing_pair_comparison_needs_no_cuda_or_verdict_in_readonly_results(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "comparison"
            verdict = {"exact": True, "matched_pairs": 1}
            with mock.patch.object(runner, "host_attestation", return_value={"launch_id": "test"}), \
                    mock.patch.object(runner, "compare_measurements", return_value=verdict) as compare, \
                    mock.patch("torch.cuda.set_device") as set_device:
                result = runner.main([
                    "--model", "mindlm", "--checkpoint", "/unused", "--tokenizer", "/unused",
                    "--output-dir", str(output), "--cache", "off",
                    "--compare-existing", "/results/on/measurements.jsonl", "/results/off/measurements.jsonl",
                ])
            self.assertEqual(result, 0)
            self.assertFalse(compare.call_args.kwargs["write_verdict"])
            self.assertFalse(compare.call_args.kwargs["verify_current_attestation"])
            self.assertEqual(compare.call_args.args[2], Path("/results/on/metadata.json"))
            self.assertEqual(json.loads((output / "cache-verification.json").read_text()), verdict)
            set_device.assert_not_called()

    def test_verify_against_is_registered_and_only_valid_for_cache_on(self):
        args = runner.validate_args(runner.args_parser().parse_args([
            "--model", "mindlm", "--checkpoint", "/unused", "--tokenizer", "/unused",
            "--output-dir", "/unused-output", "--cache", "on", "--warmup", "0",
            "--verify-against", "/cache-off/measurements.jsonl",
        ]))
        self.assertEqual(str(args.verify_against), "/cache-off/measurements.jsonl")
        self.assertIsNone(runner.args_parser().get_default("verify_against"))
        argv = ["--model", "mindlm", "--checkpoint", "/unused", "--tokenizer", "/unused",
                "--output-dir", "/unused-output", "--cache", "off",
                "--verify-against", "/cache-off/measurements.jsonl"]
        with self.assertRaisesRegex(ValueError, "--verify-against requires --cache on"):
            runner.validate_args(runner.args_parser().parse_args(argv))

    def test_gate_controller_emits_two_complete_launches_per_model(self):
        import run_gate_pair as controller
        for model, block in (("mindlm", None), ("minidllm-v4", 16), ("minidllm-v5-b8", 8)):
            with self.subTest(model=model), mock.patch.object(controller, "invoke") as invoke:
                controller.pair(f"gate-v5/{model}", model, controller.CHECKPOINTS[model][1],
                                block, 16, 0, 1, "0")
            calls = [call.args for call in invoke.call_args_list]
            self.assertEqual([call[call.index("--cache") + 1] for call in calls], ["off", "on"])
            if model == "mindlm":
                self.assertNotIn("--steps", calls[0])
                self.assertIn("--permutation", calls[0])
            else:
                self.assertEqual(calls[0][calls[0].index("--steps") + 1], str(block))
                self.assertNotIn("--permutation", calls[0])
            self.assertEqual(calls[0][calls[0].index("--expected-checkpoint-sha256") + 1],
                             controller.CHECKPOINTS[model][1])
            self.assertEqual(calls[1][calls[1].index("--verify-against") + 1],
                             f"/results/gate-v5/{model}-off/measurements.jsonl")
            self.assertNotIn("--verify-against", list(calls[0]))
        with mock.patch.object(controller, "invoke"):
            with self.assertRaisesRegex(ValueError, "mindlm"):
                controller.pair("gate-v5/mindlm", "mindlm", controller.CHECKPOINTS["mindlm"][1],
                                1, 16, 0, 1, "0")


class TrainingContractTests(unittest.TestCase):
    def test_nested_packer_all_ranks(self):
        ranks = []
        for index in range(8):
            ranks.append({"rank": index, "global_update": 4768, "epoch": 0, "epoch_complete": False,
                          "stream_state": {"kind": "pretrain", "flushed_tail": False,
                                           "next_logical_pos": 123 + index,
                                           "packer": {"seq_len": 2048, "boundary_token_id": 151643,
                                                      "emitted_records": 610304,
                                                      "stats": {"full_records": 610304,
                                                                "supervised_tokens": 610304 * 2048}}}})
        state = {"global_update": 4768, "epoch": 0, "epoch_complete": False, "rank_states": ranks}
        contract = {"world_size": 8}
        original = support.verify_permutation
        sentinel = {"path": "perm.npy", "shape": [96788658], "dtype": "uint64",
                    "sequence_sha256": runner.PERMUTATION_SHA256}
        support.verify_permutation = lambda path: dict(sentinel)
        try:
            result = support.check_mindlm_training_budget(state, contract, dict(sentinel))
        finally:
            support.verify_permutation = original
        self.assertEqual(result["supervised_tokens"], runner.INPUT_TOKENS)
        self.assertEqual(len(result["ranks"]), 8)
        self.assertEqual([r["next_logical_pos"] for r in result["ranks"]], list(range(123, 131)))

    def test_inconsistent_nested_supervision_is_rejected(self):
        state = {"global_update": 1, "epoch": 0, "epoch_complete": False, "rank_states": []}
        for index in range(8):
            state["rank_states"].append(
                {"rank": index, "global_update": 1, "epoch": 0, "epoch_complete": False,
                 "stream_state": {"kind": "pretrain", "flushed_tail": False, "next_logical_pos": index,
                                  "packer": {"seq_len": 2048, "boundary_token_id": 151643,
                                             "emitted_records": 610304,
                                             "stats": {"full_records": 610303,
                                                       "supervised_tokens": 610303 * 2048}}}})
        original = support.verify_permutation
        support.verify_permutation = lambda path: {"path": str(path), "sequence_sha256": runner.PERMUTATION_SHA256}
        permutation = {"path": "perm.npy", "sequence_sha256": runner.PERMUTATION_SHA256}
        try:
            with self.assertRaisesRegex(ValueError, "supervision cursor"):
                support.check_mindlm_training_budget(state, {"world_size": 8}, permutation)
        finally:
            support.verify_permutation = original

    def test_real_checkpoint_contract_syntax(self):
        contract = {"task": "pretrain", "pipeline_version": "1.0.0",
                    "training": {"dtype": "bfloat16", "max_seq_len": 2048},
                    "model_config": {"model_type": "mindlm", "vocab_size": 151669,
                                     "use_linear_attn": False, "layer_types": ["attention"] * 32}}
        support.check_mindlm_contract_syntax(contract)
        bad = copy.deepcopy(contract)
        bad["training"]["dtype"] = "float32"
        with self.assertRaises(ValueError):
            support.check_mindlm_contract_syntax(bad)

    def test_atomic_directory_loader_uses_directory_once(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "update_00004768"
            checkpoint.mkdir()
            for filename in ("weights.pt", "checksums.json", "COMMIT_MANIFEST.json"):
                (checkpoint / filename).write_bytes(b"")
            failures = []
            original = support.load_training_state
            support.load_training_state = lambda path: failures.append(path) or {}
            try:
                with self.assertRaisesRegex(ValueError, "train_state.pt"):
                    support.load_mindlm_training_state(checkpoint, True)
            finally:
                support.load_training_state = original
            self.assertEqual(failures, [])

    def test_synthetic_atomic_checkpoint_directory_hashes_and_contract(self):
        import torch
        original_load = support.load_training_state

        def in_memory_training_state(path):
            import io
            return torch.load(io.BytesIO(Path(path).read_bytes()), map_location="cpu", weights_only=True)

        support.load_training_state = in_memory_training_state
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "update_00004768"
            checkpoint.mkdir()
            contract = {"task": "pretrain", "pipeline_version": "1.0.0",
                        "training": {"dtype": "bfloat16", "max_seq_len": 2048},
                        "model_config": {"model_type": "mindlm", "vocab_size": 151669,
                                         "use_linear_attn": False, "layer_types": ["attention"] * 32}}
            state = {"global_update": 4768, "training_stage": "pretrain", "epoch_complete": False,
                     "format_version": "1", "model_config": {"n_layers": 32}, "contract": contract}
            torch.save({"weight": torch.tensor([1])}, checkpoint / "weights.pt", _use_new_zipfile_serialization=False)
            torch.save(state, checkpoint / "train_state.pt", _use_new_zipfile_serialization=False)
            checksums = {"weights.pt": support.file_sha256(checkpoint / "weights.pt"),
                         "train_state.pt": support.file_sha256(checkpoint / "train_state.pt")}
            (checkpoint / "checksums.json").write_text(json.dumps(checksums))
            manifest = {"committed": True, "global_update": 4768, "format_version": "1",
                        "contract_sha256": support.canonical_sha(contract),
                        "checksums_sha256": support.file_sha256(checkpoint / "checksums.json")}
            (checkpoint / "COMMIT_MANIFEST.json").write_text(json.dumps(manifest))
            try:
                cfg, metadata = support.load_mindlm_training_state(checkpoint, True)
            finally:
                support.load_training_state = original_load
            self.assertEqual(cfg, {"n_layers": 32})
            self.assertEqual(metadata["manifest"]["global_update"], 4768)


class PairGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.off = self.root / "off"
        self.on = self.root / "on"
        self.off.mkdir()
        self.on.mkdir()
        self.common = {
            "config": {"model": "minidllm-v4", "cache": False, "length": 8, "steps": 2,
                       "precision": "bf16", "checkpoint_sha256": "abc"},
            "model": {"step": 4768, "checkpoint": "/weights/v4.pt"},
            "source_sha256": {"runner.py": "deadbeef"},
            "prompts_sha256": "prompt-file", "prompt_ids_sha256": "ids",
            "tokenizer": {"path": "/tokenizer", "files": {"tokenizer.json": "a" * 64}},
            "runtime": {"hostname": runner.EXPECTED_HOSTNAME, "gpu": "NVIDIA H100",
                        "gpu_uuid": "GPU-frozen", "device": "cuda:0", "physical_gpu": "GPU0",
                        "image_id": runner.EXPECTED_IMAGE_ID},
            "host_attestation": {"hostname": runner.EXPECTED_HOSTNAME, "image_id": runner.EXPECTED_IMAGE_ID,
                                 "physical_gpu_uuid": runner.EXPECTED_GPU0_UUID,
                                 "launch_id": "one", "host_pid": 42},
        }
        self.record = {"prompt_index": 0, "rep": 0, "prompt_tokens": 6,
                       "requested_tokens": 8, "returned_tokens": 8, "mask_residue": False,
                       "token_ids": [3, 4, 5, 6, 7, 8, 9, 10], "forward_calls": 4,
                       "blocks": 2, "forward_calls_per_block": [2, 2],
                       "denoise_trace": [{"block": 0, "step": 1, "remaining": 4, "committed": 2},
                                         {"block": 0, "step": 2, "remaining": 2, "committed": 2},
                                         {"block": 1, "step": 1, "remaining": 4, "committed": 2},
                                         {"block": 1, "step": 2, "remaining": 2, "committed": 2}]}
        self.write_pair(self.record)

    def tearDown(self):
        self.temp.cleanup()

    def write_pair(self, record=None, *, on_meta=None, off_meta=None):
        base = copy.deepcopy(self.record if record is None else record)
        off = copy.deepcopy(base)
        off["cache_lengths"] = [None] * 4
        on = copy.deepcopy(base)
        cache6 = (6, 6)
        cache10 = (10, 10)
        on["cache_lengths"] = [None, [cache6], [cache6], [cache6], [cache10], [cache10]]
        off["forward_calls"] = 4
        (self.off / "measurements.jsonl").write_text(json.dumps(off) + "\n")
        on["forward_calls"] = 6
        (self.on / "measurements.jsonl").write_text(json.dumps(on) + "\n")
        for path, meta, on_flag in ((self.off, off_meta, False), (self.on, on_meta, True)):
            selected = copy.deepcopy(self.common if meta is None else meta)
            selected["config"]["cache"] = on_flag
            (path / "metadata.json").write_text(json.dumps(selected))

    def gate(self):
        record = json.loads((self.on / "metadata.json").read_text())["host_attestation"]
        with mock.patch("run_generation_baseline.host_attestation", return_value=record) as active:
            verdict = runner.compare_measurements(self.on / "measurements.jsonl",
                                                 self.off / "measurements.jsonl",
                                                 self.on / "metadata.json")
        active.assert_called_once_with()
        return verdict

    def test_exact_ids_schedule_and_corresponding_cache_structure_pass(self):
        verdict = self.gate()
        self.assertTrue(verdict["exact"])
        self.assertEqual(verdict["matched_pairs"], 1)

    def test_output_paths_and_optional_gate_path_may_differ(self):
        on_meta = copy.deepcopy(self.common)
        off_meta = copy.deepcopy(self.common)
        on_meta["config"].update(output_dir="/results/on", verify_against="/results/off/measurements.jsonl")
        off_meta["config"].update(output_dir="/results/off", verify_against=None)
        on_meta["host_attestation"] = {**on_meta["host_attestation"], "launch_id": "two", "host_pid": 43}
        off_meta["host_attestation"] = {**off_meta["host_attestation"], "created_utc": "20261221T172907",
                                        "gpu_before": ["0", "0 MiB"], "compute_before": []}
        on_meta["host_attestation"] = {**on_meta["host_attestation"], "created_utc": "20261221T172940",
                                       "gpu_before": ["0", "0 MiB"], "compute_before": []}
        self.write_pair(on_meta=on_meta, off_meta=off_meta)
        self.assertTrue(self.gate()["exact"])

    def test_gate_v5_shaped_launch_argv_is_canonical_but_other_arguments_stay_strict(self):
        checkpoint = ("/mindlm-assets/runs/pretrain-0.3b-qwentk-10bt-20261214/"
                      "checkpoints/update_00004768")
        permutation = ("/mindlm-assets/runs/pretrain-0.3b-qwentk-10bt-20261214/"
                       "permutations/perm_global_seed1337_epoch0_6e157c76dea13704.npy")
        prefix = ["/run-root/code/eval/baseline/launch_generation_run.py", "/run-root",
                  "--model", "mindlm", "--checkpoint", checkpoint,
                  "--expected-checkpoint-sha256", "b" * 64,
                  "--tokenizer", "/code/tokenizers/qwen3_tokenizer",
                  "--length", "16", "--warmup", "0", "--repeats", "1",
                  "--precision", "bf16", "--prompt-selection", "0", "--permutation", permutation]
        off_meta = copy.deepcopy(self.common)
        on_meta = copy.deepcopy(self.common)
        for metadata, cache, gate in ((off_meta, "off", None), (on_meta, "on", "/results/gate-v5/mindlm-off/measurements.jsonl")):
            metadata["config"].update(model="mindlm", output_dir=f"/results/gate-v5/mindlm-{cache}",
                                      verify_against=gate)
            argv = [*prefix, "--output-dir", f"/results/gate-v5/mindlm-{cache}",
                    "--cache", cache]
            if gate is not None:
                argv += ["--verify-against", gate]
            metadata["host_attestation"].update(host_launch_argv=argv,
                                                host_argv=["python3", *argv])
        ar = copy.deepcopy(self.record)
        ar.update(blocks=None, denoise_trace=[],
                  forward_calls_per_block=None, forward_calls=8)
        def write_ar_records():
            self.write_pair(ar, on_meta=on_meta, off_meta=off_meta)
            for path in (self.off, self.on):
                record = json.loads((path / "measurements.jsonl").read_text())
                record["forward_calls"] = 8
                record["cache_lengths"] = ([None] * 8 if path == self.off
                                           else [None] + [6 + i for i in range(7)])
                (path / "measurements.jsonl").write_text(json.dumps(record) + "\n")

        write_ar_records()
        self.assertTrue(self.gate()["exact"])

        def gate_without_rewriting_metadata():
            record = json.loads((self.on / "metadata.json").read_text())["host_attestation"]
            with mock.patch("run_generation_baseline.host_attestation", return_value=record):
                return runner.compare_measurements(self.on / "measurements.jsonl",
                                                  self.off / "measurements.jsonl",
                                                  self.on / "metadata.json")

        for change in ("unknown", "length"):
            with self.subTest(change=change):
                self.write_pair(ar, on_meta=on_meta, off_meta=off_meta)
                write_ar_records()
                changed = json.loads((self.on / "metadata.json").read_text())
                if change == "unknown":
                    changed["host_attestation"]["host_launch_argv"] += ["/unexpected"]
                else:
                    launch = changed["host_attestation"]["host_launch_argv"]
                    launch[launch.index("--length") + 1] = "32"
                (self.on / "metadata.json").write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, "host_attestation"):
                    gate_without_rewriting_metadata()

        # Same parse, same immutable identity: reordered options remain valid.
        reordered = copy.deepcopy(on_meta)
        launch = reordered["host_attestation"]["host_launch_argv"]
        checkpoint_index = launch.index("--checkpoint")
        checkpoint_argument = launch[checkpoint_index:checkpoint_index + 2]
        del launch[checkpoint_index:checkpoint_index + 2]
        launch[2:2] = checkpoint_argument
        self.write_pair(ar, on_meta=reordered, off_meta=off_meta)
        write_ar_records()
        self.assertTrue(self.gate()["exact"])

    def test_ar_cache_requires_exact_incremental_prefix_lengths(self):
        self.common["config"]["model"] = "mindlm"
        self.common["model"]["params"] = 460237440
        ar = copy.deepcopy(self.record)
        ar["blocks"] = None
        ar["denoise_trace"] = []
        ar["forward_calls_per_block"] = None
        self.write_pair(ar)
        off = copy.deepcopy(ar)
        off["forward_calls"] = 8
        off["cache_lengths"] = [None] * 8
        on = copy.deepcopy(ar)
        on["forward_calls"] = 8
        on["cache_lengths"] = [None] + [6 + i for i in range(7)]
        (self.off / "measurements.jsonl").write_text(json.dumps(off) + "\n")
        (self.on / "measurements.jsonl").write_text(json.dumps(on) + "\n")
        self.assertTrue(self.gate()["exact"])
        on["cache_lengths"][-1] = 100
        (self.on / "measurements.jsonl").write_text(json.dumps(on) + "\n")
        with self.assertRaisesRegex(ValueError, "ar_cache_structure"):
            self.gate()

    def test_missing_and_duplicate_pairs_are_rejected(self):
        with (self.off / "measurements.jsonl").open("a") as stream:
            stream.write(json.dumps({"prompt_index": 1, "rep": 0, "returned_tokens": 8,
                                     "requested_tokens": 8, "token_ids": [], "prompt_tokens": 6,
                                     "mask_residue": False}) + "\n")
        with self.assertRaisesRegex(ValueError, "cache gate failed") as context:
            self.gate()
        self.assertIn("missing_pair", str(context.exception))
        (self.off / "measurements.jsonl").write_text(json.dumps(self.record) + "\n" + json.dumps(self.record))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.gate()

    def test_token_trace_and_forward_changes_are_rejected(self):
        for field in ("token_ids", "denoise_trace", "forward_calls_per_block"):
            with self.subTest(field=field):
                self.write_pair()
                changed = copy.deepcopy(self.record)
                if field == "token_ids":
                    changed[field][0] += 1
                elif field == "denoise_trace":
                    changed[field][0]["committed"] += 1
                else:
                    changed[field] = [1, 3]
                (self.off / "measurements.jsonl").write_text(json.dumps(changed) + "\n")
                with self.assertRaisesRegex(ValueError, field):
                    self.gate()

    def test_cross_host_gpu_image_source_and_config_changes_are_rejected(self):
        for section, key, value in (("runtime", "hostname", "other"),
                                    ("runtime", "gpu_uuid", "GPU-other"),
                                    ("runtime", "image_id", "other-image"),
                                    ("config", "steps", 4), ("config", "checkpoint_sha256", "other")):
            with self.subTest(section=section, key=key):
                meta = copy.deepcopy(self.common)
                meta[section][key] = value
                self.write_pair(off_meta=meta)
                with self.assertRaisesRegex(ValueError, "cache gate failed"):
                    self.gate()
        self.write_pair()
        meta = copy.deepcopy(self.common)
        meta["source_sha256"]["runner.py"] = "different"
        (self.off / "metadata.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "identity"):
            self.gate()

    def test_token_mismatch_does_not_falsely_report_cache_consumption(self):
        for field in ("prompt_tokens", "requested_tokens", "denoise_trace"):
            with self.subTest(field=field):
                self.write_pair()
                changed = copy.deepcopy(self.record)
                if field == "token_ids":
                    changed[field][0] += 1
                elif field == "prompt_tokens":
                    changed[field] += 1
                elif field == "requested_tokens":
                    changed[field] += 1
                    changed["returned_tokens"] += 1
                else:
                    changed[field][-1]["step"] = 3
                (self.off / "measurements.jsonl").write_text(json.dumps(changed) + "\n")
                with self.assertRaisesRegex(ValueError, field) as context:
                    self.gate()
                failure = json.loads((self.on / "cache-verification.json").read_text())
                self.assertFalse(failure["exact"])
                observed_types = [item["type"] for item in failure["mismatches"]]
                self.assertIn(field, observed_types)
                self.assertNotIn("mini_cache_consumption", observed_types)
                if field == "token_ids":
                    self.assertEqual(observed_types, ["token_ids"])
                self.assertNotIn("mini_cache_consumption", str(context.exception))

    def test_two_level_per_pair_error_classification_and_cache_structure(self):
        changed = copy.deepcopy(self.record)
        changed["denoise_trace"][-1]["committed"] = 0
        self.write_pair(changed)
        with self.assertRaisesRegex(ValueError, "mini_trace_finalization") as context:
            self.gate()
        failure = json.loads((self.on / "cache-verification.json").read_text())
        self.assertTrue(self.record["denoise_trace"] == [
            {"block": 0, "step": 1, "remaining": 4, "committed": 2},
            {"block": 0, "step": 2, "remaining": 2, "committed": 2},
            {"block": 1, "step": 1, "remaining": 4, "committed": 2},
            {"block": 1, "step": 2, "remaining": 2, "committed": 2}])
        self.assertEqual({item["type"] for item in failure["mismatches"]},
                         {"mini_trace_finalization"})
        self.assertNotIn("mini_cache_consumption", str(context.exception))
        self.assertNotIn("mini_active_cache_structure", str(context.exception))

    def test_partial_tail_reshapes_full_block_length_and_exact_cache_order(self):
        changed = copy.deepcopy(self.record)
        changed["denoise_trace"][2:] = [
            {"block": 1, "step": 1, "remaining": 3, "committed": 1, "eligible": None,
             "fallback": False, "forced": 0},
            {"block": 1, "step": 2, "remaining": 2, "committed": 2, "eligible": None,
             "fallback": False, "forced": 0},
        ]
        self.write_pair(changed)
        self.assertTrue(self.gate()["exact"])

    def test_wrong_cache_order_and_unconsumed_calls_are_rejected(self):
        expected = {
            "active_length": {"mini_active_cache_structure", "mini_cache_consumption"},
            "append_length": {"mini_clean_cache_append", "mini_cache_consumption"},
            "trace_accounting": {"denoise_trace", "mini_trace_accounting", "mini_cache_consumption"},
            "prefill": {"mini_cache_structure"},
            "extra": {"mini_cache_structure"},
            "short_trace": {"denoise_trace", "mini_cache_structure"},
            "malformed_rounds": {"forward_calls_per_block", "mini_cache_structure"},
        }
        for change, expected_types in expected.items():
            with self.subTest(change=change), self.assertRaises(ValueError) as context:
                self.write_pair()
                record = json.loads((self.on / "measurements.jsonl").read_text())
                if change == "active_length":
                    record["cache_lengths"][2] = [(7, 7)]
                elif change == "append_length":
                    record["cache_lengths"][3] = [(8, 8)]
                elif change == "trace_accounting":
                    record["denoise_trace"][2]["remaining"] = 5
                elif change == "prefill":
                    record["cache_lengths"][0] = [[(6, 6)]]
                elif change == "extra":
                    record["cache_lengths"].append([(10, 10)])
                    record["forward_calls"] += 1
                elif change == "short_trace":
                    record["denoise_trace"] = record["denoise_trace"][1:]
                else:
                    record["forward_calls_per_block"] = "bad"
                (self.on / "measurements.jsonl").write_text(json.dumps(record) + "\n")
                self.gate()
            failure_types = {item["type"] for item in json.loads(
                (self.on / "cache-verification.json").read_text())["mismatches"]}
            self.assertEqual(failure_types, expected_types)

    def test_wrong_cache_direction_and_wrong_shapes_are_rejected(self):
        self.write_pair()
        meta = copy.deepcopy(self.common)
        meta["config"]["cache"] = True
        (self.off / "metadata.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "cache_direction"):
            self.gate()
        self.write_pair()
        record = copy.deepcopy(self.record)
        record["cache_lengths"] = [None] * 4
        (self.off / "measurements.jsonl").write_text(json.dumps(record) + "\n")
        # Missing the required cache call list in the on record must not pass.
        on_record = copy.deepcopy(self.record)
        on_record["cache_lengths"] = None
        (self.on / "measurements.jsonl").write_text(json.dumps(on_record) + "\n")
        with self.assertRaisesRegex(ValueError, "cache gate failed"):
            self.gate()


if __name__ == "__main__":
    unittest.main()
