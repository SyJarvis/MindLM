"""Shared masked-loss numerics and training-checkpoint serialization."""

import copy
import math
import tempfile
import unittest

import torch
import torch.nn.functional as F

import training_utils
from mindlm.modeling_mindlm import MindLM, MindLMConfig


class MaskedLossTest(unittest.TestCase):
    def test_chunked_ce_matches_full_fp32_loss_and_gradients(self):
        torch.manual_seed(7)
        logits = torch.randn(2, 5, 17, requires_grad=True)
        targets = torch.randint(17, (2, 5))
        mask = torch.tensor([[0, 1, 0.25, 2, 0], [1, 0, 1, 0.5, 1]])
        reference_logits = logits.detach().clone().requires_grad_()
        expected = (F.cross_entropy(reference_logits.flatten(0, 1), targets.flatten(), reduction="none")
                    * mask.flatten()).sum() / mask.sum()
        actual, count = training_utils.chunked_masked_ce_loss(logits, targets, mask, chunk_tokens=2)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(count.item(), mask.sum().item())
        actual.backward()
        expected.backward()
        torch.testing.assert_close(logits.grad, reference_logits.grad)

    def test_bfloat16_mask_count_is_not_rounded(self):
        logits = torch.zeros(1, 257, 3, dtype=torch.bfloat16, requires_grad=True)
        targets = torch.zeros(1, 257, dtype=torch.long)
        mask = torch.ones(1, 257, dtype=torch.bfloat16)
        actual, count = training_utils.chunked_masked_ce_loss(logits, targets, mask, chunk_tokens=31)
        self.assertEqual(count.item(), 257)
        torch.testing.assert_close(actual, torch.tensor(3.0).log())
        actual.backward()
        expected_logits = logits.detach().float().requires_grad_()
        F.cross_entropy(expected_logits.flatten(0, 1), targets.flatten()).backward()
        torch.testing.assert_close(logits.grad.float(), expected_logits.grad, rtol=0.008, atol=1e-5)

    def test_zero_mask_returns_differentiable_zero(self):
        logits = torch.randn(2, 3, 7, requires_grad=True)
        loss, count = training_utils.chunked_masked_ce_loss(
            logits, torch.zeros(2, 3, dtype=torch.long), torch.zeros(2, 3), chunk_tokens=2,
        )
        self.assertEqual(count.item(), 0)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertEqual(logits.grad.abs().sum().item(), 0)

    def test_ce_forward_does_not_retain_fp32_vocab_buffers(self):
        logits = torch.randn(2, 7, 31, dtype=torch.bfloat16, requires_grad=True)
        saved = []

        def pack(tensor):
            saved.append((tuple(tensor.shape), tensor.dtype))
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            loss, _ = training_utils.chunked_masked_ce_loss(
                logits, torch.zeros(2, 7, dtype=torch.long), torch.ones(2, 7), chunk_tokens=3,
            )
        self.assertFalse([
            shape for shape, dtype in saved if len(shape) >= 2 and shape[-1] == 31 and dtype == torch.float32
        ], saved)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_lm_head_chunks_match_full_projection_loss_and_gradients(self):
        torch.manual_seed(8)
        hidden = torch.randn(2, 5, 8, requires_grad=True)
        head = torch.nn.Linear(8, 17, bias=False)
        reference_hidden = hidden.detach().clone().requires_grad_()
        reference_head = copy.deepcopy(head)
        targets = torch.randint(17, (2, 5))
        mask = torch.tensor([[0, 1, 0.25, 2, 0], [1, 0, 1, 0.5, 1]])
        expected = (F.cross_entropy(reference_head(reference_hidden).flatten(0, 1), targets.flatten(), reduction="none")
                    * mask.flatten()).sum() / mask.sum()
        actual = training_utils.masked_lm_head_loss(head, hidden, targets, mask, chunk_tokens=2)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        expected.backward()
        torch.testing.assert_close(hidden.grad, reference_hidden.grad)
        torch.testing.assert_close(head.weight.grad, reference_head.weight.grad)

    def test_lm_head_uses_exact_bfloat16_mask_count(self):
        hidden = torch.ones(1, 257, 2, requires_grad=True)
        head = torch.nn.Linear(2, 3, bias=False)
        torch.nn.init.zeros_(head.weight)
        loss = training_utils.masked_lm_head_loss(
            head, hidden, torch.zeros(1, 257, dtype=torch.long),
            torch.ones(1, 257, dtype=torch.bfloat16), chunk_tokens=31,
        )
        torch.testing.assert_close(loss, torch.tensor(3.0).log())
        loss.backward()
        torch.testing.assert_close(head.weight.grad, torch.tensor([[-2 / 3, -2 / 3], [1 / 3, 1 / 3], [1 / 3, 1 / 3]]))

    def test_zero_lm_head_mask_has_zero_hidden_and_weight_gradients(self):
        hidden = torch.randn(2, 3, 8, requires_grad=True)
        head = torch.nn.Linear(8, 17, bias=False)
        loss = training_utils.masked_lm_head_loss(
            head, hidden, torch.zeros(2, 3, dtype=torch.long), torch.zeros(2, 3), chunk_tokens=2,
        )
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertEqual(hidden.grad.abs().sum().item(), 0)
        self.assertTrue(head.weight.grad is None or head.weight.grad.abs().sum().item() == 0)

    def test_lm_head_forward_does_not_retain_vocab_sized_activations(self):
        hidden = torch.randn(2, 7, 8, requires_grad=True)
        head = torch.nn.Linear(8, 31, bias=False)
        saved = []

        def pack(tensor):
            saved.append(tuple(tensor.shape))
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            loss = training_utils.masked_lm_head_loss(
                head, hidden, torch.zeros(2, 7, dtype=torch.long), torch.ones(2, 7), chunk_tokens=3,
            )
        self.assertFalse([shape for shape in saved if len(shape) >= 2 and shape[-1] == 31], saved)
        loss.backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())
        self.assertTrue(torch.isfinite(head.weight.grad).all())

    def test_lm_head_all_supervised_fast_path_matches_masked_loss_and_grads(self):
        torch.manual_seed(11)
        hidden = torch.randn(2, 7, 8, requires_grad=True)
        head = torch.nn.Linear(8, 31, bias=False)
        ref_hidden = hidden.detach().clone().requires_grad_()
        ref_head = copy.deepcopy(head)
        targets = torch.randint(31, (2, 7))
        mask = torch.ones(2, 7)

        saved = []

        def pack(tensor):
            saved.append(tuple(tensor.shape))
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            fast = training_utils.masked_lm_head_loss(
                head, hidden, targets, mask, chunk_tokens=3, reduction="sum", all_supervised=True,
            )
        self.assertFalse([shape for shape in saved if len(shape) >= 2 and shape[-1] == 31], saved)
        expected = training_utils.masked_lm_head_loss(
            ref_head, ref_hidden, targets, mask, chunk_tokens=3, reduction="sum", all_supervised=False,
        )
        torch.testing.assert_close(fast, expected)
        fast.backward()
        expected.backward()
        torch.testing.assert_close(hidden.grad, ref_hidden.grad)
        torch.testing.assert_close(head.weight.grad, ref_head.weight.grad)

    def test_lm_head_fused_ce_handles_ignore_index_and_mean_reduction(self):
        torch.manual_seed(17)
        hidden = torch.randn(2, 7, 8, requires_grad=True)
        head = torch.nn.Linear(8, 31, bias=False)
        ref_hidden = hidden.detach().clone().requires_grad_()
        ref_head = copy.deepcopy(head)
        targets = torch.randint(31, (2, 7))
        targets[0, 2] = -100
        targets[1, 5] = -100
        mask = torch.ones(2, 7)

        fast = training_utils.masked_lm_head_loss(
            head, hidden, targets, mask, chunk_tokens=3, reduction="mean", all_supervised=True,
        )
        expected = F.cross_entropy(
            ref_head(ref_hidden).reshape(-1, 31), targets.reshape(-1), ignore_index=-100, reduction="sum",
        ) / float(targets.numel())
        torch.testing.assert_close(fast, expected)
        fast.backward()
        expected.backward()
        torch.testing.assert_close(hidden.grad, ref_hidden.grad)
        torch.testing.assert_close(head.weight.grad, ref_head.weight.grad)

    def test_language_model_loss_excludes_unsupervised_tokens(self):
        logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]])
        targets = torch.tensor([[0, 1]])
        mask = torch.tensor([[1, 0]])
        expected = torch.nn.functional.cross_entropy(logits[:, :1].reshape(-1, 2), targets[:, :1].reshape(-1))
        self.assertTrue(torch.allclose(training_utils.masked_language_model_loss(logits, targets, mask), expected))


class CheckpointTest(unittest.TestCase):
    def test_checkpoint_round_trip(self):
        model = MindLM(MindLMConfig(
            dim=16, n_layers=2, n_heads=4, n_kv_heads=2, linear_attn_heads=2,
            vocab_size=32, max_seq_len=12, hidden_dim=32, multiple_of=8,
            layer_types=["attention", "linear_attention"],
        ))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cpu", enabled=False)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = f"{directory}/checkpoint.pt"
            training_utils.save_training_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                scaler,
                model.config,
                epoch=2,
                step=7,
                epoch_complete=False,
                training_stage="pretrain",
            )
            checkpoint = torch.load(checkpoint_path, weights_only=True)

        self.assertEqual(checkpoint["training_stage"], "pretrain")
        self.assertEqual(checkpoint["step"], 7)
        self.assertEqual(set(training_utils.extract_model_state(checkpoint)), set(model.state_dict()))


class WSDLearningRateTest(unittest.TestCase):
    def test_indefinite_stable_when_decay_steps_zero(self):
        self.assertAlmostEqual(
            training_utils.wsd_learning_rate(0, 100, 10, 0, 1e-3, min_lr_ratio=0.02),
            0.0,
        )
        self.assertAlmostEqual(
            training_utils.wsd_learning_rate(5, 100, 10, 0, 1e-3, min_lr_ratio=0.02),
            5e-4,
        )
        for step in (10, 50, 100, 5000):
            self.assertAlmostEqual(
                training_utils.wsd_learning_rate(step, 100, 10, 0, 1e-3, min_lr_ratio=0.02),
                1e-3,
            )

    def test_decay_shapes_and_endpoints(self):
        # total=100, warmup=10, decay=20 -> decay_start=80
        for shape in ("inv_sqrt", "linear", "cosine"):
            self.assertAlmostEqual(
                training_utils.wsd_learning_rate(79, 100, 10, 20, 1e-3, min_lr_ratio=0.02, decay_shape=shape),
                1e-3,
            )
            self.assertAlmostEqual(
                training_utils.wsd_learning_rate(80, 100, 10, 20, 1e-3, min_lr_ratio=0.02, decay_shape=shape),
                1e-3,
            )
            self.assertAlmostEqual(
                training_utils.wsd_learning_rate(100, 100, 10, 20, 1e-3, min_lr_ratio=0.02, decay_shape=shape),
                2e-5,
            )
            self.assertAlmostEqual(
                training_utils.wsd_learning_rate(120, 100, 10, 20, 1e-3, min_lr_ratio=0.0, decay_shape=shape),
                0.0,
            )
        # Midpoint (progress=0.5): inv_sqrt < linear == cosine
        mid_inv = training_utils.wsd_learning_rate(90, 100, 10, 20, 1.0, min_lr_ratio=0.0, decay_shape="inv_sqrt")
        mid_lin = training_utils.wsd_learning_rate(90, 100, 10, 20, 1.0, min_lr_ratio=0.0, decay_shape="linear")
        mid_cos = training_utils.wsd_learning_rate(90, 100, 10, 20, 1.0, min_lr_ratio=0.0, decay_shape="cosine")
        self.assertAlmostEqual(mid_inv, 1.0 - math.sqrt(0.5), places=6)
        self.assertAlmostEqual(mid_lin, 0.5, places=6)
        self.assertAlmostEqual(mid_cos, 0.5, places=6)
        self.assertLess(mid_inv, mid_lin)

    def test_invalid_arguments_rejected(self):
        with self.assertRaises(ValueError):
            training_utils.wsd_learning_rate(0, 100, 10, -1, 1e-3)
        with self.assertRaises(ValueError):
            training_utils.wsd_learning_rate(0, 100, 10, 10, 1e-3, decay_shape="exp")
        with self.assertRaises(ValueError):
            training_utils.wsd_learning_rate(0, 100, 10, 10, 1e-3, min_lr_ratio=1.5)


if __name__ == "__main__":
    unittest.main()
