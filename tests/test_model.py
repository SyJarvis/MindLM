"""Model configuration, forward/generation contracts and attention numerics."""

import copy
import io
import math
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

from mindlm import modeling_mindlm
from mindlm.config import load_config
from mindlm.modeling_mindlm import Attention, GatedDeltaNet, MindLM, MindLMConfig, MoEGate, MOEFeedForward, l2norm
from training_utils import build_model_config, masked_lm_head_loss


def small_config(**overrides):
    values = dict(dim=32, n_layers=2, n_heads=4, n_kv_heads=2, linear_attn_heads=2,
                  vocab_size=67, max_seq_len=16, hidden_dim=64, multiple_of=8,
                  use_moe=False, layer_types=["attention", "linear_attention"],
                  linear_attn_backend="fla", attention_backend="flash_attn_4")
    values.update(overrides)
    return MindLMConfig(**values)


class ModelConfigTest(unittest.TestCase):
    def test_named_config_round_trip_preserves_architecture_and_backends(self):
        config = MindLMConfig(**load_config("mindlm_0.2b_gdn"))
        self.assertEqual((config.dim, config.n_layers, config.n_heads, config.n_kv_heads), (768, 16, 12, 3))
        self.assertEqual((config.linear_attn_heads, config.dim // config.n_heads), (3, 64))
        self.assertEqual((config.vocab_size, config.max_seq_len, config.dropout), (151669, 4096, 0))
        self.assertEqual(config.layer_types.count("linear_attention"), 12)
        self.assertEqual(config.layer_types.count("attention"), 4)
        expected = dict(linear_attn_backend="fla",
                        attention_backend="flash_attn_4",
                        gradient_checkpointing="all", conv_kernel_size=4)
        restored = MindLMConfig.from_dict(config.to_dict())
        for name, value in expected.items():
            self.assertEqual(getattr(config, name), value)
            self.assertEqual(getattr(restored, name), value)
        baseline = MindLMConfig()
        self.assertEqual((baseline.linear_attn_backend, baseline.attention_backend),
                         ("fla", "flash_attn_4"))

    def test_invalid_backend_choices_are_rejected(self):
        for name in ("linear_attn_backend", "attention_backend"):
            with self.subTest(field=name), self.assertRaises(ValueError):
                small_config(**{name: "unknown"})

    def test_final_initialization_scales_residuals_once_and_exempts_gates_from_decay(self):
        torch.manual_seed(404)
        config = small_config(dim=128, n_heads=8, n_kv_heads=2, linear_attn_heads=8,
                              vocab_size=1024, hidden_dim=256, n_layers=4,
                              layer_types=["attention", "linear_attention"] * 2)
        calls = {}
        original_normal = torch.nn.init.normal_

        def record_normal(parameter, mean=0, std=1, **kwargs):
            if std != 1:
                calls.setdefault(id(parameter), []).append(std)
            return original_normal(parameter, mean=mean, std=std, **kwargs)

        with mock.patch.object(torch.nn.init, "normal_", side_effect=record_normal):
            model = MindLM(config)
        expected_residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        residual_ids = set()
        for layer in model.layers:
            projection = layer.attention.wo if layer.layer_type == "attention" else layer.attention.out_proj
            residual_ids.update((id(projection.weight), id(layer.feed_forward.w2.weight)))
            if isinstance(layer.attention, GatedDeltaNet):
                amplitude = layer.attention.A_log.exp()
                dt = F.softplus(layer.attention.dt_bias)
                self.assertTrue(torch.all((amplitude > 0) & (amplitude < 16)))
                self.assertTrue(torch.all((dt >= 0.001) & (dt <= 0.1)))
                self.assertTrue(layer.attention.A_log._no_weight_decay)
                self.assertTrue(layer.attention.dt_bias._no_weight_decay)
                self.assertEqual(layer.attention.conv1d.kernel_size, (4,))
        for module in model.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
                std = expected_residual_std if id(module.weight) in residual_ids else 0.02
                self.assertEqual(calls[id(module.weight)], [std])
                sampling_tolerance = 5 * std / math.sqrt(2 * (module.weight.numel() - 1))
                self.assertAlmostEqual(float(module.weight.detach().std()), std, delta=sampling_tolerance)
        self.assertIs(model.output.weight, model.tok_embeddings.weight)
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        model.post_init()
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


class ModelForwardTest(unittest.TestCase):
    def test_forward_returns_vocab_logits(self):
        input_ids = torch.randint(0, 32, (2, 6))

        dense = MindLM(small_config(dim=16, vocab_size=32, max_seq_len=12, hidden_dim=32)).eval()
        dense_output = dense(input_ids=input_ids)
        self.assertEqual(tuple(dense_output.logits.shape), (2, 6, 32))

    def test_generation_stops_at_context_limit(self):
        model = MindLM(small_config(dim=16, vocab_size=32, max_seq_len=12, hidden_dim=32)).eval()
        full_prompt = torch.randint(0, 32, (2, model.config.max_seq_len))
        self.assertTrue(torch.equal(model.generate(full_prompt, max_new_tokens=4), full_prompt))

    def test_hidden_only_matches_logits_and_gradients_without_executing_head(self):
        torch.manual_seed(407)
        model = MindLM(small_config(gradient_checkpointing="all")).train()
        input_ids = torch.randint(67, (2, 7))
        targets = torch.randint(67, (2, 7))
        mask = torch.ones_like(targets)
        mask[:, :3] = 0
        regular = model(input_ids=input_ids)
        expected = F.cross_entropy(regular.logits[mask.bool()], targets[mask.bool()])
        expected.backward()
        reference_grads = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        with mock.patch.object(model.output, "forward", side_effect=AssertionError("head must not execute")):
            hidden_only = model(input_ids=input_ids, return_logits=False)
        self.assertIsNone(hidden_only.logits)
        torch.testing.assert_close(model.output(hidden_only.last_hidden_state), regular.logits)
        actual = masked_lm_head_loss(model.output, hidden_only.last_hidden_state, targets, mask, chunk_tokens=2)
        actual.backward()
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter.grad, reference_grads[name], rtol=3e-5, atol=2e-6)
        with self.assertRaisesRegex(ValueError, "labels require"):
            model(input_ids=input_ids, labels=targets, return_logits=False)


class MoEModelTest(unittest.TestCase):
    def config(self, **overrides):
        values = dict(use_moe=True, n_routed_experts=4, num_experts_per_tok=2,
                      n_shared_experts=1, moe_intermediate_size=6,
                      shared_expert_intermediate_size=12, aux_loss_alpha=0.02,
                      scoring_func="softmax", norm_topk_prob=True, seq_aux=True)
        values.update(overrides)
        return small_config(**values)

    def test_named_moe_config_has_requested_parameter_budget_without_allocating_weights(self):
        config = MindLMConfig(**load_config("mindlm_7b_a1b"))
        tokenizer = mock.MagicMock(
            pad_token_id=151643, eos_token_id=151645, bos_token_id=None,
            all_special_tokens=["<|endoftext|>", "<|im_end|>"],
        )
        tokenizer.__len__.return_value = 151669
        tokenizer.convert_tokens_to_ids.return_value = 151643
        training_config = build_model_config("mindlm_7b_a1b", tokenizer)
        self.assertEqual(len(tokenizer), 151669)
        self.assertEqual(config.vocab_size, len(tokenizer))
        self.assertEqual(training_config.vocab_size, config.vocab_size)
        self.assertEqual(training_config.eos_token_id, tokenizer.eos_token_id)
        self.assertEqual(training_config.pad_token_id, tokenizer.pad_token_id)
        self.assertEqual(training_config.bos_token_id, 151643)
        tokenizer.convert_tokens_to_ids.assert_called_once_with("<|endoftext|>")
        restored = MindLMConfig.from_dict(config.to_dict())
        for field in ("use_moe", "n_routed_experts", "num_experts_per_tok", "n_shared_experts",
                      "moe_intermediate_size", "shared_expert_intermediate_size", "router_dtype"):
            self.assertEqual(getattr(restored, field), getattr(config, field))
        self.assertEqual((config.dim, config.n_layers, config.n_heads, config.n_kv_heads),
                         (2048, 24, 16, 4))
        self.assertEqual((config.n_routed_experts, config.num_experts_per_tok, config.n_shared_experts),
                         (128, 8, 1))
        self.assertEqual((config.moe_intermediate_size, config.shared_expert_intermediate_size), (336, 672))
        self.assertEqual(config.layer_types, (["linear_attention"] * 3 + ["attention"]) * 6)
        with torch.device("meta"):
            model = MindLM(config)
        self.assertTrue(all(isinstance(layer.feed_forward, MOEFeedForward) for layer in model.layers))
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 7_010_357_536)
        self.assertEqual(model.layers[0].feed_forward.experts[0].w1.out_features, 336)
        self.assertEqual(model.layers[0].feed_forward.shared_experts.w1.out_features, 672)

    def test_expert_dimensions_are_explicit_and_invalid_moe_settings_fail_early(self):
        module = MOEFeedForward(self.config(hidden_dim=512, multiple_of=256))
        self.assertEqual(module.experts[0].w1.out_features, 6)
        self.assertEqual(module.shared_experts.w1.out_features, 12)
        for change in ({"num_experts_per_tok": 5}, {"num_experts_per_tok": 0},
                       {"moe_intermediate_size": None}, {"moe_intermediate_size": 0},
                       {"shared_expert_intermediate_size": 0}, {"n_shared_experts": 2},
                       {"router_dtype": "bfloat16"}, {"scoring_func": "sigmoid"},
                       {"router_bias": True}, {"drop_tokens": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.config(**change)

    def test_router_stays_fp32_under_autocast_and_normalizes_selected_weights(self):
        torch.manual_seed(501)
        gate = MoEGate(self.config()).bfloat16().train()
        x = torch.randn(2, 3, 32).bfloat16()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            indices, weights, aux = gate(x)
        scores = F.linear(x.float().reshape(-1, 32), gate.weight.float()).softmax(-1)
        expected = scores.gather(1, indices)
        expected = expected / expected.sum(-1, keepdim=True)
        self.assertEqual(weights.dtype, torch.float32)
        self.assertEqual(aux.dtype, torch.float32)
        torch.testing.assert_close(weights, expected, rtol=0, atol=0)
        torch.testing.assert_close(weights.sum(-1), torch.ones(6))
        self.assertTrue(torch.isfinite(weights).all())
        self.assertTrue(torch.isfinite(aux))

    def test_dispatch_and_all_gradients_match_dense_expert_oracle_with_unused_experts(self):
        torch.manual_seed(502)
        module = MOEFeedForward(self.config(aux_loss_alpha=0)).train()
        with torch.no_grad():
            module.gate.weight.copy_(torch.tensor([0.05, 0.025, -0.025, -0.05])[:, None].expand(4, 32))
        reference = copy.deepcopy(module)
        x = torch.rand(2, 32, 3).transpose(1, 2).requires_grad_()
        reference_x = x.detach().clone().requires_grad_()
        actual, aux = module(x)
        scores = F.linear(reference_x, reference.gate.weight).softmax(-1)
        selected = scores.argsort(dim=-1, descending=True)[..., :2]
        selection_mask = F.one_hot(selected, num_classes=4).sum(dim=-2).bool()
        weights = scores.masked_fill(~selection_mask, 0)
        weights = weights / weights.sum(-1, keepdim=True)
        all_expert_outputs = torch.stack([expert(reference_x) for expert in reference.experts], dim=-2)
        expected = (all_expert_outputs * weights.unsqueeze(-1)).sum(-2) + reference.shared_experts(reference_x)
        self.assertIsNone(aux)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        coefficients = torch.randn_like(actual)
        (actual * coefficients).sum().backward()
        (expected * coefficients).sum().backward()
        torch.testing.assert_close(x.grad, reference_x.grad, rtol=2e-5, atol=2e-6)
        for (name, parameter), (_, expected_parameter) in zip(module.named_parameters(), reference.named_parameters()):
            with self.subTest(parameter=name):
                actual_grad = parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
                expected_grad = expected_parameter.grad if expected_parameter.grad is not None else torch.zeros_like(parameter)
                torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-5, atol=2e-6)
        self.assertIsNone(module.experts[2].w1.weight.grad)
        self.assertIsNone(module.experts[3].w1.weight.grad)
        self.assertGreater(module.gate.weight.grad.abs().sum().item(), 0)
        inference, inference_aux = module.eval()(x.detach())
        torch.testing.assert_close(inference, actual.detach(), rtol=0, atol=0)
        self.assertIsNone(inference_aux)

    def test_sequence_and_batch_aux_losses_match_assignment_frequencies(self):
        torch.manual_seed(503)
        x = torch.randn(2, 3, 32)
        for seq_aux in (False, True):
            with self.subTest(seq_aux=seq_aux):
                gate = MoEGate(self.config(seq_aux=seq_aux)).train()
                indices, _, aux = gate(x)
                probabilities = F.linear(x, gate.weight).softmax(-1)
                groups = [(indices.reshape(2, 3, 2)[i], probabilities[i]) for i in range(2)] \
                    if seq_aux else [(indices, probabilities.reshape(-1, 4))]
                terms = []
                for assignments, group_probabilities in groups:
                    counts = torch.tensor([sum(int(index == expert) for index in assignments.flatten())
                                           for expert in range(4)], dtype=torch.float32)
                    frequencies = counts / assignments.numel()
                    terms.append(4 * (frequencies * group_probabilities.mean(0)).sum())
                expected = torch.stack(terms).mean() * 0.02
                torch.testing.assert_close(aux, expected)
                aux.backward()
                self.assertTrue(torch.isfinite(gate.weight.grad).all())
                self.assertGreater(gate.weight.grad.abs().sum().item(), 0)
                self.assertIsNone(gate.eval()(x)[2])

    def test_no_shared_expert_and_bfloat16_output(self):
        module = MOEFeedForward(self.config(n_shared_experts=0)).bfloat16().train()
        x = torch.randn(2, 3, 32).bfloat16().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output, aux = module(x)
            loss = output.float().square().mean() + aux
        self.assertEqual(output.dtype, x.dtype)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(module.gate.weight.grad).all())

    def test_checkpointing_preserves_model_aux_loss_and_gradients(self):
        torch.manual_seed(504)
        model = MindLM(self.config(gradient_checkpointing="off")).train()
        checkpointed = MindLM(self.config(gradient_checkpointing="all")).train()
        checkpointed.load_state_dict(model.state_dict())
        observed = []
        handles = [layer.feed_forward.register_forward_hook(lambda _module, _inputs, output: observed.append(output[1]))
                   for layer in model.layers]
        tokens, labels = torch.randint(67, (2, 5)), torch.randint(67, (2, 5))
        expected = model(input_ids=tokens, labels=labels)
        for handle in handles:
            handle.remove()
        torch.testing.assert_close(expected.aux_loss, torch.stack(observed).mean())
        torch.testing.assert_close(expected.loss,
            F.cross_entropy(expected.logits.flatten(0, 1), labels.flatten()) + expected.aux_loss)
        hidden_only = model(input_ids=tokens, return_logits=False)
        torch.testing.assert_close(hidden_only.aux_loss, expected.aux_loss)
        actual = checkpointed(input_ids=tokens, labels=labels)
        torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=0)
        expected.loss.backward()
        actual.loss.backward()
        for (name, parameter), (_, reference) in zip(checkpointed.named_parameters(), model.named_parameters()):
            with self.subTest(parameter=name):
                if reference.grad is None:
                    self.assertIsNone(parameter.grad)
                else:
                    torch.testing.assert_close(parameter.grad, reference.grad, rtol=3e-5, atol=2e-6)

    def test_config_and_weights_round_trip_preserves_cached_inference(self):
        torch.manual_seed(505)
        model = MindLM(self.config()).eval()
        buffer = io.BytesIO()
        torch.save({"config": model.config.to_dict(), "model": model.state_dict()}, buffer)
        buffer.seek(0)
        payload = torch.load(buffer, weights_only=True)
        restored = MindLM(MindLMConfig.from_dict(payload["config"])).eval()
        restored.load_state_dict(payload["model"])
        tokens = torch.randint(67, (2, 6))
        with torch.no_grad():
            expected = model(input_ids=tokens)
            actual = restored(input_ids=tokens)
            prefix = restored(input_ids=tokens[:, :4], use_cache=True)
            suffix = restored(input_ids=tokens[:, 4:], past_key_values=prefix.past_key_values, use_cache=True)
        self.assertIsNone(actual.aux_loss)
        self.assertIs(restored.output.weight, restored.tok_embeddings.weight)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
        torch.testing.assert_close(suffix.logits, expected.logits[:, 4:], rtol=3e-5, atol=2e-6)


class GatedDeltaRuleTest(unittest.TestCase):
    def test_delta_correction_overwrites_repeated_association(self):
        module = GatedDeltaNet(small_config())
        q = torch.tensor([[[[1., 0.]], [[1., 0.]]]])
        value = torch.ones(1, 2, 1, 1)
        gate = torch.zeros(1, 2, 1)
        beta = torch.ones_like(gate)
        actual = module.gated_delta_rule_attention(q, q, value, gate, beta)
        torch.testing.assert_close(actual.flatten(), torch.tensor([1, 1]) / math.sqrt(2), rtol=0, atol=2e-6)

    def test_full_gdr_output_state_and_all_input_gradients_match_affine_oracle(self):
        torch.manual_seed(405)
        module = GatedDeltaNet(small_config())
        shapes = [(1, 5, 2, 3), (1, 5, 2, 3), (1, 5, 2, 2), (1, 5, 2), (1, 5, 2), (1, 2, 3, 2)]
        source = [torch.randn(shape) for shape in shapes]
        source[3] = -source[3].abs() - 0.1
        source[4] = source[4].sigmoid()
        actual_inputs = [value.clone().requires_grad_() for value in source]
        references = [value.double().requires_grad_() for value in source]
        actual, actual_state = module.gated_delta_rule_attention(
            *actual_inputs[:5], chunk_size=2, initial_state=actual_inputs[5], return_state=True,
        )
        q, k, v, g, beta, state = references
        q = q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        expected = []
        for t in range(q.shape[1]):
            key = k[:, t].unsqueeze(-1)
            transition = g[:, t].exp()[..., None, None] * (
                torch.eye(q.shape[-1], dtype=torch.double) - beta[:, t, :, None, None] * (key @ key.transpose(-2, -1)))
            state = transition @ state + beta[:, t, :, None, None] * (key @ v[:, t].unsqueeze(-2))
            expected.append((q[:, t].unsqueeze(-2) @ state).squeeze(-2) / math.sqrt(q.shape[-1]))
        expected = torch.stack(expected, dim=1)
        torch.testing.assert_close(actual.double(), expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual_state.double(), state, rtol=1e-5, atol=1e-6)
        output_weights = torch.randn_like(actual)
        state_weights = torch.randn_like(actual_state)
        actual_grads = torch.autograd.grad((actual * output_weights).sum() + (actual_state * state_weights).sum(), actual_inputs)
        reference_grads = torch.autograd.grad((expected * output_weights).sum() + (state * state_weights).sum(), references)
        for name, actual_grad, reference in zip(("q", "k", "v", "g", "beta", "initial_state"), actual_grads, reference_grads):
            with self.subTest(gradient=name):
                torch.testing.assert_close(actual_grad.double(), reference, rtol=1e-4, atol=2e-6)

    def test_bfloat16_full_rule_normalizes_in_fp32_before_cast(self):
        torch.manual_seed(406)
        module = GatedDeltaNet(small_config())
        q = torch.randn(1, 1, 2, 64).bfloat16()
        k = torch.randn_like(q)
        value = torch.randn(1, 1, 2, 3).bfloat16()
        beta = torch.ones(1, 1, 2)
        actual = module.gated_delta_rule_attention(q, k, value, torch.zeros_like(beta), beta)
        q_norm = l2norm(q.float()).bfloat16().float()
        k_norm = l2norm(k.float()).bfloat16().float()
        expected = ((q_norm * k_norm).sum(-1, keepdim=True) * value.float() / 8).bfloat16()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_complete_gated_delta_rule_matches_token_recurrence_and_backpropagates(self):
        config = small_config(dim=16, vocab_size=32, max_seq_len=12, hidden_dim=32)
        module = GatedDeltaNet(config).double()
        batch, length = 2, 5
        heads, dim = module.num_v_heads, module.head_v_dim
        query = torch.randn(batch, length, heads, dim, dtype=torch.float64, requires_grad=True)
        key = torch.randn_like(query, requires_grad=True)
        value = torch.randn(batch, length, heads, dim, dtype=torch.float64, requires_grad=True)
        g = -torch.rand(batch, length, heads, dtype=torch.float64)
        beta = torch.rand(batch, length, heads, dtype=torch.float64)

        actual = module.gated_delta_rule_attention(query, key, value, g, beta, chunk_size=2)

        q_ref = l2norm(query.transpose(1, 2), dim=-1) * (dim ** -0.5)
        k_ref = l2norm(key.transpose(1, 2), dim=-1)
        v_ref = value.transpose(1, 2)
        g_ref = g.transpose(1, 2)
        b_ref = beta.transpose(1, 2)
        state = torch.zeros(batch, heads, dim, dim, dtype=torch.float64)
        expected = []
        for t in range(length):
            state = state * torch.exp(g_ref[:, :, t]).unsqueeze(-1).unsqueeze(-1)
            predicted = torch.einsum("bhd,bhdv->bhv", k_ref[:, :, t], state)
            residual = b_ref[:, :, t].unsqueeze(-1) * (v_ref[:, :, t] - predicted)
            state = state + k_ref[:, :, t].unsqueeze(-1) * residual.unsqueeze(-2)
            expected.append(torch.einsum("bhd,bhdv->bhv", q_ref[:, :, t], state))
        expected = torch.stack(expected, dim=2).transpose(1, 2)

        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
        actual.sum().backward()
        self.assertTrue(torch.isfinite(query.grad).all())
        self.assertTrue(torch.isfinite(key.grad).all())
        self.assertTrue(torch.isfinite(value.grad).all())

        first, state = module.gated_delta_rule_attention(
            query.detach()[:, :3], key.detach()[:, :3], value.detach()[:, :3],
            g[:, :3], beta[:, :3], chunk_size=2, return_state=True,
        )
        second = module.gated_delta_rule_attention(
            query.detach()[:, 3:], key.detach()[:, 3:], value.detach()[:, 3:],
            g[:, 3:], beta[:, 3:], initial_state=state, chunk_size=2,
        )
        torch.testing.assert_close(torch.cat((first, second), dim=1), actual.detach())


class AttentionBackendTest(unittest.TestCase):
    def test_cpu_uses_reference_and_sdpa_even_with_explicit_cuda_backends(self):
        model = MindLM(small_config(linear_attn_backend="fla", attention_backend="flash_attn_4")).eval()
        with mock.patch.object(modeling_mindlm, "_fla_chunk_gdr", side_effect=AssertionError("no FLA on CPU")), \
                mock.patch.object(modeling_mindlm, "_flash_attn_4", side_effect=AssertionError("no FA4 on CPU")):
            actual = model(input_ids=torch.randint(67, (2, 7))).logits
        self.assertTrue(torch.isfinite(actual).all())
        self.assertEqual(model.layers[1].attention._select_backend(torch.device("cpu")), "reference")

    def test_explicit_fla_requires_dependency_on_cuda(self):
        module = GatedDeltaNet(small_config(linear_attn_backend="fla"))
        with mock.patch.object(modeling_mindlm, "_fla_chunk_gdr", None):
            with self.assertRaisesRegex(RuntimeError, "requires flash-linear-attention"):
                module._select_backend(torch.device("cuda"))
        with mock.patch.object(modeling_mindlm, "_fla_chunk_gdr", mock.Mock()):
            self.assertEqual(module._select_backend(torch.device("cuda")), "fla")
        self.assertEqual(module._select_backend(torch.device("cpu")), "reference")

    def test_fa4_forward_passes_native_gqa_and_unpacks_tuple(self):
        config = small_config(dim=48, n_heads=12, n_kv_heads=3, attention_backend="flash_attn_4")
        module = Attention(config).bfloat16().eval()
        x = torch.randn(2, 7, 48).bfloat16()
        observed = {}

        def fake_fa4(q, k, v, **kwargs):
            observed.update(q=tuple(q.shape), k=tuple(k.shape), v=tuple(v.shape), **kwargs)
            out = F.scaled_dot_product_attention(q.transpose(1, 2),
                k.repeat_interleave(4, dim=2).transpose(1, 2),
                v.repeat_interleave(4, dim=2).transpose(1, 2), is_causal=True)
            return out.transpose(1, 2), torch.empty(0)

        with mock.patch.object(modeling_mindlm, "_flash_attn_4", side_effect=fake_fa4), \
                mock.patch.object(torch.Tensor, "is_cuda", new_callable=mock.PropertyMock, return_value=True):
            actual = module(x, None)
        self.assertEqual(observed, {"q": (2, 7, 12, 4), "k": (2, 7, 3, 4), "v": (2, 7, 3, 4), "causal": True})
        module.attention_backend = "sdpa"
        torch.testing.assert_close(actual, module(x, None))

    def test_fa4_rejects_missing_dependency_and_training_dropout(self):
        module = Attention(small_config(attention_backend="flash_attn_4", dropout=0.1)).train()
        q = torch.ones(1, 2, 4, 8, dtype=torch.bfloat16)
        with mock.patch.object(modeling_mindlm, "_flash_attn_4", None):
            with self.assertRaisesRegex(RuntimeError, "requires flash_attn.cute"):
                module._flash_attention(q, q, q)
        with mock.patch.object(modeling_mindlm, "_flash_attn_4", mock.Mock()):
            with self.assertRaisesRegex(ValueError, "nonzero attention dropout"):
                module._flash_attention(q, q, q)

    def test_fla_adapter_receives_the_configured_chunk_size(self):
        config = small_config(dim=16, vocab_size=32, max_seq_len=12, hidden_dim=32)
        config.linear_attn_chunk_size = 32
        module = GatedDeltaNet(config)
        shape = (1, 3, module.num_v_heads, module.head_v_dim)
        query = torch.randn(shape)
        key = torch.randn(shape)
        value = torch.randn(shape)
        g = -torch.rand(shape[:-1])
        beta = torch.rand(shape[:-1])
        received = {}

        def fake_fla(q, k, v, gate, beta_value, **kwargs):
            received.update(kwargs)
            return q, None

        with mock.patch.object(modeling_mindlm, "_fla_chunk_gdr", fake_fla):
            output = module.gated_delta_rule_fla(query, key, value, g, beta)

        self.assertEqual(tuple(output.shape), shape)
        self.assertEqual(received["chunk_size"], 32)
        self.assertTrue(received["use_qk_l2norm_in_kernel"])


class QKNormTest(unittest.TestCase):
    def test_qknorm_named_config_matches_03b_qwentk_except_flag(self):
        base = load_config("mindlm_0.3b_qwentk")
        qk = load_config("mindlm_0.3b_qwentk_qknorm")
        self.assertEqual(set(qk.keys()) - set(base.keys()), {"use_qk_norm"})
        self.assertTrue(qk["use_qk_norm"])
        for key, value in base.items():
            self.assertEqual(qk[key], value, f"mismatch on {key}")

    def test_qknorm_named_7b_a1b_config_and_hybrid_moe_layer_targeting(self):
        base = load_config("mindlm_7b_a1b_qwentk")
        qk = load_config("mindlm_7b_a1b_qwentk_qknorm")
        self.assertEqual(set(qk.keys()) - set(base.keys()), {"use_qk_norm"})
        self.assertTrue(qk["use_qk_norm"])
        for key, value in base.items():
            if key == "model_name":
                self.assertEqual(qk[key], "MindLM-7B-A1B-QwenTK-QKNorm")
            else:
                self.assertEqual(qk[key], value, f"mismatch on {key}")
        self.assertEqual(qk["layer_types"].count("attention"), 6)
        self.assertEqual(qk["layer_types"].count("linear_attention"), 18)

        # In a hybrid GDN + GQA model, QK-Norm attaches only to standard Attention layers.
        cfg = small_config(
            dim=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            linear_attn_heads=2,
            use_qk_norm=True,
            layer_types=["linear_attention", "attention"],
        )
        model = MindLM(cfg).train()
        self.assertIsInstance(model.layers[0].attention, GatedDeltaNet)
        self.assertFalse(hasattr(model.layers[0].attention, "q_norm"))
        self.assertIsInstance(model.layers[1].attention, Attention)
        self.assertIsInstance(model.layers[1].attention.q_norm, modeling_mindlm.RMSNorm)
        self.assertIsInstance(model.layers[1].attention.k_norm, modeling_mindlm.RMSNorm)
        x = torch.randint(0, cfg.vocab_size, (2, 6))
        out = model(input_ids=x)
        loss = F.cross_entropy(out.logits[:, :-1].reshape(-1, cfg.vocab_size), x[:, 1:].reshape(-1))
        loss.backward()
        self.assertTrue(torch.isfinite(model.layers[1].attention.q_norm.weight.grad).all())
        self.assertTrue(torch.isfinite(model.layers[1].attention.k_norm.weight.grad).all())

    def test_legacy_config_omits_default_use_qk_norm_from_to_dict(self):
        cfg = MindLMConfig(**load_config("mindlm_0.3b_qwentk"))
        self.assertFalse(cfg.use_qk_norm)
        serialized = cfg.to_dict()
        self.assertNotIn("use_qk_norm", serialized)
        restored = MindLMConfig.from_dict(serialized)
        self.assertFalse(restored.use_qk_norm)
        model = MindLM(small_config(layer_types=["attention", "attention"]))
        self.assertIsNone(model.layers[0].attention.q_norm)
        self.assertIsNone(model.layers[0].attention.k_norm)
        self.assertFalse(any("q_norm" in k or "k_norm" in k for k in model.state_dict()))

    def test_qknorm_rejects_non_bool(self):
        with self.assertRaisesRegex(ValueError, "use_qk_norm must be a boolean"):
            small_config(use_qk_norm=1)

    def test_qknorm_applies_per_head_rmsnorm_before_rope_and_trains_and_roundtrips(self):
        import tempfile

        torch.manual_seed(77)
        cfg = small_config(
            dim=32,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            norm_eps=1e-5,
            use_qk_norm=True,
            layer_types=["attention", "attention"],
        )
        self.assertTrue(cfg.to_dict()["use_qk_norm"])
        model = MindLM(cfg).train()
        attn = model.layers[0].attention
        self.assertIsInstance(attn.q_norm, modeling_mindlm.RMSNorm)
        self.assertIsInstance(attn.k_norm, modeling_mindlm.RMSNorm)
        self.assertEqual(tuple(attn.q_norm.weight.shape), (8,))
        self.assertEqual(tuple(attn.k_norm.weight.shape), (8,))
        self.assertEqual(attn.q_norm.eps, 1e-5)
        self.assertEqual(attn.k_norm.eps, 1e-5)
        torch.testing.assert_close(attn.q_norm.weight, torch.ones(8))
        torch.testing.assert_close(attn.k_norm.weight, torch.ones(8))

        # Verify exact numerical equivalence: QK-Norm strictly before RoPE.
        x = torch.randn(2, 6, 32)
        pos_cis = modeling_mindlm.precompute_rope_cos_sin(8, 6)
        actual = attn(x, pos_cis)
        xq = attn.wq(x).view(2, 6, 4, 8)
        xk = attn.wk(x).view(2, 6, 2, 8)
        xv = attn.wv(x).view(2, 6, 2, 8)
        xq = attn.q_norm(xq)
        xk = attn.k_norm(xk)
        xq, xk = modeling_mindlm.apply_rotary_emb(xq, xk, pos_cis)
        xk = modeling_mindlm.repeat_kv(xk, 2).transpose(1, 2)
        xv = modeling_mindlm.repeat_kv(xv, 2).transpose(1, 2)
        ref = F.scaled_dot_product_attention(xq.transpose(1, 2), xk, xv, is_causal=True)
        ref = attn.wo(ref.transpose(1, 2).contiguous().view(2, 6, 32))
        torch.testing.assert_close(actual, ref)

        # Verify backward updates q_norm / k_norm weights cleanly.
        input_ids = torch.randint(0, cfg.vocab_size, (2, 6))
        out = model(input_ids=input_ids)
        loss = F.cross_entropy(out.logits[:, :-1].reshape(-1, cfg.vocab_size), input_ids[:, 1:].reshape(-1))
        loss.backward()
        for layer in model.layers:
            self.assertIsNotNone(layer.attention.q_norm.weight.grad)
            self.assertIsNotNone(layer.attention.k_norm.weight.grad)
            self.assertTrue(torch.isfinite(layer.attention.q_norm.weight.grad).all())
            self.assertTrue(torch.isfinite(layer.attention.k_norm.weight.grad).all())
            self.assertGreater(layer.attention.q_norm.weight.grad.abs().sum().item(), 0.0)
            self.assertGreater(layer.attention.k_norm.weight.grad.abs().sum().item(), 0.0)

        # Verify KV-cache decoding parity and HF save/reload round-trip.
        model.eval()
        with torch.no_grad():
            full = model(input_ids=input_ids).logits
            prefill = model(input_ids=input_ids[:, :4], use_cache=True)
            step = model(input_ids=input_ids[:, 4:], past_key_values=prefill.past_key_values, use_cache=True)
            torch.testing.assert_close(step.logits, full[:, 4:], atol=1e-5, rtol=1e-5)

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir)
            reloaded = MindLM.from_pretrained(tmpdir).eval()
            self.assertTrue(reloaded.config.use_qk_norm)
            self.assertIsInstance(reloaded.layers[0].attention.q_norm, modeling_mindlm.RMSNorm)
            with torch.no_grad():
                torch.testing.assert_close(reloaded(input_ids=input_ids).logits, full, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
