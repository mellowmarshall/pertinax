from __future__ import annotations

import contextlib
import copy
import json
import itertools
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_v6
import torch
import torch.nn.functional as F
from torch.cuda import tunable

import rocm_guard as guard
import train_v6_set as trainer
from candidate_norm import default_model_dir, default_train_dir
from prep_v6_data import row_cands, row_targets
from qwen_list_model import read_rows
from rocm_env import HIP_ALLOC_CONF, SAFETY_ENV, apply_rocm_gpu_safety_env, check_rocm_env, vram_fraction
from rocm_replay import configure_rocm_tunableop, read_rocblas_replay
from rocm_train_ops import build_adamw, configure_encoder, set_loss_batched
from set_batches import forward_rows
from set_model import chunk_ends, collate_pairs, format_pairs, right_padded_lengths
from set_serve import SetRunner

CPU = torch.device("cpu")
CUDA = torch.device("cuda:0")
TRAIN = default_train_dir()
MODELS = default_model_dir()
BUNDLE = TRAIN / "bundles" / "gte149m-set-v6b-full-s42"
VALIDATORS = {"PT_VERSION": "2.9.1", "GCN_ARCH_NAME": "gfx1030", "HIP_VERSION": "604", "ROCBLAS_VERSION": "4.4.1.f08d23e3", "HIPBLASLT_VERSION": "1201-65cf3183"}
KEY = ("GemmTunableOp_Half_TN", "tn_3072_960_1024_ld_1024_1024_3072")
SOLUTION = "Gemm_Rocblas_1086327003"
HEADERS = "".join(f"Validator,{k},{v}\n" for k, v in VALIDATORS.items())
GEMM = f"{KEY[0]},{KEY[1]},{SOLUTION},0.212051\n"


class TestPreflight(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        for name in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "MRP_ROCM_PREFERRED_BLAS"):
            os.environ.pop(name, None)
        apply_rocm_gpu_safety_env()

    def test_entrypoints_lock_before_torch(self):
        source = """
import os,sys
def trace(event, args):
    if event == 'import' and args[0] == 'torch':
        assert all(os.environ.get(k)=='0' for k in ('TORCH_BLAS_PREFER_HIPBLASLT','PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED','PYTORCH_TUNABLEOP_TUNING','PYTORCH_ROCM_FUSED_SDPA'))
        assert os.environ.get('PYTORCH_HIP_ALLOC_CONF')=='max_split_size_mb:128,garbage_collection_threshold:0.6'
        assert 'PYTORCH_TUNABLEOP_FILENAME' not in os.environ
        print('guarded')
        raise SystemExit(0)
sys.addaudithook(trace)
__import__(sys.argv[1])
raise SystemExit(1)
"""
        env = dict(os.environ)
        env.update({k: "1" for k in SAFETY_ENV})
        env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", PYTORCH_TUNABLEOP_FILENAME="inherited.csv")
        for module in ("train_v6_set", "eval_v6", "pick_service"):
            p = subprocess.run([sys.executable, "-B", "-c", source, module], cwd=Path(__file__).parent, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual((p.returncode, p.stdout.strip()), (0, "guarded"), p.stderr)

    def test_allocator_aliases_and_blas_overrides(self):
        for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "MRP_ROCM_PREFERRED_BLAS", *SAFETY_ENV):
            with mock.patch.dict(os.environ, {key: "hipblaslt"}):
                with self.assertRaises(RuntimeError):
                    check_rocm_env()
        self.assertEqual(os.environ["PYTORCH_HIP_ALLOC_CONF"], HIP_ALLOC_CONF)
        check_rocm_env()

    def test_vram_fraction_cannot_disable_the_cap(self):
        for v in (float("inf"), -float("inf"), float("nan"), "1", 0, -1, 1.1):
            with self.assertRaises(ValueError):
                vram_fraction(v)
        self.assertEqual(vram_fraction("0.65"), 0.65)

    def test_cpu_never_probes_kfd_or_gpu(self):
        with mock.patch.object(guard, "inspect_kfd_queues", side_effect=AssertionError), mock.patch.object(torch.cuda, "set_device", side_effect=AssertionError):
            self.assertIsNone(guard.rocm_preflight(CPU))
            self.assertEqual(guard.resolve_amp_mode(CPU, "auto"), "fp32")
            with self.assertRaises(ValueError):
                configure_encoder(None, CPU, "fp32", True, False)
            with self.assertRaises(ValueError):
                guard.rocm_preflight(CPU, tunableop_csv=Path(__file__))

    def test_masked_hip_device_never_probes_driver_or_kfd(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(torch.version, "hip", "6.4"))
            stack.enter_context(mock.patch.object(guard, "inspect_kfd_queues", side_effect=AssertionError))
            stack.enter_context(mock.patch.object(torch.cuda, "is_available", side_effect=AssertionError))
            stack.enter_context(mock.patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": ""}))
            self.assertEqual(guard.resolve_training_device("cuda:0"), CPU)
            self.assertEqual(guard.resolve_training_device("cpu"), CPU)

    def test_rdna2_blocks_bf16_even_when_torch_advertises_support(self):
        with mock.patch.object(torch.version, "hip", "6.4"), mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True):
            with mock.patch.object(torch.cuda, "get_device_properties", return_value=mock.Mock(gcnArchName="gfx1030:sramecc-")):
                self.assertEqual(guard.resolve_amp_mode(CUDA, "auto"), "fp16")
                self.assertEqual(guard.resolve_amp_mode(CUDA, "fp32"), "fp32")
                with self.assertRaisesRegex(ValueError, "RDNA2"):
                    guard.resolve_amp_mode(CUDA, "bf16")

    def test_desktop_cap_order_queue_failure_and_readback(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(torch.version, "hip", "6.4"))
            kfd = stack.enter_context(mock.patch.object(guard, "inspect_kfd_queues", return_value=(5, {})))
            mocks = {}
            for obj, names in ((torch.cuda, ("set_device", "set_per_process_memory_fraction", "get_per_process_memory_fraction", "empty_cache")),
                               (guard, ("assert_rocm_blas_safe", "apply_hip_sdpa_guard", "configure_rocm_tunableop"))):
                for name in names:
                    mocks[name] = stack.enter_context(mock.patch.object(obj, name))
            with self.assertRaisesRegex(RuntimeError, "KFD"):
                guard.rocm_preflight(CUDA)
            mocks["set_device"].assert_not_called()
            kfd.return_value = 4, {}
            mocks["get_per_process_memory_fraction"].return_value = 1.0
            with self.assertRaisesRegex(RuntimeError, "limit mismatch"):
                guard.rocm_preflight(CUDA)
            mocks["configure_rocm_tunableop"].assert_not_called()
            mocks["get_per_process_memory_fraction"].return_value = 0.65
            guard.rocm_preflight(CUDA)
            mocks["set_per_process_memory_fraction"].assert_called_with(0.65, CUDA)
            mocks["assert_rocm_blas_safe"].assert_called_once_with(CUDA)
            mocks["apply_hip_sdpa_guard"].assert_called_once_with(CUDA)
            mocks["empty_cache"].assert_called_once()

    def test_blas_assertion_compares_the_exact_enum(self):
        enum = type("Backend", (), {"Cublas": 1, "Cublaslt": 2})
        with mock.patch.object(torch.version, "hip", "6.4"), mock.patch.object(torch._C, "_BlasBackend", enum, create=True):
            with mock.patch.object(torch.backends.cuda, "preferred_blas_library", return_value=enum.Cublaslt) as lib:
                with self.assertRaisesRegex(RuntimeError, "hipBLAS"):
                    guard.assert_rocm_blas_safe(CUDA)
                lib.return_value = enum.Cublas
                guard.assert_rocm_blas_safe(CUDA)
                self.assertEqual(lib.call_args_list, [mock.call("hipblas"), mock.call()] * 2)

    def test_checkpointed_mode_preserves_layer_calls(self):
        with mock.patch.object(torch.version, "hip", "6.4"), mock.patch("rocm_train_ops.patch_modernbert_triton") as patch:
            for ckpt in (True, False):
                result = configure_encoder(None, CUDA, "fp16", True, ckpt)
                patch.assert_called_with(None, fused_ops=not ckpt)
                self.assertEqual(result, "triton_flash_checkpointed" if ckpt else "triton_flash_fused")

    def test_train_eval_flags_and_cpu_guard(self):
        out = tempfile.TemporaryDirectory()
        self.addCleanup(out.cleanup)
        args = trainer.parse_args(["--out-dir", out.name, "--full-ft", "--triton-train", "--grad-ckpt", "--tight-buckets", "--save-eval-ema", "--select-metric", "s"])
        self.assertEqual((args.vram_frac, args.triton_train, args.grad_ckpt, args.save_eval_ema, args.select_metric), (0.65, True, True, True, "s"))
        with self.assertRaisesRegex(ValueError, "ROCm"):
            trainer.main(["--out-dir", out.name, "--device", "cpu", "--full-ft", "--triton-train"])
        with mock.patch.object(torch.version, "hip", "6.4"), mock.patch.object(sys, "argv", [
            "eval_v6.py", "--set-bundles", str(BUNDLE), "--clean-select", "--triton", "--out-dir", str(TRAIN),
        ]):
            args = eval_v6.parse_args()
            self.assertEqual((args.triton, args.vram_frac, args.sealed), (True, 0.65, False))

    def test_picker_engine_set_cohosted_vs_standalone_preflight(self):
        import threading
        import pick_service

        runner = mock.Mock(bundle_id="b", bundle_mode="set", model_name="ettin-400m-set")
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(pick_service, "is_listwise_bundle", return_value=False))
            stack.enter_context(mock.patch.object(pick_service, "is_pointwise_bundle", return_value=False))
            stack.enter_context(mock.patch.object(pick_service, "is_set_bundle", return_value=True))
            set_runner = stack.enter_context(mock.patch.object(pick_service, "SetRunner", return_value=runner))
            preflight = stack.enter_context(mock.patch.object(pick_service, "rocm_preflight"))
            blas = stack.enter_context(mock.patch.object(pick_service, "assert_rocm_blas_safe"))
            stack.enter_context(mock.patch.object(torch.cuda, "empty_cache"))
            inited = stack.enter_context(mock.patch.object(torch.cuda, "is_initialized", return_value=True))

            pick_service.PickerEngine(threading.Lock(), device="cuda:0", bundle_dir=BUNDLE)
            blas.assert_called_once_with(CUDA)
            preflight.assert_not_called()
            self.assertTrue(set_runner.call_args.kwargs["tight_buckets"])

            blas.reset_mock()
            preflight.reset_mock()
            set_runner.reset_mock()
            inited.return_value = False
            pick_service.PickerEngine(threading.Lock(), device="cuda:0", bundle_dir=BUNDLE)
            preflight.assert_called_once_with(CUDA)
            blas.assert_not_called()
            self.assertTrue(set_runner.call_args.kwargs["tight_buckets"])


class TestRocblasReplay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "stack0.csv"
        self.path.write_text(HEADERS + GEMM)

    def test_can_parse_real_rocblas_solution_and_version_metadata(self):
        self.assertEqual(read_rocblas_replay(self.path), (VALIDATORS, {KEY: SOLUTION}))
        with self.assertRaisesRegex(ValueError, "requires ROCm"):
            configure_rocm_tunableop(self.path, CPU)
        self.assertIsNone(configure_rocm_tunableop(None, CPU))

    def test_fail_closed_before_loading(self):
        for contents in ("", HEADERS, GEMM, HEADERS + GEMM * 2, HEADERS + GEMM.replace(SOLUTION, "Other"),
                         HEADERS + GEMM.replace(SOLUTION, "Gemm_Hipblaslt_1219"), HEADERS + GEMM.replace(SOLUTION, "gEmM_hIpBlAsLt_9")):
            self.path.write_text(contents)
            with self.assertRaises(ValueError):
                configure_rocm_tunableop(self.path, CPU)
        with self.assertRaises(FileNotFoundError):
            configure_rocm_tunableop(self.path.with_suffix(".absent"), CPU)

    @unittest.skipUnless(hasattr(tunable, "write_file_on_exit"), "ROCm TunableOp API unavailable in this PyTorch build")
    def test_no_csv_disarms_inherited_replay_and_live_search(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(torch.version, "hip", "6.4"))
            controls = [stack.enter_context(mock.patch.object(tunable, n)) for n in ("write_file_on_exit", "enable", "tuning_enable", "record_untuned_enable")]
            enabled = stack.enter_context(mock.patch.object(tunable, "is_enabled", return_value=False))
            self.assertIsNone(configure_rocm_tunableop(None, CUDA))
            for control in controls:
                control.assert_called_once_with(False)
            enabled.return_value = True
            with self.assertRaisesRegex(RuntimeError, "inherited"):
                configure_rocm_tunableop(None, CUDA)

    @unittest.skipUnless(hasattr(tunable, "write_file_on_exit"), "ROCm TunableOp API unavailable in this PyTorch build")
    def test_runtime_checks_and_no_persistent_writeback(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(torch.version, "hip", "6.4"))
            stack.enter_context(mock.patch("rocm_replay.check_rocm_env"))
            ops = {}
            for name in ("enable", "tuning_enable", "record_untuned_enable", "write_file_on_exit", "set_filename", "get_validators", "read_file",
                         "is_enabled", "tuning_is_enabled", "record_untuned_is_enabled", "get_results"):
                ops[name] = stack.enter_context(mock.patch.object(tunable, name))
            for name, val in dict(get_validators=VALIDATORS, read_file=True, is_enabled=True, tuning_is_enabled=False,
                                  record_untuned_is_enabled=False, get_results=[(*KEY, SOLUTION, 0.212051)]).items():
                ops[name].return_value = val
            self.assertEqual(configure_rocm_tunableop(self.path, CUDA), str(self.path))
            ops["set_filename"].assert_called_with(str(self.path), insert_device_ordinal=False)
            for name in ("tuning_enable", "record_untuned_enable", "write_file_on_exit"):
                ops[name].assert_called_once_with(False)
            for name, bad in (("get_validators", {}), ("read_file", False), ("is_enabled", False), ("tuning_is_enabled", True),
                              ("record_untuned_is_enabled", True), ("get_results", [(*KEY, "Gemm_Hipblaslt_1219", 0.0)])):
                old = ops[name].return_value
                ops[name].return_value = bad
                with self.assertRaises(RuntimeError):
                    configure_rocm_tunableop(self.path, CUDA)
                ops["enable"].assert_called_with(False)
                ops[name].return_value = old


class TestPairBoundaries(unittest.TestCase):
    def test_mask_validation_rejects_unsafe_shapes_and_holes(self):
        for value in ([[1, 0, 1]], [[1, 2, 0]], [[0, 0]], [[0, 1]], [[1], [0]], [1, 1], [[]]):
            with self.assertRaises(ValueError):
                right_padded_lengths(torch.tensor(value))
        mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.long)
        self.assertEqual(right_padded_lengths(mask).tolist(), [2, 1])
        self.assertEqual(right_padded_lengths(mask.bool()).dtype, torch.int32)

    def test_geglu_saturates_before_cast_and_matches_safe_derivative(self):
        wi = torch.tensor([[300., 10., 300., -300., 3., 300.]], dtype=torch.float16, requires_grad=True)
        ref = guard.safe_geglu(wi, F.gelu)
        seen = []

        def fused(w):
            seen.append(w.dtype)
            a, b = w.chunk(2, -1)
            return F.gelu(a) * b

        got = guard.safe_geglu(wi, F.gelu, fused)
        self.assertEqual(seen, [torch.float32])
        self.assertEqual(got.tolist(), [[-60000., 30., 60000.]])
        self.assertTrue(torch.equal(got, ref))
        self.assertTrue(torch.equal(torch.autograd.grad(got.sum(), wi)[0], torch.autograd.grad(ref.sum(), wi)[0]))
        self.assertTrue(torch.isfinite(guard.safe_geglu(wi.float(), F.gelu, fused)).all())
        self.assertEqual(len(seen), 1)

    def test_optimizer_stays_compatible_without_enabling_fused_on_cpu(self):
        p = torch.nn.Parameter(torch.ones(2))
        for mode in ("auto", "foreach"):
            opt = build_adamw([{"params": [p]}], CPU, mode)
            self.assertFalse(opt.defaults["fused"])
            self.assertEqual(opt.defaults["eps"], 1e-6)
        with self.assertRaises(ValueError):
            build_adamw([{"params": [p]}], CPU, "fused")

    def test_ema_cpu_offload_matches_default(self):
        m_a = torch.nn.Linear(4, 2)
        m_b = copy.deepcopy(m_a)
        ema_a = trainer.Ema(m_a, 0.9)
        ema_b = trainer.Ema(m_b, 0.9, offload_cpu=True)
        self.assertTrue(all(t.device.type == "cpu" for t in ema_b.shadow.values()))
        with torch.no_grad():
            for m in (m_a, m_b):
                m.weight.add_(0.5)
        ema_a.update(m_a)
        ema_b.update(m_b)
        for k in ema_a.shadow:
            torch.testing.assert_close(ema_b.shadow[k], ema_a.shadow[k])
        with ema_b.swapped(m_b), ema_a.swapped(m_a):
            torch.testing.assert_close(m_b.weight, m_a.weight)
        torch.testing.assert_close(m_b.weight, m_a.weight)
        state = ema_b.state()
        ema_c = trainer.Ema(copy.deepcopy(m_b), 0.9, offload_cpu=True)
        ema_c.load(state)
        self.assertEqual(ema_c.updates, ema_a.updates)
        for k in ema_a.shadow:
            torch.testing.assert_close(ema_c.shadow[k], ema_a.shadow[k])


@unittest.skipUnless((BUNDLE / "set_config.json").is_file() and (TRAIN / "normalized" / "v6b_train_mix.jsonl").is_file(), "local v6b data and GTE bundle required")
class TestRealSetBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.runner = SetRunner(BUNDLE, MODELS, "cpu", False)
        cls.cases = [eval_v6.as_case(r, "clean_select") for r in read_rows(TRAIN / "normalized" / eval_v6.DEV_FILES["clean_select"])[:10]]
        cls.case = max(cls.cases, key=lambda c: len(c.texts))
        with (TRAIN / "normalized" / "v6b_train_mix.jsonl").open(encoding="utf-8") as f:
            sample = [json.loads(x) for x in itertools.islice(f, 256)]
        cls.rows = [
            next(r for r in sample if r["absent"]),
            next(r for r in sample if sum(p > 0 for p in row_targets(r)[0]) > 1),
            next(r for r in sample if not r["absent"]),
        ]

    def test_real_chunk_plan_and_restore(self):
        r = self.runner
        pairs = [p for c in self.cases for p in format_pairs(c.query, c.texts, r.specials, r.model.cfg, None, c.verb)]
        expected = r.tok(pairs, padding=False, truncation=True, max_length=256, split_special_tokens=True)["input_ids"]
        lens = sorted(map(len, expected))
        for tight in (True, False):
            chunks, restore = collate_pairs(pairs, r.tok, 256, 16, tight_buckets=tight, max_chunk_tokens=384)
            got = []
            for ids, mask in chunks:
                self.assertLessEqual(ids.numel(), 384)
                self.assertLessEqual(len(ids), 16)
                got.extend(x[:n].tolist() for x, n in zip(ids, right_padded_lengths(mask).tolist()))
            self.assertEqual([got[i] for i in restore.tolist()], expected)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            chunk_ends(lens, 16, min(lens) - 1, True)
        self.assertEqual(chunk_ends([], 16), [])

    def test_retry_runs_fp32_with_masks_and_without_triton(self):
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        c, r = self.case, self.runner
        items = [(c.query, c.texts, None, c.verb)]
        model = copy.deepcopy(r.model)
        modules = mock.Mock(), mock.Mock()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(ALL_ATTENTION_FUNCTIONS._global_mapping))
            stack.enter_context(mock.patch.dict(ALL_MASK_ATTENTION_FUNCTIONS._global_mapping))
            stack.enter_context(mock.patch.object(guard, "_load_modernbert_kernels", return_value=modules))
            stack.enter_context(torch.no_grad())
            guard.patch_modernbert_fp16_safe(model.encoder)
            expected = forward_rows(model, items, r.tok, r.specials, CPU, 8)
            guard.patch_modernbert_triton(model.encoder, fused_ops=True)
            actual = forward_rows(model, items, r.tok, r.specials, CPU, 8, False)
            self.assertIs(ALL_MASK_ATTENTION_FUNCTIONS[model.encoder.config._attn_implementation], ALL_MASK_ATTENTION_FUNCTIONS["eager"])
            self.assertEqual(actual[0].dtype, torch.float32)
            self.assertEqual(actual[2:], expected[2:])
            torch.testing.assert_close(actual[:2], expected[:2], rtol=0, atol=0)
            modules[0].modernbert_triton_attention_forward.assert_not_called()
            modules[1].triton_packed_geglu.assert_not_called()
            modules[1].triton_qkv_rope.assert_not_called()

    def test_real_serving_permutation(self):
        c, r = self.case, self.runner
        prior = r.score(c.query, c.texts, c.verb, contextlib.nullcontext)
        original = r.pairs_per_chunk, r.tight_buckets
        try:
            r.pairs_per_chunk, r.tight_buckets = 5, True
            after = r.score(c.query, c.texts[::-1], c.verb, contextlib.nullcontext)
        finally:
            r.pairs_per_chunk, r.tight_buckets = original
        torch.testing.assert_close(torch.tensor(after[1][::-1]), torch.tensor(prior[1]), atol=2e-4, rtol=1e-5)

    def test_real_loss_and_gradients_match_for_absent_and_ambiguous_rows(self):
        r = self.runner
        items = [(x["query"], row_cands(x), x.get("within"), x["verb"]) for x in self.rows]
        with torch.no_grad():
            logits, base, sizes, _ = forward_rows(r.model, items, r.tok, r.specials, CPU, 16)
        logits.requires_grad_()
        base.requires_grad_()
        labels = [row_targets(x)[0] for x in self.rows]
        teachers = [torch.softmax(logits[i, :n + 1].detach(), dim=0).tolist() if i else None for i, n in enumerate(sizes)]
        for tw in (0.0, 0.7):
            parts = (logits, base, sizes, labels, teachers, [x["weight"] for x in self.rows], 0.15, tw, 1.2)
            ref, got = trainer.set_loss(*parts), set_loss_batched(*parts)
            torch.testing.assert_close(got, ref)
            expected = torch.autograd.grad(ref, (logits, base))
            actual = torch.autograd.grad(got, (logits, base))
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b)

    def test_real_checkpointed_overflow_replays_the_encoder_and_preserves_gradients(self):
        c, r = self.case, self.runner
        model = r.model
        originally = [p.requires_grad for p in model.parameters()]
        for p in model.parameters():
            p.requires_grad_(False)
        last = model.encoder.layers[-1].mlp.Wo.weight
        last.requires_grad_()
        pairs = format_pairs(c.query, c.texts, r.specials, model.cfg, None, c.verb)
        chunks, restore = collate_pairs(pairs, r.tok, 256, 5, tight_buckets=True, max_chunk_tokens=256)
        try:
            model.train()
            model.set_head.eval()
            model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            a = model(chunks, restore, [len(pairs)])[0]
            grad = torch.autograd.grad(a.sum(), last)[0]
            b = model(chunks, restore, [len(pairs)], checkpoint_chunks=True)[0]
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(grad, torch.autograd.grad(b.sum(), last)[0])
        finally:
            model.encoder.gradient_checkpointing_disable()
            model.eval()
            for p, value in zip(model.parameters(), originally):
                p.requires_grad_(value)


class TestAutoDeviceAndCpuInt8(unittest.TestCase):
    def test_rocm_desktop_available_checks_env_and_blocks_when_kfd_busy_without_touching_cuda(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0"}))
            stack.enter_context(mock.patch.object(torch.version, "hip", "6.4"))
            env_chk = stack.enter_context(mock.patch.object(guard, "check_rocm_env", side_effect=RuntimeError("bad rocm env")))
            cuda_avail = stack.enter_context(mock.patch.object(torch.cuda, "is_available", side_effect=AssertionError))
            ok, reason = guard.rocm_desktop_available()
            self.assertFalse(ok)
            self.assertIn("bad rocm env", reason)
            env_chk.assert_called_once()
            cuda_avail.assert_not_called()

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0"}))
            stack.enter_context(mock.patch.object(torch.version, "hip", "6.4"))
            stack.enter_context(mock.patch.object(guard, "check_rocm_env"))
            stack.enter_context(mock.patch.object(guard, "inspect_kfd_queues", return_value=(7, {"1": 4, "2": 3})))
            cuda_avail = stack.enter_context(mock.patch.object(torch.cuda, "is_available", side_effect=AssertionError))
            ok, reason = guard.rocm_desktop_available()
            self.assertFalse(ok)
            self.assertIn("7 active KFD queues", reason)
            cuda_avail.assert_not_called()

    def test_picker_engine_auto_handles_gpu_available_and_kfd_or_preflight_fallback(self):
        import threading
        import pick_service

        gpu_runner = mock.Mock(bundle_id="b", bundle_mode="set", model_name="ettin-400m-set", serve_dtype=torch.float16, backend="triton_flash_fused")
        cpu_runner = mock.Mock(bundle_id="b", bundle_mode="set", model_name="ettin-400m-set", serve_dtype=torch.qint8, backend="cpu_int8")

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(pick_service, "is_listwise_bundle", return_value=False))
            stack.enter_context(mock.patch.object(pick_service, "is_pointwise_bundle", return_value=False))
            stack.enter_context(mock.patch.object(pick_service, "is_set_bundle", return_value=True))
            stack.enter_context(mock.patch.object(pick_service, "rocm_desktop_available", return_value=(True, "ok")))
            stack.enter_context(mock.patch.object(torch.cuda, "is_initialized", return_value=False))
            stack.enter_context(mock.patch.object(torch.cuda, "empty_cache"))
            preflight = stack.enter_context(mock.patch.object(pick_service, "rocm_preflight"))
            set_runner = stack.enter_context(mock.patch.object(pick_service, "SetRunner", return_value=gpu_runner))

            eng = pick_service.PickerEngine(threading.Lock(), device="auto", bundle_dir=BUNDLE)
            self.assertEqual(eng.device, "cuda:0")
            self.assertTrue(eng.use_gpu)
            preflight.assert_called_once_with(CUDA)
            self.assertEqual(set_runner.call_args.args[2:4], ("cuda:0", True))
            self.assertTrue(set_runner.call_args.kwargs["cpu_int8"])

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(pick_service, "is_listwise_bundle", return_value=False))
            stack.enter_context(mock.patch.object(pick_service, "is_pointwise_bundle", return_value=False))
            stack.enter_context(mock.patch.object(pick_service, "is_set_bundle", return_value=True))
            stack.enter_context(mock.patch.object(pick_service, "rocm_desktop_available", return_value=(True, "ok")))
            stack.enter_context(mock.patch.object(torch.cuda, "is_initialized", return_value=False))
            stack.enter_context(mock.patch.object(pick_service, "rocm_preflight", side_effect=RuntimeError("KFD raced")))
            set_runner = stack.enter_context(mock.patch.object(pick_service, "SetRunner", return_value=cpu_runner))

            eng = pick_service.PickerEngine(threading.Lock(), device="auto", bundle_dir=BUNDLE)
            self.assertEqual(eng.device, "cpu")
            self.assertFalse(eng.use_gpu)
            self.assertEqual(eng.backend, "cpu_int8")
            self.assertEqual(set_runner.call_args.args[2:4], ("cpu", False))

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(pick_service, "is_listwise_bundle", return_value=False))
            stack.enter_context(mock.patch.object(pick_service, "is_pointwise_bundle", return_value=False))
            stack.enter_context(mock.patch.object(pick_service, "is_set_bundle", return_value=True))
            stack.enter_context(mock.patch.object(pick_service, "rocm_desktop_available", return_value=(False, "7 active KFD queues (limit 4)")))
            preflight = stack.enter_context(mock.patch.object(pick_service, "rocm_preflight", side_effect=AssertionError))
            set_runner = stack.enter_context(mock.patch.object(pick_service, "SetRunner", return_value=cpu_runner))

            eng = pick_service.PickerEngine(threading.Lock(), device="auto", bundle_dir=BUNDLE)
            self.assertEqual(eng.device, "cpu")
            self.assertFalse(eng.use_gpu)
            self.assertEqual(eng.backend, "cpu_int8")
            self.assertEqual(eng.serve_dtype, torch.qint8)
            preflight.assert_not_called()
            self.assertEqual(set_runner.call_args.args[2:4], ("cpu", False))

    def test_cpu_int8_quantizes_attn_and_wi_while_preserving_wo_and_health_info(self):
        import torch.nn as nn
        from gpu_backend import serve_health_info
        from set_serve import _quantize_encoder_cpu_int8

        class TinyMlp(nn.Module):
            def __init__(self):
                super().__init__()
                self.Wi = nn.Linear(16, 32)
                self.Wo = nn.Linear(16, 16)

        class TinyLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = nn.Sequential(nn.Linear(16, 16))
                self.mlp = TinyMlp()

        class TinyEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([TinyLayer()])

        enc = TinyEncoder()
        if "fbgemm" in getattr(torch.backends.quantized, "supported_engines", ()):
            self.assertTrue(_quantize_encoder_cpu_int8(enc))
            self.assertNotIsInstance(enc.layers[0].attn[0], nn.Linear)
            self.assertNotIsInstance(enc.layers[0].mlp.Wi, nn.Linear)
            self.assertIsInstance(enc.layers[0].mlp.Wo, nn.Linear)
        self.assertEqual(serve_health_info("cpu", False, "cpu_int8", torch.qint8), ("int8", "cpu_int8"))
        self.assertEqual(serve_health_info("cpu", False), ("fp32", "cpu_fp32"))

    def test_inspect_kfd_queues_counts_only_compute_type0_and_fails_closed_when_type_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "101" / "queues"
            (p1 / "0").mkdir(parents=True)
            (p1 / "0" / "type").write_text("0\n", encoding="utf-8")
            (p1 / "1").mkdir(parents=True)
            (p1 / "1" / "type").write_text("1\n", encoding="utf-8")
            (p1 / "2").mkdir(parents=True)
            (p1 / "2" / "type").write_text("1\n", encoding="utf-8")
            p2 = root / "202" / "queues"
            (p2 / "0").mkdir(parents=True)
            (p2 / "1").mkdir(parents=True)
            (p2 / "1" / "type").write_text("2\n", encoding="utf-8")
            with mock.patch.object(guard, "Path", side_effect=lambda p: root if str(p) == "/sys/class/kfd/kfd/proc" else Path(p)):
                total, per_pid = guard.inspect_kfd_queues(strict=True)
            self.assertEqual(total, 2)
            self.assertEqual(per_pid, {"101": 1, "202": 1})


if __name__ == "__main__":
    unittest.main()
