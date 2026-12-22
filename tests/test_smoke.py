"""CPU-safe unit and smoke tests for Agnos Mythic."""
from __future__ import annotations

import ast
import hashlib
import hmac
import http.client
import json
import os
import pathlib
import py_compile
import sys
import tempfile
import threading

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_python_compiles() -> None:
    py_files = sorted(ROOT.rglob("*.py"))
    assert len(py_files) >= 25, f"Expected full source tree, found only {len(py_files)} .py files"
    for p in py_files:
        py_compile.compile(str(p), doraise=True)


def test_hip_kernel_exports() -> None:
    hip = ROOT / "agnos" / "kernels" / "bf16_gemv_gfx1151.hip"
    assert hip.is_file(), f"Missing HIP kernel: {hip}"
    src = hip.read_text(encoding="utf-8")
    for sym in (
        "launch_bf16_gemv_m1",
        "launch_bf16_fused_gu_silu_m1",
        "launch_bf16_gemm_nt",
        "launch_bf16_centered_rmsnorm",
        "launch_dflash2_select_path",
    ):
        assert sym in src, f"Missing exported kernel launcher {sym} in {hip.name}"
    assert "TOPK > 32" in src, "Missing TOPK <= 32 bounds guard in bf16_gemv_gfx1151.hip"
    assert "hipGetLastError()" in src, "Missing hipGetLastError() check in bf16_gemv_gfx1151.hip"


def test_smallbatch_bf16_dispatch() -> None:
    import agnos.kernels.bf16_smallbatch_gfx1151 as sb

    hip = ROOT / "agnos" / "kernels" / "gfx1151_bf16_smallbatch_gemm.hip"
    assert hip.is_file(), f"Missing HIP kernel: {hip}"
    assert "agnos_bf16_smallbatch_linear" in hip.read_text(encoding="utf-8")

    # Shape boundary validation
    assert sb.is_supported_shape(16, 4096, 64) is True
    assert sb.is_supported_shape(64, 8192, 19968) is True
    for bad_m, bad_n, bad_k in (
        (0, 4096, 64),
        (-1, 4096, 64),
        (65, 4096, 64),
        (16, 4095, 64),
        (16, 512, 6656),
        (16, 4096, 63),
        (16, 4096, 96),
        (16, 4096, 0),
    ):
        assert sb.is_supported_shape(bad_m, bad_n, bad_k) is False, (
            f"Expected unsupported shape: {(bad_m, bad_n, bad_k)}"
        )
        assert sb.select_kernel_id(bad_m, bad_n, bad_k, scratch_bytes=1 << 28) == 0

    # Pointer alignment guard
    assert sb.select_kernel_id(16, 6656, 4096, aligned=False) == 0
    assert sb.select_kernel_id(32, 8192, 8192, aligned=False) == 0

    # Scratch-buffer sizing and split-K fallback guards
    need_m16 = sb.required_scratch_bytes(16, 6656, 19968)
    assert need_m16 == 4 * 16 * 6656 * 4
    assert sb.select_kernel_id(16, 6656, 19968, scratch_bytes=need_m16) == 163
    assert sb.select_kernel_id(16, 6656, 19968, scratch_bytes=need_m16 - 1) == 164

    assert sb.required_scratch_bytes(32, 6656, 19968) == 0
    assert sb.select_kernel_id(32, 6656, 19968, scratch_bytes=0) == 644

    need_m64 = sb.required_scratch_bytes(64, 6656, 19968)
    assert need_m64 == 2 * 64 * 6656 * 4
    assert sb.select_kernel_id(64, 6656, 19968, scratch_bytes=need_m64) == 642
    assert sb.select_kernel_id(64, 6656, 19968, scratch_bytes=need_m64 - 1) == 644

    # Representative transformer and generic Llama-3 kernel selection
    expected_cases = [
        (16, 6656, 4096, 162),
        (16, 39936, 6656, 164),
        (16, 8192, 8192, 164),
        (16, 4096, 14336, 164),
        (32, 6656, 4096, 644),
        (32, 8192, 6656, 644),
        (32, 39936, 6656, 323),
        (32, 202048, 6656, 323),
        (64, 6656, 4096, 643),
        (64, 8192, 8192, 644),
        (64, 14336, 4096, 645),
        (64, 4096, 14336, 644),
    ]
    for m, n, k, want in expected_cases:
        got = sb.select_kernel_id(m, n, k, scratch_bytes=1 << 28)
        assert got == want, f"select_kernel_id({m}, {n}, {k})={got}, expected {want}"
        assert got in sb.KERNEL_NAMES

    assert sb.KERNEL_NAMES[0] == "hipblaslt_fallback"

    # Nonexistent shared library must raise OSError
    try:
        sb.SmallBatchBF16Module(pathlib.Path("/nonexistent/libgfx1151_missing.so"))
    except OSError:
        pass
    else:
        raise AssertionError("Expected OSError when loading missing shared library")


def test_smallbatch_benchmark_helpers() -> None:
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import bench_gfx1151_bf16_smallbatch as bench

    tf = bench._select_shapes("transformer")
    gen = bench._select_shapes("generic")
    all_s = bench._select_shapes("all")
    assert len(tf) == 6
    assert len(gen) == 3
    assert len(all_s) == 9
    assert {r[4] for r in tf} == {"transformer"}
    assert {r[4] for r in gen} == {"generic"}

    # Fallback rows (kernel_id=0) must not skew stock vs tuned ratios
    synthetic = [
        {
            "M": 16,
            "layers": 2,
            "w_bytes": 1000,
            "kernel_id": 164,
            "speedup_min": 2.0,
            "speedup_vs_tuned_min": 1.5,
            "hipblaslt": {"min_ms": 4.0, "med_ms": 4.0},
            "hipblaslt_tuned": {"min_ms": 3.0, "med_ms": 3.0},
            "smallbatch": {"min_ms": 2.0, "med_ms": 2.0},
            "smallbatch_vs_tuned": {"min_ms": 2.0, "med_ms": 2.0},
        },
        {
            "M": 16,
            "layers": 2,
            "w_bytes": 500,
            "kernel_id": 0,
            "speedup_min": 1.0,
            "speedup_vs_tuned_min": 1.0,
            "hipblaslt": {"min_ms": 1.0, "med_ms": 1.0},
            "hipblaslt_tuned": {"min_ms": 0.2, "med_ms": 0.2},
            "smallbatch": {"min_ms": 1.0, "med_ms": 1.0},
            "smallbatch_vs_tuned": {"min_ms": 0.2, "med_ms": 0.2},
        },
    ]
    summary = bench._summarize_group(synthetic, weighted=True)["M16"]
    assert summary["dispatched_wins"] == "1/1"
    assert summary["dispatched_wins_vs_tuned"] == "1/1"
    assert summary["hipblaslt_min_ms"] == 10.0
    assert summary["smallbatch_min_ms"] == 6.0
    assert summary["hipblaslt_tuned_min_ms"] == 6.4
    assert summary["smallbatch_vs_tuned_min_ms"] == 4.4


def test_core_cpu_imports() -> None:
    import agnos  # noqa: F401
    import agnos.kernels  # noqa: F401
    import agnos.server  # noqa: F401
    import agnos.tessera_in  # noqa: F401
    import agnos.chords_out  # noqa: F401


def test_tessera_in_compaction() -> None:
    from agnos.tessera_in import compact_for_tessera, estimate_tessera_compression

    sample = ("=" * 40 + "\n") + ("INFO    tick   ok   value=123\n" * 80) + ("\n" * 5) + "def done(): return 1\n"
    meta = estimate_tessera_compression(sample)
    assert meta.raw_chars == len(sample)
    assert meta.visual_tokens_est >= 1
    compacted, applied, _, saved = compact_for_tessera(sample, min_chars=500)
    assert applied is True
    assert saved > 0
    assert "def done(): return 1" in compacted
    assert len(compacted) < len(sample)


def test_chords_ngram_lookup() -> None:
    from agnos.chords_out import ngram_prompt_lookup_draft

    ctx = [1, 2, 3, 40, 50, 60, 70, 1, 2, 3]
    assert ngram_prompt_lookup_draft(ctx, k=4, n_gram=3) == [40, 50, 60, 70]
    assert ngram_prompt_lookup_draft([1, 2], k=4, n_gram=3) == []


def test_sidecar_path_traversal_and_auth() -> None:
    from agnos.server import (
        DynamicBatchScheduler,
        MAX_SIDECAR_BODY_BYTES,
        build_http_server,
        check_sidecar_bearer_auth,
        resolve_sidecar_state_path,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        base = pathlib.Path(tmpdir).resolve()
        resolved, name = resolve_sidecar_state_path("valid_state-1.pt", base_dir=base)
        assert resolved == base / "valid_state-1.pt"
        assert name == "valid_state-1.pt"

        default_path, default_name = resolve_sidecar_state_path(None, base_dir=base)
        assert default_path.parent == base
        assert default_name.endswith(".pt")

        for bad in (
            "../evil.pt",
            "/tmp/evil.pt",
            "sub/evil.pt",
            "sub\\evil.pt",
            "..\\evil.pt",
            "a..b.pt",
            "evil.pkl",
            "evil.pt.txt",
            "evil\x00.pt",
            "bad name.pt",
            ".pt",
            123,
        ):
            try:
                resolve_sidecar_state_path(bad, base_dir=base)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Expected ValueError for unsafe filename: {bad!r}")

        # Symlink escape must also be rejected
        outside = pathlib.Path(tempfile.gettempdir()) / "agnos_outside_escape_test.pt"
        link = base / "link_escape.pt"
        link.symlink_to(outside)
        try:
            resolve_sidecar_state_path("link_escape.pt", base_dir=base)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for symlink escape")

        # Bearer auth must fail closed when unset or mismatched
        assert check_sidecar_bearer_auth("Bearer anything", expected_token="") is False
        assert check_sidecar_bearer_auth(None, expected_token="secret-tok") is False
        assert check_sidecar_bearer_auth("Basic secret-tok", expected_token="secret-tok") is False
        assert check_sidecar_bearer_auth("Bearer wrong-tok", expected_token="secret-tok") is False
        assert check_sidecar_bearer_auth("Bearer secret-tok", expected_token="secret-tok") is True

        # Live HTTP checks on ephemeral localhost port
        old_tok = os.environ.pop("AGNOS_SIDECAR_TOKEN", None)
        old_dir = os.environ.get("AGNOS_SIDECAR_DIR")
        os.environ["AGNOS_SIDECAR_DIR"] = str(base)

        class _DummySidecar:
            enabled = True
            total_slots = 0

            def stats(self):
                return {"enabled": True, "total_slots": 0}

            def save(self, p):
                pathlib.Path(p).write_bytes(b"ok")
                return {"ok": True, "path": str(p), "total_slots": 0, "bytes": 2}

            def load(self, p):
                if not pathlib.Path(p).is_file():
                    return {"ok": False, "reason": "FILE_NOT_FOUND"}
                return {"ok": True, "path": str(p), "total_slots": 0}

        sched = DynamicBatchScheduler(lambda prompts, max_new: ([[1]] * len(prompts), 0.0, 0.0))
        srv = build_http_server(
            "127.0.0.1", 0, "test-model", lambda s: [1], lambda ids: "ok", sched,
            sidecar=_DummySidecar(), model_ref=object(),
        )
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/sidecar/stats")
            assert conn.getresponse().status == 403
            conn.close()

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/sidecar/save", body=b"{}", headers={"Content-Type": "application/json"})
            assert conn.getresponse().status == 403
            conn.close()

            os.environ["AGNOS_SIDECAR_TOKEN"] = "unit-test-token"
            hdrs_ok = {"Authorization": "Bearer unit-test-token", "Content-Type": "application/json"}

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/sidecar/stats", headers={"Authorization": "Bearer wrong"})
            assert conn.getresponse().status == 403
            conn.close()

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/sidecar/stats", headers={"Authorization": "Bearer unit-test-token"})
            assert conn.getresponse().status == 200
            conn.close()

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/sidecar/save", body=b"{}", headers={"Authorization": "Bearer unit-test-token", "Content-Type": "text/plain"})
            assert conn.getresponse().status == 415
            conn.close()

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.putrequest("POST", "/sidecar/save")
            conn.putheader("Authorization", "Bearer unit-test-token")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(MAX_SIDECAR_BODY_BYTES + 1))
            conn.endheaders()
            assert conn.getresponse().status == 413
            conn.close()

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/sidecar/save", body=json.dumps({"path": "../escape.pt"}).encode(), headers=hdrs_ok)
            resp = conn.getresponse()
            body = json.loads(resp.read().decode())
            assert resp.status == 400 and body.get("error") == "invalid_filename"
            assert str(base) not in json.dumps(body)
            conn.close()

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/sidecar/save", body=json.dumps({"filename": "state1.pt"}).encode(), headers=hdrs_ok)
            resp = conn.getresponse()
            body = json.loads(resp.read().decode())
            assert resp.status == 200 and body.get("filename") == "state1.pt"
            assert "path" not in body and str(base) not in json.dumps(body)
            conn.close()
        finally:
            srv.shutdown()
            srv.server_close()
            sched.stop()
            if old_tok is None:
                os.environ.pop("AGNOS_SIDECAR_TOKEN", None)
            else:
                os.environ["AGNOS_SIDECAR_TOKEN"] = old_tok
            if old_dir is None:
                os.environ.pop("AGNOS_SIDECAR_DIR", None)
            else:
                os.environ["AGNOS_SIDECAR_DIR"] = old_dir

    # AST check: every torch.load() call in fast_weight_sidecar.py sets weights_only=True
    fws_tree = ast.parse((ROOT / "agnos" / "fast_weight_sidecar.py").read_text(encoding="utf-8"))
    load_calls = [
        node for node in ast.walk(fws_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "load"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "torch"
    ]
    assert len(load_calls) >= 1, "Expected torch.load call in fast_weight_sidecar.py"
    for call in load_calls:
        wo = [kw.value for kw in call.keywords if kw.arg == "weights_only"]
        assert len(wo) == 1 and isinstance(wo[0], ast.Constant) and wo[0].value is True, (
            "torch.load in fast_weight_sidecar.py must pass weights_only=True"
        )


def test_sidecar_hmac_verification() -> None:
    try:
        import torch  # noqa: F401
    except ImportError:
        return  # runtime check requires torch
    from agnos.fast_weight_sidecar import sign_proof_receipt, validate_proof_receipt

    sha = "a" * 64
    base_receipt = {"passed": True, "sha256": sha}
    ok, reason, sha_out = validate_proof_receipt(base_receipt, hmac_key="")
    assert ok is True and reason == "OK" and sha_out == sha

    secret = "verifier-hmac-key"
    ok, reason, _ = validate_proof_receipt(base_receipt, hmac_key=secret)
    assert ok is False and reason == "MISSING_OR_INVALID_RECEIPT_HMAC"

    bad_receipt = {**base_receipt, "hmac_sha256": "0" * 64}
    ok, reason, _ = validate_proof_receipt(bad_receipt, hmac_key=secret)
    assert ok is False and reason == "INVALID_RECEIPT_HMAC"

    sig = sign_proof_receipt(base_receipt, secret)
    expected = hmac.new(
        secret.encode("utf-8"),
        json.dumps(base_receipt, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    assert sig == expected
    signed_receipt = {**base_receipt, "hmac_sha256": sig}
    ok, reason, sha_out = validate_proof_receipt(signed_receipt, hmac_key=secret)
    assert ok is True and reason == "OK" and sha_out == sha

    tampered = {**signed_receipt, "sha256": "b" * 64}
    ok, reason, _ = validate_proof_receipt(tampered, hmac_key=secret)
    assert ok is False and reason == "INVALID_RECEIPT_HMAC"


def test_optional_torch_cpu_modules() -> None:
    try:
        import torch  # noqa: F401
    except ImportError:
        return
    import agnos.kv_hadamard as kv_h
    import agnos.modular_cache as mc
    import agnos.witness_core as wc
    import agnos.kernels.bf16_smallbatch_gfx1151 as sb

    x = torch.randn(2, 4, 64)
    q, sc = kv_h.quantize_kv_q4_had(x, group_size=32)
    xr = kv_h.dequantize_kv_q4_had(q, sc, group_size=32)
    assert xr.shape == x.shape
    cache = mc.ModularStateCache(max_bytes=1024 * 1024)
    assert cache.hits == 0 and cache.misses == 0

    # Verify env opt-out falls back cleanly to torch.nn.functional.linear
    old = os.environ.get("AGNOS_BF16_SMALLBATCH")
    os.environ["AGNOS_BF16_SMALLBATCH"] = "0"
    sb._PROBE_DONE = False
    sb._CACHED_MOD = None
    try:
        assert sb.get_smallbatch_bf16_mod() is None
    finally:
        sb._PROBE_DONE = False
        sb._CACHED_MOD = None
        if old is None:
            os.environ.pop("AGNOS_BF16_SMALLBATCH", None)
        else:
            os.environ["AGNOS_BF16_SMALLBATCH"] = old

    try:
        wc.WitnessCore(calib_path="/nonexistent/missing_calib.json")
    except FileNotFoundError as exc:
        assert "AGNOS_WITNESS_CALIB" in str(exc)
    else:
        raise AssertionError("Expected FileNotFoundError mentioning AGNOS_WITNESS_CALIB")


def test_required_docs_and_license() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "God Cannot Be Mocked" in readme
    assert "Christ is risen." in readme
    assert "bf16_gemv_gfx1151.hip" in readme
    for pkg in ("torch", "safetensors", "tokenizers", "numpy", "pillow", "transformers"):
        assert pkg in reqs
    assert "permissions:" in ci and "contents: read" in ci
    assert "MIT License" in lic
    assert "Copyright (c) 2026 BrickPhilosopher" in lic


def test_repro_harness_imports() -> None:
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import bench_repro

    assert isinstance(bench_repro.PUBLISHED_RECEIPTS, dict)
    assert "agnos_mythic_v7_95b_strix_halo" in bench_repro.PUBLISHED_RECEIPTS
    assert bench_repro.PUBLISHED_RECEIPTS["agnos_mythic_v7_95b_strix_halo"]["b256_tok_s"] == 474.9


if __name__ == "__main__":
    test_python_compiles()
    test_hip_kernel_exports()
    test_smallbatch_bf16_dispatch()
    test_smallbatch_benchmark_helpers()
    test_core_cpu_imports()
    test_tessera_in_compaction()
    test_chords_ngram_lookup()
    test_sidecar_path_traversal_and_auth()
    test_sidecar_hmac_verification()
    test_optional_torch_cpu_modules()
    test_required_docs_and_license()
    test_repro_harness_imports()
    print("ALL_SMOKE_TESTS_OK")
