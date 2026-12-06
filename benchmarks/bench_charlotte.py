"""Benchmark Charlotte models: FP32/BitNet baseline vs NANAA Noqeri b158."""
import json
import pathlib
import statistics
import sys
import time
import numpy as np

NANAA_ROOT = pathlib.Path(__file__).resolve().parents[1]
WS_ROOT = NANAA_ROOT.parent
NQNX_ROOT = WS_ROOT / "NQNX"
CHARLOTTE_ROOT = WS_ROOT / "charlotte-1M"

sys.path.insert(0, str(NQNX_ROOT / "python"))
sys.path.insert(0, str(NANAA_ROOT / "bindings" / "python"))

from decoder import Decoder
from nanaa_native import NanaaNative


def bench_classifier(nanaa: NanaaNative):
    f32_path = CHARLOTTE_ROOT / "models" / "charlotte_classifier" / "model.nqnx"
    b158_path = CHARLOTTE_ROOT / "models" / "charlotte_classifier_b158.nqnx"
    if not f32_path.exists() or not b158_path.exists():
        return None

    import ctypes as ct
    x = np.ones(129, dtype=np.float64)
    out = np.empty(5, dtype=np.float64)
    out_len = ct.c_size_t(0)
    fn = nanaa.lib.nanaa_run_nqnx_file

    def measure(path, iters=30):
        pb = str(path).encode("utf-8")
        for _ in range(3):
            fn(pb, x.ctypes.data_as(ct.POINTER(ct.c_double)), 129,
               out.ctypes.data_as(ct.POINTER(ct.c_double)), 5, ct.byref(out_len))
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            rc = fn(pb, x.ctypes.data_as(ct.POINTER(ct.c_double)), 129,
                    out.ctypes.data_as(ct.POINTER(ct.c_double)), 5, ct.byref(out_len))
            assert rc == 0
            times.append((time.perf_counter() - t0) * 1000.0)
        return round(statistics.median(times), 4)

    f32_bytes = f32_path.stat().st_size
    b158_bytes = b158_path.stat().st_size
    return {
        "f32_bytes": f32_bytes,
        "b158_bytes": b158_bytes,
        "compression_ratio": round(f32_bytes / b158_bytes, 2),
        "f32_median_ms": measure(f32_path),
        "b158_median_ms": measure(b158_path),
    }


def bench_llm(nanaa: NanaaNative):
    llm_dir = CHARLOTTE_ROOT / "models" / "charlotte_llm_b158"
    if not llm_dir.exists():
        return None

    prompt = list(b"User: Who are you?\nAssistant:")
    cpu = Decoder(llm_dir, backend="cpu")
    nan_py = Decoder(llm_dir, backend="nanaa", native_library=str(NANAA_ROOT / "build" / "libnanaa.so"))

    def measure_py(dec, iters=5):
        for _ in range(2):
            dec.generate(prompt, 16)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            dec.generate(prompt, 16)
            times.append(time.perf_counter() - t0)
        med = statistics.median(times)
        return round(med * 1000.0, 3), round(16.0 / med, 1)

    def measure_c_nanaa(iters=10):
        for _ in range(2):
            nanaa.generate_transformer(llm_dir, prompt, 16)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            nanaa.generate_transformer(llm_dir, prompt, 16)
            times.append(time.perf_counter() - t0)
        med = statistics.median(times)
        return round(med * 1000.0, 3), round(16.0 / med, 1)

    cpu_ms, cpu_tps = measure_py(cpu)
    nan_py_ms, nan_py_tps = measure_py(nan_py)
    nan_c_ms, nan_c_tps = measure_c_nanaa()

    return {
        "weight_bytes": cpu.weight_bytes,
        "cpu_numpy_ms": cpu_ms,
        "cpu_numpy_tok_s": cpu_tps,
        "nanaa_py_bridge_ms": nan_py_ms,
        "nanaa_py_bridge_tok_s": nan_py_tps,
        "nanaa_noqeri_native_ms": nan_c_ms,
        "nanaa_noqeri_native_tok_s": nan_c_tps,
        "speedup_vs_cpu_numpy": round(cpu_ms / nan_c_ms, 2),
    }


def main():
    nanaa = NanaaNative(NANAA_ROOT / "build" / "libnanaa.so")
    res = {
        "classifier": bench_classifier(nanaa),
        "llm": bench_llm(nanaa),
    }
    out_path = NANAA_ROOT / "benchmarks" / "results.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
