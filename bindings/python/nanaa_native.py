"""Python ctypes bindings for Noqeri-native NANAA BitNet 1.58-bit engine."""
import ctypes as ct
import pathlib
import numpy as np

PTR_F32 = ct.POINTER(ct.c_float)
PTR_F64 = ct.POINTER(ct.c_double)
PTR_U8 = ct.POINTER(ct.c_uint8)
PTR_I32 = ct.POINTER(ct.c_int32)
PTR_SIZE = ct.POINTER(ct.c_size_t)


def default_library_path():
    root = pathlib.Path(__file__).resolve().parents[2]
    for cand in (
        root / "build" / "libnanaa.so",
        root / "build" / "libnanaa.dylib",
        root / "build" / "Release" / "nanaa.dll",
    ):
        if cand.exists():
            return cand
    return None


class NanaaNative:
    def __init__(self, library_path=None):
        path = pathlib.Path(library_path) if library_path else default_library_path()
        if path is None or not path.exists():
            raise FileNotFoundError(f"NANAA shared library not found: {path}")
        self.lib = ct.CDLL(str(path))

        self.lib.nanaa_b158_storage_bytes.argtypes = [ct.c_size_t]
        self.lib.nanaa_b158_storage_bytes.restype = ct.c_size_t

        self.lib.nanaa_quantize_b158.argtypes = [PTR_F32, ct.c_size_t, PTR_U8, ct.c_size_t, PTR_F64]
        self.lib.nanaa_quantize_b158.restype = ct.c_ssize_t

        self.lib.nanaa_dequantize_b158.argtypes = [PTR_U8, ct.c_size_t, ct.c_size_t, ct.c_double, PTR_F32, ct.c_size_t]
        self.lib.nanaa_dequantize_b158.restype = ct.c_ssize_t

        self.lib.nanaa_ternary_matvec_f64.argtypes = [
            PTR_U8, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_double, PTR_F64, PTR_F64, ct.c_size_t
        ]
        self.lib.nanaa_ternary_matvec_f64.restype = ct.c_ssize_t

        self.lib.nanaa_ternary_gemm_f64.argtypes = [
            PTR_U8, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_double, PTR_F64, ct.c_size_t, PTR_F64, ct.c_size_t
        ]
        self.lib.nanaa_ternary_gemm_f64.restype = ct.c_ssize_t

        self.lib.nanaa_compress_nqnx_file.argtypes = [ct.c_char_p, ct.c_char_p]
        self.lib.nanaa_compress_nqnx_file.restype = ct.c_ssize_t

        self.lib.nanaa_compress_external_dir.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int]
        self.lib.nanaa_compress_external_dir.restype = ct.c_ssize_t

        self.lib.nanaa_run_nqnx_file.argtypes = [ct.c_char_p, PTR_F64, ct.c_size_t, PTR_F64, ct.c_size_t, PTR_SIZE]
        self.lib.nanaa_run_nqnx_file.restype = ct.c_ssize_t

        self.lib.nanaa_generate_transformer.argtypes = [
            ct.c_char_p, PTR_I32, ct.c_size_t, ct.c_size_t, PTR_I32, ct.c_size_t
        ]
        self.lib.nanaa_generate_transformer.restype = ct.c_ssize_t

    def quantize_b158(self, weights):
        arr = np.ascontiguousarray(weights, dtype=np.float32).ravel()
        n = arr.size
        out_bytes = self.lib.nanaa_b158_storage_bytes(n)
        packed = np.empty(out_bytes, dtype=np.uint8)
        scale = ct.c_double(0.0)
        rc = self.lib.nanaa_quantize_b158(
            arr.ctypes.data_as(PTR_F32), n, packed.ctypes.data_as(PTR_U8), out_bytes, ct.byref(scale)
        )
        if rc != 0:
            raise RuntimeError(f"nanaa_quantize_b158 failed with status {rc}")
        return packed, float(scale.value)

    def dequantize_b158(self, packed, count, scale):
        raw = np.ascontiguousarray(packed, dtype=np.uint8).ravel()
        out = np.empty(count, dtype=np.float32)
        rc = self.lib.nanaa_dequantize_b158(
            raw.ctypes.data_as(PTR_U8), raw.size, count, float(scale), out.ctypes.data_as(PTR_F32), count
        )
        if rc != 0:
            raise RuntimeError(f"nanaa_dequantize_b158 failed with status {rc}")
        return out

    def ternary_matvec(self, packed, rows, cols, scale, x):
        raw = np.ascontiguousarray(packed, dtype=np.uint8).ravel()
        xv = np.ascontiguousarray(x, dtype=np.float64).ravel()
        if xv.size != cols:
            raise ValueError(f"expected input length {cols}, got {xv.size}")
        out = np.empty(rows, dtype=np.float64)
        rc = self.lib.nanaa_ternary_matvec_f64(
            raw.ctypes.data_as(PTR_U8), raw.size, rows, cols, float(scale),
            xv.ctypes.data_as(PTR_F64), out.ctypes.data_as(PTR_F64), rows
        )
        if rc != 0:
            raise RuntimeError(f"nanaa_ternary_matvec_f64 failed with status {rc}")
        return out.astype(np.float32)

    def compress_nqnx(self, input_path, output_path):
        rc = self.lib.nanaa_compress_nqnx_file(str(input_path).encode("utf-8"), str(output_path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"nanaa_compress_nqnx_file failed with status {rc}")

    def compress_external_dir(self, input_dir, output_dir, keep_norms_f32=True):
        rc = self.lib.nanaa_compress_external_dir(
            str(input_dir).encode("utf-8"), str(output_dir).encode("utf-8"), 1 if keep_norms_f32 else 0
        )
        if rc != 0:
            raise RuntimeError(f"nanaa_compress_external_dir failed with status {rc}")

    def generate_transformer(self, model_dir, prompt_tokens, new_tokens):
        p = np.ascontiguousarray(prompt_tokens, dtype=np.int32)
        out = np.empty(new_tokens, dtype=np.int32)
        rc = self.lib.nanaa_generate_transformer(
            str(model_dir).encode("utf-8"), p.ctypes.data_as(PTR_I32), p.size,
            new_tokens, out.ctypes.data_as(PTR_I32), new_tokens
        )
        if rc != 0:
            raise RuntimeError(f"nanaa_generate_transformer failed with status {rc}")
        return out.tolist()
