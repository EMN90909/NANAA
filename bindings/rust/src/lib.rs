//! Rust FFI bindings for the Noqeri-native NANAA BitNet 1.58-bit engine (`libnanaa`).

use std::ffi::CString;
use std::os::raw::{c_char, c_double, c_int};

extern "C" {
    pub fn nanaa_b158_storage_bytes(count: usize) -> usize;
    pub fn nanaa_quantize_b158(
        src: *const f32,
        count: usize,
        dst_packed: *mut u8,
        dst_capacity: usize,
        out_scale: *mut c_double,
    ) -> isize;
    pub fn nanaa_dequantize_b158(
        src_packed: *const u8,
        src_bytes: usize,
        count: usize,
        scale: c_double,
        dst: *mut f32,
        dst_capacity: usize,
    ) -> isize;
    pub fn nanaa_ternary_matvec_f64(
        w_packed: *const u8,
        w_bytes: usize,
        rows: usize,
        cols: usize,
        scale: c_double,
        x: *const c_double,
        out: *mut c_double,
        out_capacity: usize,
    ) -> isize;
    pub fn nanaa_compress_nqnx_file(input_path: *const c_char, output_path: *const c_char) -> isize;
    pub fn nanaa_compress_external_dir(
        input_dir: *const c_char,
        output_dir: *const c_char,
        keep_norms_f32: c_int,
    ) -> isize;
}

pub fn quantize_b158(src: &[f32]) -> Result<(Vec<u8>, f64), isize> {
    let needed = unsafe { nanaa_b158_storage_bytes(src.len()) };
    let mut packed = vec![0u8; needed];
    let mut scale: f64 = 1.0;
    let rc = unsafe {
        nanaa_quantize_b158(src.as_ptr(), src.len(), packed.as_mut_ptr(), packed.len(), &mut scale)
    };
    if rc == 0 { Ok((packed, scale)) } else { Err(rc) }
}

pub fn compress_nqnx(input_path: &str, output_path: &str) -> Result<(), isize> {
    let inp = CString::new(input_path).map_err(|_| -1isize)?;
    let out = CString::new(output_path).map_err(|_| -1isize)?;
    let rc = unsafe { nanaa_compress_nqnx_file(inp.as_ptr(), out.as_ptr()) };
    if rc == 0 { Ok(()) } else { Err(rc) }
}
