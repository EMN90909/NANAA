#include "nanaa.h"
#include "nanaa_kernels.h"
#include "nanaa_formats.hpp"
#include "nanaa_sha256.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

inline int8_t decode_b158_code(uint8_t code) {
    // 0 -> 0, 1 -> +1, 3 -> -1, 2 -> invalid
    if (code == 1) return 1;
    if (code == 3) return -1;
    return 0;
}

bool validate_b158_buffer(const uint8_t* w_packed, size_t w_bytes, size_t count) {
    if (!w_packed && count > 0) return false;
    size_t expected = (count + 3) / 4;
    if (w_bytes != expected) return false;
    size_t rem = count & 3U;
    if (rem != 0) {
        uint8_t used_mask = static_cast<uint8_t>((1U << (rem * 2U)) - 1U);
        if ((w_packed[w_bytes - 1] & ~used_mask) != 0) return false;
    }
    return true;
}

bool finite_f64(const double* p, size_t n) {
    if (!p && n > 0) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) return false;
    }
    return true;
}

// Ternary dot product for a contiguous slice of `cols` weights starting at bit-element offset `elem_offset`
// inside `w_packed`, with pure add/subtract (zero weight multiplications).
bool ternary_dot_f64(const uint8_t* w_packed, size_t elem_offset, size_t cols,
                     const double* x, double& out_sum) {
    double acc = 0.0;
    size_t c = 0;

    // Align to byte boundary (4 elements)
    while (c < cols && ((elem_offset + c) & 3U) != 0) {
        size_t idx = elem_offset + c;
        uint8_t code = (w_packed[idx >> 2] >> ((idx & 3U) * 2U)) & 0x03U;
        if (code == 2) return false;
        if (code == 1) acc += x[c];
        else if (code == 3) acc -= x[c];
        ++c;
    }

    // Fast path: 4 weights per byte
    size_t byte_idx = (elem_offset + c) >> 2;
    while (c + 4 <= cols) {
        uint8_t b = w_packed[byte_idx++];
        uint8_t c0 = b & 0x03U;
        uint8_t c1 = (b >> 2) & 0x03U;
        uint8_t c2 = (b >> 4) & 0x03U;
        uint8_t c3 = (b >> 6) & 0x03U;
        if (c0 == 2 || c1 == 2 || c2 == 2 || c3 == 2) return false;
        if (c0 == 1) acc += x[c];     else if (c0 == 3) acc -= x[c];
        if (c1 == 1) acc += x[c + 1]; else if (c1 == 3) acc -= x[c + 1];
        if (c2 == 1) acc += x[c + 2]; else if (c2 == 3) acc -= x[c + 2];
        if (c3 == 1) acc += x[c + 3]; else if (c3 == 3) acc -= x[c + 3];
        c += 4;
    }

    // Tail
    while (c < cols) {
        size_t idx = elem_offset + c;
        uint8_t code = (w_packed[idx >> 2] >> ((idx & 3U) * 2U)) & 0x03U;
        if (code == 2) return false;
        if (code == 1) acc += x[c];
        else if (code == 3) acc -= x[c];
        ++c;
    }

    out_sum = acc;
    return true;
}

struct GraphModel {
    std::string schema;
    int64_t opset = 0;
    nanaa::NqValue raw_meta;
    bool use_lines = false;
    bool legacy_lines = false;
};

bool parse_nqnx_model_meta(const nanaa::NqnxContainer& c, GraphModel& gm, std::string& err) {
    const auto* ms = c.find_section(nanaa::NQNX_SEC_META);
    if (!ms) { err = "missing metadata section"; return false; }
    std::string text(reinterpret_cast<const char*>(ms->bytes.data()), ms->bytes.size());

    if (c.schema_id == nanaa::NQNX_SCHEMA_L2 || c.schema_id == nanaa::NQNX_SCHEMA_L3) {
        gm.use_lines = true;
        gm.legacy_lines = (c.schema_id == nanaa::NQNX_SCHEMA_L2);
        if (text.empty() || text.back() != '\n') { err = "NQONL graph requires final LF"; return false; }
        std::istringstream iss(text);
        std::string line;
        std::vector<std::string> lines;
        while (std::getline(iss, line)) lines.push_back(line);
        if (lines.empty()) { err = "empty NQONL graph"; return false; }

        nanaa::NqValue header;
        if (!nanaa::parse_nqonl_record(lines[0], header, err)) return false;
        const auto* rec = header.get("record");
        const auto* sch = header.get("schema");
        const auto* ops = header.get("opset");
        if (!rec || rec->str_val != "graph" || !sch || !ops) {
            err = "invalid NQONL graph header";
            return false;
        }
        gm.schema = sch->str_val;
        gm.opset = ops->as_int();

        auto inputs = nanaa::NqValue::make_array();
        auto initializers = nanaa::NqValue::make_array();
        auto nodes = nanaa::NqValue::make_array();
        auto outputs = nanaa::NqValue::make_array();
        for (size_t i = 1; i < lines.size(); ++i) {
            nanaa::NqValue r;
            if (!nanaa::parse_nqonl_record(lines[i], r, err)) return false;
            const auto* rk = r.get("record");
            const auto* rv = r.get("value");
            if (!rk || !rv) { err = "invalid NQONL graph record"; return false; }
            if (rk->str_val == "input") inputs.arr_val.push_back(*rv);
            else if (rk->str_val == "initializer") initializers.arr_val.push_back(*rv);
            else if (rk->str_val == "node") nodes.arr_val.push_back(*rv);
            else if (rk->str_val == "output") outputs.arr_val.push_back(*rv);
            else { err = "unknown NQONL graph record: " + rk->str_val; return false; }
        }
        gm.raw_meta = nanaa::NqValue::make_object();
        gm.raw_meta.set("schema", nanaa::NqValue::make_string(gm.schema));
        gm.raw_meta.set("opset", nanaa::NqValue::make_int(gm.opset));
        gm.raw_meta.set("inputs", std::move(inputs));
        gm.raw_meta.set("initializers", std::move(initializers));
        gm.raw_meta.set("nodes", std::move(nodes));
        gm.raw_meta.set("outputs", std::move(outputs));
        return true;
    }

    gm.use_lines = false;
    if (!nanaa::parse_nqon(text, gm.raw_meta, err)) return false;
    const auto* sch = gm.raw_meta.get("schema");
    const auto* ops = gm.raw_meta.get("opset");
    if (!sch || !ops) { err = "invalid NQON graph metadata"; return false; }
    gm.schema = sch->str_val;
    gm.opset = ops->as_int();
    return true;
}

std::string encode_nqnx_model_meta(const nanaa::NqValue& m, bool lines, bool legacy) {
    if (!lines) return nanaa::stringify_nqon(m);
    std::string out;
    nanaa::NqValue h = nanaa::NqValue::make_object();
    h.set("record", nanaa::NqValue::make_string("graph"));
    if (const auto* s = m.get("schema")) h.set("schema", *s);
    if (const auto* o = m.get("opset")) h.set("opset", *o);
    out += nanaa::stringify_nqonl_record(h, legacy) + "\n";

    auto emit_arr = [&](const char* field, const char* rec_name) {
        const auto* arr = m.get(field);
        if (!arr) return;
        for (const auto& item : arr->arr_val) {
            nanaa::NqValue r = nanaa::NqValue::make_object();
            r.set("record", nanaa::NqValue::make_string(rec_name));
            r.set("value", item);
            out += nanaa::stringify_nqonl_record(r, legacy) + "\n";
        }
    };
    emit_arr("inputs", "input");
    emit_arr("initializers", "initializer");
    emit_arr("nodes", "node");
    emit_arr("outputs", "output");
    return out;
}

size_t shape_count(const nanaa::NqValue& shape_arr) {
    size_t n = 1;
    for (const auto& d : shape_arr.arr_val) {
        int64_t v = d.as_int(0);
        if (v <= 0) return 0;
        n *= static_cast<size_t>(v);
    }
    return n;
}

}  // namespace

extern "C" {

size_t nanaa_b158_storage_bytes(size_t count) {
    return (count + 3) / 4;
}

intptr_t nanaa_quantize_b158(
    const float* src,
    size_t count,
    uint8_t* dst_packed,
    size_t dst_capacity,
    double* out_scale) {
    if (!out_scale || (count > 0 && (!src || !dst_packed))) return NANAA_ERR_INVALID;
    size_t needed = nanaa_b158_storage_bytes(count);
    if (dst_capacity < needed) return NANAA_ERR_INVALID;

    std::vector<uint8_t> tmp;
    double scale = 1.0;
    std::string err;
    if (!nanaa::pack_weights_b158(src, count, tmp, scale, err)) {
        return NANAA_ERR_NONFINITE;
    }
    if (needed > 0) std::memcpy(dst_packed, tmp.data(), needed);
    *out_scale = scale;
    return NANAA_OK;
}

intptr_t nanaa_dequantize_b158(
    const uint8_t* src_packed,
    size_t src_bytes,
    size_t count,
    double scale,
    float* dst,
    size_t dst_capacity) {
    if (dst_capacity < count || (count > 0 && !dst)) return NANAA_ERR_INVALID;
    std::vector<float> tmp;
    std::string err;
    if (!nanaa::unpack_weights_f32(src_packed, src_bytes, "b158", count, scale, true, tmp, err)) {
        return NANAA_ERR_INVALID;
    }
    if (count > 0) std::memcpy(dst, tmp.data(), count * sizeof(float));
    return NANAA_OK;
}

intptr_t nanaa_ternary_matvec_f64(
    const uint8_t* w_packed,
    size_t w_bytes,
    size_t rows,
    size_t cols,
    double scale,
    const double* x,
    double* out,
    size_t out_capacity) {
    return nanaa_ternary_matvec_arch_f64(
        nanaa_get_cpu_arch(), w_packed, w_bytes, rows, cols, scale, x, out, out_capacity);
}

intptr_t nanaa_ternary_gemm_f64(
    const uint8_t* w_packed,
    size_t w_bytes,
    size_t rows,
    size_t cols,
    double scale,
    const double* x,
    size_t batch,
    double* out,
    size_t out_capacity) {
    if (batch == 0 || rows == 0 || cols == 0 || out_capacity < batch * rows || !x || !out) {
        return NANAA_ERR_INVALID;
    }
    if (!std::isfinite(scale) || scale <= 0.0 || !finite_f64(x, batch * cols)) {
        return NANAA_ERR_NONFINITE;
    }
    if (!validate_b158_buffer(w_packed, w_bytes, rows * cols)) return NANAA_ERR_INVALID;

    try {
        std::vector<double> tmp(batch * rows, 0.0);
        for (size_t b = 0; b < batch; ++b) {
            const double* xb = x + b * cols;
            for (size_t r = 0; r < rows; ++r) {
                double acc = 0.0;
                if (!ternary_dot_f64(w_packed, r * cols, cols, xb, acc)) return NANAA_ERR_INVALID;
                double val = acc * scale;
                if (!std::isfinite(val)) return NANAA_ERR_NONFINITE;
                tmp[b * rows + r] = val;
            }
        }
        std::memcpy(out, tmp.data(), batch * rows * sizeof(double));
        return NANAA_OK;
    } catch (...) {
        return NANAA_ERR_ALLOC;
    }
}

intptr_t nqnx_gemm(const struct NqnxGemm* r) {
    constexpr size_t cap = 1000000;
    auto prod = [&](size_t a, size_t b) { return a && b && a <= cap / b; };
    if (!r || !prod(r->rows, r->inner) || !prod(r->inner, r->cols) || !prod(r->rows, r->cols) ||
        r->rows * r->cols > 20000000 / r->inner || !r->out || r->capacity < r->rows * r->cols ||
        !finite_f64(r->left, r->rows * r->inner) || !finite_f64(r->right, r->inner * r->cols)) {
        return NANAA_ERR_INVALID;
    }
    try {
        std::vector<double> o(r->rows * r->cols, 0.0);
        for (size_t i = 0; i < r->rows; ++i) {
            for (size_t k = 0; k < r->cols; ++k) {
                double sum = 0.0;
                for (size_t p = 0; p < r->inner; ++p) {
                    sum += r->left[i * r->inner + p] * r->right[p * r->cols + k];
                }
                if (!std::isfinite(sum)) return NANAA_ERR_NONFINITE;
                o[i * r->cols + k] = sum;
            }
        }
        std::memcpy(r->out, o.data(), o.size() * sizeof(double));
        return NANAA_OK;
    } catch (...) {
        return NANAA_ERR_ALLOC;
    }
}

intptr_t nqnx_softmax(const struct NqnxSoftmax* r) {
    constexpr size_t cap = 1000000;
    if (!r || !r->rows || !r->cols || r->rows > cap / r->cols || !r->out ||
        r->capacity < r->rows * r->cols || r->causal > 1 || !finite_f64(r->input, r->rows * r->cols)) {
        return NANAA_ERR_INVALID;
    }
    try {
        std::vector<double> o(r->rows * r->cols, 0.0);
        for (size_t i = 0; i < r->rows; ++i) {
            size_t n = r->causal ? std::min(r->cols, i + 1) : r->cols;
            const double* p = r->input + i * r->cols;
            double mx = *std::max_element(p, p + n);
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                o[i * r->cols + k] = std::exp(p[k] - mx);
                sum += o[i * r->cols + k];
            }
            for (size_t k = 0; k < n; ++k) o[i * r->cols + k] /= sum;
        }
        if (!finite_f64(o.data(), o.size())) return NANAA_ERR_NONFINITE;
        std::memcpy(r->out, o.data(), o.size() * sizeof(double));
        return NANAA_OK;
    } catch (...) {
        return NANAA_ERR_ALLOC;
    }
}

intptr_t nanaa_compress_nqnx_file(const char* input_path, const char* output_path) {
    if (!input_path || !output_path) return NANAA_ERR_INVALID;
    std::vector<uint8_t> raw;
    std::string err;
    if (!nanaa::read_file_bytes(input_path, raw, err)) return NANAA_ERR_IO;

    nanaa::NqnxContainer c;
    if (!nanaa::decode_nqnx(raw, c, err)) return NANAA_ERR_FORMAT;

    GraphModel gm;
    if (!parse_nqnx_model_meta(c, gm, err)) return NANAA_ERR_FORMAT;

    const auto* ws = c.find_section(nanaa::NQNX_SEC_WEIGHTS);
    if (!ws) return NANAA_ERR_FORMAT;

    auto* inits = gm.raw_meta.get_mut("initializers");
    if (!inits || inits->kind != nanaa::NqValue::Kind::Array) return NANAA_ERR_FORMAT;

    // Upgrade to nqnx-model-2 / opset 2 so b158 is valid
    gm.raw_meta.set("schema", nanaa::NqValue::make_string("nqnx-model-2"));
    gm.raw_meta.set("opset", nanaa::NqValue::make_int(2));

    std::vector<uint8_t> new_weights;
    for (auto& init : inits->arr_val) {
        const auto* dt = init.get("dtype");
        const auto* sh = init.get("shape");
        const auto* off = init.get("offset");
        const auto* len = init.get("length");
        const auto* sc = init.get("scale");
        if (!dt || !sh || !off || !len) return NANAA_ERR_FORMAT;

        size_t count = shape_count(*sh);
        size_t o = static_cast<size_t>(off->as_int());
        size_t l = static_cast<size_t>(len->as_int());
        if (o + l > ws->bytes.size()) return NANAA_ERR_FORMAT;

        std::vector<float> f32;
        if (!nanaa::unpack_weights_f32(ws->bytes.data() + o, l, dt->str_val, count,
                                       sc ? sc->as_double() : 0.0, sc != nullptr, f32, err)) {
            return NANAA_ERR_FORMAT;
        }

        std::vector<uint8_t> packed;
        double scale = 1.0;
        if (!nanaa::pack_weights_b158(f32.data(), count, packed, scale, err)) {
            return NANAA_ERR_NONFINITE;
        }

        size_t aligned_off = (new_weights.size() + 63) & ~size_t(63);
        new_weights.resize(aligned_off + packed.size(), 0);
        if (!packed.empty()) std::memcpy(new_weights.data() + aligned_off, packed.data(), packed.size());

        init.set("dtype", nanaa::NqValue::make_string("b158"));
        init.set("offset", nanaa::NqValue::make_int(static_cast<int64_t>(aligned_off)));
        init.set("length", nanaa::NqValue::make_int(static_cast<int64_t>(packed.size())));
        init.set("scale", nanaa::NqValue::make_double(scale));
    }

    std::string meta_str = encode_nqnx_model_meta(gm.raw_meta, true, false);
    nanaa::NqnxContainer out_c;
    out_c.container_kind = nanaa::NQNX_KIND_MODEL;
    out_c.abi_version = 1;
    out_c.schema_id = nanaa::NQNX_SCHEMA_L3;
    out_c.flags = 0;

    nanaa::NqnxSection s_meta;
    s_meta.kind = nanaa::NQNX_SEC_META;
    s_meta.alignment = 8;
    s_meta.element_count = meta_str.size();
    s_meta.bytes.assign(meta_str.begin(), meta_str.end());

    nanaa::NqnxSection s_w;
    s_w.kind = nanaa::NQNX_SEC_WEIGHTS;
    s_w.alignment = 64;
    s_w.element_count = new_weights.size();
    s_w.bytes = std::move(new_weights);

    out_c.sections = {std::move(s_meta), std::move(s_w)};
    std::vector<uint8_t> out_bytes;
    if (!nanaa::encode_nqnx(out_c, out_bytes, err)) return NANAA_ERR_FORMAT;
    if (!nanaa::write_file_bytes(output_path, out_bytes.data(), out_bytes.size(), err)) return NANAA_ERR_IO;
    return NANAA_OK;
}

intptr_t nanaa_compress_external_dir(const char* input_dir, const char* output_dir, int keep_norms_f32) {
    if (!input_dir || !output_dir) return NANAA_ERR_INVALID;
    fs::path in_root(input_dir);
    fs::path out_root(output_dir);

    fs::path nqonl_path = in_root / "model.nqonl";
    fs::path nqon_path = in_root / "model.nqon";
    std::string err;

    nanaa::NqValue config;
    std::vector<nanaa::NqValue> tensors;

    if (fs::exists(nqonl_path)) {
        if (fs::exists(nqon_path)) return NANAA_ERR_FORMAT;
        std::vector<uint8_t> mb;
        if (!nanaa::read_file_bytes(nqonl_path.string(), mb, err)) return NANAA_ERR_IO;
        std::istringstream iss(std::string(mb.begin(), mb.end()));
        std::string line;
        bool got_header = false;
        while (std::getline(iss, line)) {
            if (line.empty()) continue;
            nanaa::NqValue r;
            if (!nanaa::parse_nqonl_record(line, r, err)) return NANAA_ERR_FORMAT;
            const auto* rec = r.get("record");
            if (!rec) return NANAA_ERR_FORMAT;
            if (!got_header) {
                if (rec->str_val != "model" || !r.get("config")) return NANAA_ERR_FORMAT;
                config = *r.get("config");
                got_header = true;
            } else {
                if (rec->str_val != "tensor" || !r.get("value")) return NANAA_ERR_FORMAT;
                tensors.push_back(*r.get("value"));
            }
        }
        if (!got_header) return NANAA_ERR_FORMAT;
    } else if (fs::exists(nqon_path)) {
        std::vector<uint8_t> mb;
        if (!nanaa::read_file_bytes(nqon_path.string(), mb, err)) return NANAA_ERR_IO;
        nanaa::NqValue m;
        if (!nanaa::parse_nqon(std::string(mb.begin(), mb.end()), m, err)) return NANAA_ERR_FORMAT;
        if (!m.get("config") || !m.get("tensors")) return NANAA_ERR_FORMAT;
        config = *m.get("config");
        tensors = m.get("tensors")->arr_val;
    } else {
        return NANAA_ERR_IO;
    }

    std::error_code ec;
    fs::create_directories(out_root, ec);
    if (ec) return NANAA_ERR_IO;

    std::string manifest_out;
    nanaa::NqValue hdr = nanaa::NqValue::make_object();
    hdr.set("record", nanaa::NqValue::make_string("model"));
    hdr.set("schema", nanaa::NqValue::make_string("nqnx-external-transformer-lines-2"));
    hdr.set("config", config);
    manifest_out += nanaa::stringify_nqonl_record(hdr) + "\n";

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto& td = tensors[i];
        const auto* name = td.get("name");
        const auto* shape = td.get("shape");
        const auto* dtype = td.get("dtype");
        const auto* file = td.get("file");
        const auto* sha = td.get("sha256");
        const auto* sc = td.get("scale");
        if (!name || !shape || !dtype || !file || !sha) return NANAA_ERR_FORMAT;

        std::vector<uint8_t> wbytes;
        if (!nanaa::read_file_bytes((in_root / file->str_val).string(), wbytes, err)) return NANAA_ERR_IO;
        if (nanaa::Sha256::hex(wbytes.data(), wbytes.size()) != sha->str_val) return NANAA_ERR_FORMAT;

        size_t count = shape_count(*shape);
        std::vector<float> f32;
        if (!nanaa::unpack_weights_f32(wbytes.data(), wbytes.size(), dtype->str_val, count,
                                       sc ? sc->as_double() : 0.0, sc != nullptr, f32, err)) {
            return NANAA_ERR_FORMAT;
        }

        bool is_norm = (shape->arr_val.size() == 1);
        std::string new_dtype = (keep_norms_f32 && is_norm) ? "f32" : "b158";
        std::vector<uint8_t> out_w;
        double new_scale = 0.0;
        bool has_new_scale = false;

        if (new_dtype == "f32") {
            out_w.resize(f32.size() * 4);
            for (size_t j = 0; j < f32.size(); ++j) {
                uint32_t u;
                std::memcpy(&u, &f32[j], 4);
                out_w[j * 4 + 0] = static_cast<uint8_t>(u & 0xffU);
                out_w[j * 4 + 1] = static_cast<uint8_t>((u >> 8) & 0xffU);
                out_w[j * 4 + 2] = static_cast<uint8_t>((u >> 16) & 0xffU);
                out_w[j * 4 + 3] = static_cast<uint8_t>((u >> 24) & 0xffU);
            }
        } else {
            if (!nanaa::pack_weights_b158(f32.data(), count, out_w, new_scale, err)) {
                return NANAA_ERR_NONFINITE;
            }
            has_new_scale = true;
        }

        char fname[32];
        std::snprintf(fname, sizeof(fname), "%08zu.bin", i);
        if (!nanaa::write_file_bytes((out_root / fname).string(), out_w.data(), out_w.size(), err)) {
            return NANAA_ERR_IO;
        }

        nanaa::NqValue new_td = nanaa::NqValue::make_object();
        new_td.set("name", *name);
        new_td.set("shape", *shape);
        new_td.set("dtype", nanaa::NqValue::make_string(new_dtype));
        new_td.set("file", nanaa::NqValue::make_string(fname));
        new_td.set("bytes", nanaa::NqValue::make_int(static_cast<int64_t>(out_w.size())));
        new_td.set("sha256", nanaa::NqValue::make_string(nanaa::Sha256::hex(out_w.data(), out_w.size())));
        if (has_new_scale) new_td.set("scale", nanaa::NqValue::make_double(new_scale));

        nanaa::NqValue rec = nanaa::NqValue::make_object();
        rec.set("record", nanaa::NqValue::make_string("tensor"));
        rec.set("value", std::move(new_td));
        manifest_out += nanaa::stringify_nqonl_record(rec) + "\n";
    }

    if (!nanaa::write_file_bytes((out_root / "model.nqonl").string(),
                                 reinterpret_cast<const uint8_t*>(manifest_out.data()),
                                 manifest_out.size(), err)) {
        return NANAA_ERR_IO;
    }
    return NANAA_OK;
}

intptr_t nanaa_run_nqnx_file(
    const char* model_path,
    const double* input_data,
    size_t input_len,
    double* output_data,
    size_t output_capacity,
    size_t* out_len) {
    if (!model_path || !out_len) return NANAA_ERR_INVALID;
    std::vector<uint8_t> raw;
    std::string err;
    if (!nanaa::read_file_bytes(model_path, raw, err)) return NANAA_ERR_IO;

    nanaa::NqnxContainer c;
    if (!nanaa::decode_nqnx(raw, c, err)) return NANAA_ERR_FORMAT;
    GraphModel gm;
    if (!parse_nqnx_model_meta(c, gm, err)) return NANAA_ERR_FORMAT;

    const auto* ws = c.find_section(nanaa::NQNX_SEC_WEIGHTS);
    if (!ws) return NANAA_ERR_FORMAT;

    struct TensorData {
        std::vector<size_t> shape;
        std::vector<double> f64;
        bool is_b158 = false;
        std::vector<uint8_t> b158_bytes;
        double b158_scale = 1.0;
    };
    std::map<std::string, TensorData> env;

    // Bind initializers
    if (const auto* inits = gm.raw_meta.get("initializers")) {
        for (const auto& x : inits->arr_val) {
            std::string name = x.get("name")->str_val;
            std::string dtype = x.get("dtype")->str_val;
            const auto& sh = x.get("shape")->arr_val;
            size_t off = static_cast<size_t>(x.get("offset")->as_int());
            size_t len = static_cast<size_t>(x.get("length")->as_int());
            const auto* sc = x.get("scale");
            if (off + len > ws->bytes.size()) return NANAA_ERR_FORMAT;

            TensorData td;
            for (const auto& d : sh) td.shape.push_back(static_cast<size_t>(d.as_int()));
            size_t cnt = shape_count(*x.get("shape"));

            std::vector<float> f32;
            if (!nanaa::unpack_weights_f32(ws->bytes.data() + off, len, dtype, cnt,
                                           sc ? sc->as_double() : 0.0, sc != nullptr, f32, err)) {
                return NANAA_ERR_FORMAT;
            }
            td.f64.assign(f32.begin(), f32.end());
            if (dtype == "b158") {
                td.is_b158 = true;
                td.b158_bytes.assign(ws->bytes.begin() + static_cast<ptrdiff_t>(off),
                                     ws->bytes.begin() + static_cast<ptrdiff_t>(off + len));
                td.b158_scale = sc->as_double();
            }
            env[name] = std::move(td);
        }
    }

    // Bind single input (or first input)
    const auto* inputs = gm.raw_meta.get("inputs");
    if (!inputs || inputs->arr_val.size() != 1) return NANAA_ERR_FORMAT;
    {
        const auto& inp = inputs->arr_val[0];
        std::string name = inp.get("name")->str_val;
        size_t cnt = shape_count(*inp.get("shape"));
        if (cnt != input_len || !finite_f64(input_data, input_len)) return NANAA_ERR_INVALID;
        TensorData td;
        for (const auto& d : inp.get("shape")->arr_val) td.shape.push_back(static_cast<size_t>(d.as_int()));
        td.f64.assign(input_data, input_data + input_len);
        env[name] = std::move(td);
    }

    // Execute nodes
    const auto* nodes = gm.raw_meta.get("nodes");
    if (!nodes) return NANAA_ERR_FORMAT;
    for (const auto& node : nodes->arr_val) {
        std::string op = node.get("op")->str_val;
        const auto& ins = node.get("inputs")->arr_val;
        std::string out_name = node.get("output")->str_val;
        if (ins.empty() || env.find(ins[0].str_val) == env.end()) return NANAA_ERR_FORMAT;
        const auto& A = env[ins[0].str_val];
        TensorData out;

        if (op == "MatMul") {
            if (ins.size() != 2 || env.find(ins[1].str_val) == env.end()) return NANAA_ERR_FORMAT;
            const auto& B = env[ins[1].str_val];
            if (A.shape.size() != 2 || B.shape.size() != 2 || A.shape[1] != B.shape[0]) return NANAA_ERR_FORMAT;
            size_t M = A.shape[0], K = A.shape[1], N = B.shape[1];
            out.shape = {M, N};
            out.f64.assign(M * N, 0.0);
            for (size_t i = 0; i < M; ++i) {
                for (size_t j = 0; j < N; ++j) {
                    double s = 0.0;
                    for (size_t p = 0; p < K; ++p) s += A.f64[i * K + p] * B.f64[p * N + j];
                    out.f64[i * N + j] = s;
                }
            }
        } else if (op == "Transpose") {
            if (A.shape.size() != 2) return NANAA_ERR_FORMAT;
            size_t R = A.shape[0], C = A.shape[1];
            out.shape = {C, R};
            out.f64.resize(R * C);
            for (size_t r = 0; r < R; ++r)
                for (size_t k = 0; k < C; ++k)
                    out.f64[k * R + r] = A.f64[r * C + k];
        } else if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
            if (ins.size() != 2 || env.find(ins[1].str_val) == env.end()) return NANAA_ERR_FORMAT;
            const auto& B = env[ins[1].str_val];
            if (A.shape != B.shape) return NANAA_ERR_FORMAT;
            out.shape = A.shape;
            out.f64.resize(A.f64.size());
            for (size_t i = 0; i < A.f64.size(); ++i) {
                if (op == "Add") out.f64[i] = A.f64[i] + B.f64[i];
                else if (op == "Sub") out.f64[i] = A.f64[i] - B.f64[i];
                else if (op == "Mul") out.f64[i] = A.f64[i] * B.f64[i];
                else out.f64[i] = A.f64[i] / B.f64[i];
            }
        } else if (op == "Identity" || op == "Relu" || op == "Sigmoid" || op == "Silu" || op == "Gelu") {
            out.shape = A.shape;
            out.f64.resize(A.f64.size());
            for (size_t i = 0; i < A.f64.size(); ++i) {
                double z = A.f64[i];
                if (op == "Identity") out.f64[i] = z;
                else if (op == "Relu") out.f64[i] = std::max(0.0, z);
                else if (op == "Sigmoid") out.f64[i] = 1.0 / (1.0 + std::exp(-z));
                else if (op == "Silu") out.f64[i] = z / (1.0 + std::exp(-z));
                else out.f64[i] = 0.5 * z * (1.0 + std::tanh(std::sqrt(2.0 / M_PI) * (z + 0.044715 * z * z * z)));
            }
        } else if (op == "Softmax" || op == "LayerNorm" || op == "RmsNorm") {
            if (A.shape.empty()) return NANAA_ERR_FORMAT;
            size_t n = A.shape.back();
            out.shape = A.shape;
            out.f64.resize(A.f64.size());
            for (size_t i = 0; i < A.f64.size(); i += n) {
                double mean = 0.0, ss = 0.0, mx = -INFINITY;
                for (size_t j = 0; j < n; ++j) { mean += A.f64[i + j]; mx = std::max(mx, A.f64[i + j]); }
                mean = (op == "LayerNorm") ? mean / static_cast<double>(n) : 0.0;
                for (size_t j = 0; j < n; ++j) {
                    ss += (op == "Softmax") ? std::exp(A.f64[i + j] - mx) : (A.f64[i + j] - mean) * (A.f64[i + j] - mean);
                }
                for (size_t j = 0; j < n; ++j) {
                    out.f64[i + j] = (op == "Softmax")
                        ? std::exp(A.f64[i + j] - mx) / ss
                        : (A.f64[i + j] - mean) / std::sqrt(ss / static_cast<double>(n) + 1e-5);
                }
            }
        } else {
            return NANAA_ERR_FORMAT;
        }
        if (!finite_f64(out.f64.data(), out.f64.size())) return NANAA_ERR_NONFINITE;
        env[out_name] = std::move(out);
    }

    const auto* outputs = gm.raw_meta.get("outputs");
    if (!outputs || outputs->arr_val.empty()) return NANAA_ERR_FORMAT;
    const auto& out_t = env[outputs->arr_val[0].str_val];
    *out_len = out_t.f64.size();
    if (output_capacity < *out_len) return NANAA_ERR_INVALID;
    if (*out_len > 0 && output_data) {
        std::memcpy(output_data, out_t.f64.data(), *out_len * sizeof(double));
    }
    return NANAA_OK;
}

intptr_t nanaa_generate_transformer(
    const char* model_dir,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    size_t new_tokens,
    int32_t* out_tokens,
    size_t out_capacity) {
    if (!model_dir || !prompt_tokens || prompt_len == 0 || out_capacity < new_tokens) {
        return NANAA_ERR_INVALID;
    }
    fs::path root(model_dir);
    std::string err;
    nanaa::NqValue config;
    std::vector<nanaa::NqValue> tdescs;

    if (fs::exists(root / "model.nqonl")) {
        std::vector<uint8_t> mb;
        if (!nanaa::read_file_bytes((root / "model.nqonl").string(), mb, err)) return NANAA_ERR_IO;
        std::istringstream iss(std::string(mb.begin(), mb.end()));
        std::string line;
        bool got_hdr = false;
        while (std::getline(iss, line)) {
            if (line.empty()) continue;
            nanaa::NqValue r;
            if (!nanaa::parse_nqonl_record(line, r, err)) return NANAA_ERR_FORMAT;
            const auto* rec = r.get("record");
            if (!rec) return NANAA_ERR_FORMAT;
            if (!got_hdr) {
                if (rec->str_val != "model" || !r.get("config")) return NANAA_ERR_FORMAT;
                config = *r.get("config");
                got_hdr = true;
            } else {
                if (rec->str_val != "tensor" || !r.get("value")) return NANAA_ERR_FORMAT;
                tdescs.push_back(*r.get("value"));
            }
        }
        if (!got_hdr) return NANAA_ERR_FORMAT;
    } else if (fs::exists(root / "model.nqon")) {
        std::vector<uint8_t> mb;
        if (!nanaa::read_file_bytes((root / "model.nqon").string(), mb, err)) return NANAA_ERR_IO;
        nanaa::NqValue m;
        if (!nanaa::parse_nqon(std::string(mb.begin(), mb.end()), m, err)) return NANAA_ERR_FORMAT;
        if (!m.get("config") || !m.get("tensors")) return NANAA_ERR_FORMAT;
        config = *m.get("config");
        tdescs = m.get("tensors")->arr_val;
    } else {
        return NANAA_ERR_IO;
    }

    size_t vocab = static_cast<size_t>(config.get("vocab")->as_int());
    size_t hidden = static_cast<size_t>(config.get("hidden")->as_int());
    size_t heads = static_cast<size_t>(config.get("heads")->as_int());
    size_t layers = static_cast<size_t>(config.get("layers")->as_int());
    size_t ffn = static_cast<size_t>(config.get("ffn")->as_int());
    size_t context = static_cast<size_t>(config.get("context")->as_int());
    double eps = config.get("epsilon")->as_double(1e-5);
    double rope_theta = config.get("rope_theta")->as_double(10000.0);
    if (vocab == 0 || hidden == 0 || heads == 0 || hidden % heads != 0 || prompt_len + new_tokens > context) {
        return NANAA_ERR_FORMAT;
    }
    size_t head_dim = hidden / heads;

    struct ExtTensor {
        size_t rows = 0, cols = 0;
        std::string dtype;
        double scale = 1.0;
        std::vector<uint8_t> raw;
        std::vector<double> f64;
    };
    std::map<std::string, ExtTensor> weights;
    for (const auto& td : tdescs) {
        std::string name = td.get("name")->str_val;
        const auto& sh = td.get("shape")->arr_val;
        std::string dtype = td.get("dtype")->str_val;
        std::string file = td.get("file")->str_val;
        std::string sha = td.get("sha256")->str_val;
        const auto* sc = td.get("scale");

        ExtTensor et;
        et.rows = static_cast<size_t>(sh[0].as_int());
        et.cols = sh.size() > 1 ? static_cast<size_t>(sh[1].as_int()) : 1;
        et.dtype = dtype;
        et.scale = sc ? sc->as_double(1.0) : 1.0;

        if (!nanaa::read_file_bytes((root / file).string(), et.raw, err)) return NANAA_ERR_IO;
        if (nanaa::Sha256::hex(et.raw.data(), et.raw.size()) != sha) return NANAA_ERR_FORMAT;

        size_t cnt = et.rows * et.cols;
        if (dtype != "b158") {
            std::vector<float> f32;
            if (!nanaa::unpack_weights_f32(et.raw.data(), et.raw.size(), dtype, cnt,
                                           et.scale, sc != nullptr, f32, err)) {
                return NANAA_ERR_FORMAT;
            }
            et.f64.assign(f32.begin(), f32.end());
            et.raw.clear();
        } else {
            if (!validate_b158_buffer(et.raw.data(), et.raw.size(), cnt)) return NANAA_ERR_FORMAT;
        }
        weights[name] = std::move(et);
    }

    auto matvec = [&](const std::string& name, const std::vector<double>& x, std::vector<double>& out) -> bool {
        const auto& w = weights.at(name);
        out.resize(w.rows);
        if (w.dtype == "b158") {
            return nanaa_ternary_matvec_f64(w.raw.data(), w.raw.size(), w.rows, w.cols,
                                            w.scale, x.data(), out.data(), out.size()) == NANAA_OK;
        }
        for (size_t r = 0; r < w.rows; ++r) {
            double s = 0.0;
            const double* row = w.f64.data() + r * w.cols;
            for (size_t c = 0; c < w.cols; ++c) s += row[c] * x[c];
            out[r] = s;
        }
        return true;
    };

    auto rmsnorm = [&](const std::string& name, const std::vector<double>& x, std::vector<double>& out) {
        const auto& w = weights.at(name);
        double ss = 0.0;
        for (double v : x) ss += v * v;
        double inv = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + eps);
        out.resize(x.size());
        if (w.dtype == "b158") {
            for (size_t i = 0; i < x.size(); ++i) {
                uint8_t code = (w.raw[i >> 2] >> ((i & 3U) * 2U)) & 0x03U;
                out[i] = x[i] * inv * (static_cast<double>(decode_b158_code(code)) * w.scale);
            }
        } else {
            for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * inv * w.f64[i];
        }
    };

    std::vector<double> inv_freq(head_dim / 2);
    for (size_t i = 0; i < head_dim / 2; ++i) {
        inv_freq[i] = std::pow(rope_theta, -static_cast<double>(2 * i) / static_cast<double>(head_dim));
    }

    auto rotate = [&](std::vector<double>& vec, size_t pos) {
        for (size_t h = 0; h < heads; ++h) {
            double* p = vec.data() + h * head_dim;
            for (size_t i = 0; i < head_dim / 2; ++i) {
                double ang = inv_freq[i] * static_cast<double>(pos);
                double co = std::cos(ang), si = std::sin(ang);
                double v0 = p[2 * i], v1 = p[2 * i + 1];
                p[2 * i] = v0 * co - v1 * si;
                p[2 * i + 1] = v0 * si + v1 * co;
            }
        }
    };

    std::vector<double> k_cache(layers * context * hidden, 0.0);
    std::vector<double> v_cache(layers * context * hidden, 0.0);

    auto step_token = [&](int32_t tok, size_t pos, std::vector<double>& logits) -> bool {
        if (tok < 0 || static_cast<size_t>(tok) >= vocab) return false;
        std::vector<double> x(hidden, 0.0);
        const auto& emb = weights.at("embedding");
        if (emb.dtype == "b158") {
            size_t base = static_cast<size_t>(tok) * hidden;
            for (size_t i = 0; i < hidden; ++i) {
                size_t idx = base + i;
                uint8_t code = (emb.raw[idx >> 2] >> ((idx & 3U) * 2U)) & 0x03U;
                x[i] = static_cast<double>(decode_b158_code(code)) * emb.scale;
            }
        } else {
            const double* row = emb.f64.data() + static_cast<size_t>(tok) * hidden;
            std::memcpy(x.data(), row, hidden * sizeof(double));
        }

        std::vector<double> z, q, k, v, att(hidden), o_proj, g, up, ffn_in, down;
        for (size_t l = 0; l < layers; ++l) {
            std::string p = "layer." + std::to_string(l) + ".";
            rmsnorm(p + "attn_norm", x, z);
            if (!matvec(p + "q", z, q) || !matvec(p + "k", z, k) || !matvec(p + "v", z, v)) return false;
            rotate(q, pos);
            rotate(k, pos);

            std::memcpy(k_cache.data() + (l * context + pos) * hidden, k.data(), hidden * sizeof(double));
            std::memcpy(v_cache.data() + (l * context + pos) * hidden, v.data(), hidden * sizeof(double));

            std::fill(att.begin(), att.end(), 0.0);
            double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(head_dim));
            std::vector<double> scores(pos + 1);
            for (size_t h = 0; h < heads; ++h) {
                double mx = -INFINITY;
                for (size_t t = 0; t <= pos; ++t) {
                    const double* kt = k_cache.data() + (l * context + t) * hidden + h * head_dim;
                    double dot = 0.0;
                    for (size_t d = 0; d < head_dim; ++d) dot += q[h * head_dim + d] * kt[d];
                    scores[t] = dot * inv_sqrt_d;
                    mx = std::max(mx, scores[t]);
                }
                double sum = 0.0;
                for (size_t t = 0; t <= pos; ++t) { scores[t] = std::exp(scores[t] - mx); sum += scores[t]; }
                for (size_t t = 0; t <= pos; ++t) {
                    double w = scores[t] / sum;
                    const double* vt = v_cache.data() + (l * context + t) * hidden + h * head_dim;
                    for (size_t d = 0; d < head_dim; ++d) att[h * head_dim + d] += w * vt[d];
                }
            }
            if (!matvec(p + "o", att, o_proj)) return false;
            for (size_t i = 0; i < hidden; ++i) x[i] += o_proj[i];

            rmsnorm(p + "ffn_norm", x, z);
            if (!matvec(p + "gate", z, g) || !matvec(p + "up", z, up)) return false;
            ffn_in.resize(ffn);
            for (size_t i = 0; i < ffn; ++i) {
                double gc = std::max(-80.0, std::min(80.0, g[i]));
                double silu = g[i] / (1.0 + std::exp(-gc));
                ffn_in[i] = silu * up[i];
            }
            if (!matvec(p + "down", ffn_in, down)) return false;
            for (size_t i = 0; i < hidden; ++i) x[i] += down[i];
        }

        rmsnorm("final_norm", x, z);
        if (!matvec("lm_head", z, logits)) return false;
        return finite_f64(logits.data(), logits.size());
    };

    std::vector<double> logits;
    size_t pos = 0;
    for (size_t i = 0; i < prompt_len; ++i) {
        if (!step_token(prompt_tokens[i], pos++, logits)) return NANAA_ERR_FORMAT;
    }
    for (size_t i = 0; i < new_tokens; ++i) {
        int32_t best = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        out_tokens[i] = best;
        if (!step_token(best, pos++, logits)) return NANAA_ERR_FORMAT;
    }
    return NANAA_OK;
}

}  // extern "C"
