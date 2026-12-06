#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace nanaa {

struct NqValue {
    enum class Kind { Null, Bool, Int, Double, String, Array, Object };

    Kind kind = Kind::Null;
    bool bool_val = false;
    int64_t int_val = 0;
    double double_val = 0.0;
    std::string str_val;
    std::vector<NqValue> arr_val;
    std::vector<std::pair<std::string, NqValue>> obj_val;

    static NqValue make_null() { return NqValue{}; }
    static NqValue make_bool(bool v) {
        NqValue x; x.kind = Kind::Bool; x.bool_val = v; return x;
    }
    static NqValue make_int(int64_t v) {
        NqValue x; x.kind = Kind::Int; x.int_val = v; x.double_val = static_cast<double>(v); return x;
    }
    static NqValue make_double(double v) {
        NqValue x; x.kind = Kind::Double; x.double_val = v; return x;
    }
    static NqValue make_string(std::string v) {
        NqValue x; x.kind = Kind::String; x.str_val = std::move(v); return x;
    }
    static NqValue make_array(std::vector<NqValue> v = {}) {
        NqValue x; x.kind = Kind::Array; x.arr_val = std::move(v); return x;
    }
    static NqValue make_object(std::vector<std::pair<std::string, NqValue>> v = {}) {
        NqValue x; x.kind = Kind::Object; x.obj_val = std::move(v); return x;
    }

    const NqValue* get(const std::string& key) const {
        if (kind != Kind::Object) return nullptr;
        for (const auto& kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    NqValue* get_mut(const std::string& key) {
        if (kind != Kind::Object) return nullptr;
        for (auto& kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    void set(const std::string& key, NqValue val) {
        if (kind != Kind::Object) kind = Kind::Object;
        for (auto& kv : obj_val) {
            if (kv.first == key) {
                kv.second = std::move(val);
                return;
            }
        }
        obj_val.emplace_back(key, std::move(val));
    }

    double as_double(double fallback = 0.0) const {
        if (kind == Kind::Int) return static_cast<double>(int_val);
        if (kind == Kind::Double) return double_val;
        return fallback;
    }

    int64_t as_int(int64_t fallback = 0) const {
        if (kind == Kind::Int) return int_val;
        if (kind == Kind::Double) return static_cast<int64_t>(double_val);
        return fallback;
    }
};

/* NQON & NQONL parsers and serializers */
bool parse_nqon(const std::string& text, NqValue& out, std::string& err);
std::string stringify_nqon(const NqValue& v);

bool parse_nqonl_record(const std::string& line, NqValue& out, std::string& err);
std::string stringify_nqonl_record(const NqValue& v, bool legacy = false);

/* NQSV tabular parser */
struct NqsvTable {
    std::vector<std::string> columns;
    std::vector<std::vector<std::string>> rows;
};
bool parse_nqsv(const std::string& text, NqsvTable& out, std::string& err,
                char separator = ' ', bool has_header = true, bool quotes = true, bool inherit = false);

/* NQNX G1 binary container */
struct NqnxSection {
    uint16_t kind = 0;
    uint16_t flags = 0;
    uint32_t alignment = 8;
    uint64_t offset = 0;
    uint64_t element_count = 0;
    std::vector<uint8_t> bytes;
};

struct NqnxContainer {
    uint16_t container_kind = 0x100;
    uint16_t abi_version = 1;
    uint32_t schema_id = 0;
    uint32_t flags = 0;
    std::vector<NqnxSection> sections;

    const NqnxSection* find_section(uint16_t kind) const {
        for (const auto& s : sections) {
            if (s.kind == kind) return &s;
        }
        return nullptr;
    }
};

static constexpr uint32_t NQNX_SCHEMA_M1    = 0x4e514d31U;
static constexpr uint32_t NQNX_SCHEMA_M2    = 0x4e514d32U;
static constexpr uint32_t NQNX_SCHEMA_L2    = 0x4e514c32U;
static constexpr uint32_t NQNX_SCHEMA_L3    = 0x4e514c33U;
static constexpr uint16_t NQNX_KIND_MODEL   = 0x0100U;
static constexpr uint16_t NQNX_SEC_META     = 0x0100U;
static constexpr uint16_t NQNX_SEC_WEIGHTS  = 0x0101U;

bool decode_nqnx(const std::vector<uint8_t>& bytes, NqnxContainer& out, std::string& err);
bool encode_nqnx(const NqnxContainer& c, std::vector<uint8_t>& out, std::string& err);

/* Weight decoding/encoding helpers */
size_t dtype_storage_bytes(const std::string& dtype, size_t count);
bool unpack_weights_f32(const uint8_t* bytes, size_t len, const std::string& dtype,
                        size_t count, double scale, bool has_scale,
                        std::vector<float>& out, std::string& err);
bool pack_weights_b158(const float* src, size_t count,
                       std::vector<uint8_t>& out_bytes, double& out_scale, std::string& err);

/* File I/O helpers */
bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err);
bool write_file_bytes(const std::string& path, const uint8_t* data, size_t len, std::string& err);

}  // namespace nanaa
