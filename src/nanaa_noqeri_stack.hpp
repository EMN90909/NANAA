#pragma once

#include "nanaa_kernels.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace nanaa {

/* Leash: 64-byte aligned bounded arena lifetime owner */
class LeashArena {
public:
    explicit LeashArena(size_t capacity_bytes = 64 * 1024 * 1024)
        : capacity_(capacity_bytes) {}

    ~LeashArena() { release_all(); }

    LeashArena(const LeashArena&) = delete;
    LeashArena& operator=(const LeashArena&) = delete;

    void* alloc_aligned(size_t bytes, size_t alignment = 64) {
        if (bytes == 0) return nullptr;
        if (used_ + bytes > capacity_) return nullptr;
        size_t a = std::max<size_t>(alignment, sizeof(void*));
        size_t padded = (bytes + a - 1) & ~(a - 1);
        void* p = std::aligned_alloc(a, padded);
        if (!p) return nullptr;
        std::memset(p, 0, padded);
        blocks_.push_back(p);
        used_ += bytes;
        return p;
    }

    void release_all() {
        for (void* p : blocks_) std::free(p);
        blocks_.clear();
        used_ = 0;
    }

    size_t used_bytes() const { return used_; }
    size_t capacity_bytes() const { return capacity_; }

private:
    size_t capacity_;
    size_t used_ = 0;
    std::vector<void*> blocks_;
};

/* Etch: ISA specialization & hardware capability selection */
inline nanaa_cpu_arch_t etch_select_arch() {
#if defined(__AVX2__) || defined(__AVX512F__) || defined(__SSE2__) || defined(__ARM_NEON)
    return NANAA_ARCH_SIMD;
#elif defined(__x86_64__) || defined(_M_X64)
    return NANAA_ARCH_CISC;
#elif defined(__aarch64__) || defined(__riscv)
    return NANAA_ARCH_RISC;
#else
    return NANAA_ARCH_ACCUMULATOR;
#endif
}

/* NIR: Validated compute kernel dispatch descriptor */
struct NirComputeNode {
    std::string op;
    nanaa_kernel_kind_t kernel = NANAA_KERNEL_B158;
    nanaa_cpu_arch_t arch = NANAA_ARCH_AUTO;
    size_t rows = 0;
    size_t cols = 0;
    uint64_t work_budget = 2000000000ULL;

    bool validate() const {
        if (rows == 0 || cols == 0) return false;
        if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) > work_budget) return false;
        return true;
    }
};

/* Swarm: Bounded parallel-for worker pool (matches Noqeri Compute ABI) */
template <typename Fn>
inline void swarm_parallel_for(size_t begin, size_t end, size_t grain, Fn&& fn) {
    if (begin >= end) return;
    size_t total = end - begin;
    if (total <= grain || total < 8) {
        fn(begin, end);
        return;
    }
    unsigned hw = std::thread::hardware_concurrency();
    size_t n_workers = std::min<size_t>(hw ? hw : 4, 8);
    n_workers = std::min(n_workers, (total + grain - 1) / grain);
    if (n_workers <= 1) {
        fn(begin, end);
        return;
    }

    std::atomic<size_t> cursor{begin};
    std::vector<std::thread> pool;
    pool.reserve(n_workers - 1);
    for (size_t t = 0; t < n_workers - 1; ++t) {
        pool.emplace_back([&]() {
            for (;;) {
                size_t s = cursor.fetch_add(grain, std::memory_order_relaxed);
                if (s >= end) break;
                size_t e = std::min(end, s + grain);
                fn(s, e);
            }
        });
    }
    for (;;) {
        size_t s = cursor.fetch_add(grain, std::memory_order_relaxed);
        if (s >= end) break;
        size_t e = std::min(end, s + grain);
        fn(s, e);
    }
    for (auto& th : pool) th.join();
}

/* Loom: Embedded model/asset descriptor */
struct LoomAssetDescriptor {
    const char* name;
    size_t byte_size;
    nanaa_kernel_kind_t kernel;
};

}  // namespace nanaa
