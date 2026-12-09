// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 VecSzn and the PolyStrata contributors
//
// Design informed by:
// - MiniMax MFlashKV (MIT, Copyright (c) 2026 MiniMax-AI)
// - Basalt PR #1820 (MIT, Copyright (c) 2026 Jesus Gulfo / polackangry)
//
// Platform NVMe backing store for opt-in 3-tier KV cache SSD streaming (--kv-ssd).
// Uses temporary OS files only (FILE_FLAG_DELETE_ON_CLOSE on Windows, immediate unlink() on POSIX),
// 4 KiB-aligned direct I/O, and contiguous run-length coalescing up to 64 KiB.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::platform {

struct KvSsdReadReq {
    uint64_t block_idx = 0;
    void* dst_aligned = nullptr;
    uint32_t bytes = 0;
    uint32_t tag = 0;
};

struct KvSsdWriteReq {
    uint64_t block_idx = 0;
    const void* src_aligned = nullptr;
    uint32_t bytes = 0;
};

struct KvSsdStoreStats {
    uint64_t read_ops = 0;
    uint64_t read_bytes = 0;
    uint64_t write_ops = 0;
    uint64_t write_bytes = 0;
    uint64_t coalesced_ops = 0;
    bool using_ioring = false;
};

class KvSsdStore {
public:
    KvSsdStore();
    ~KvSsdStore();
    KvSsdStore(const KvSsdStore&) = delete;
    KvSsdStore& operator=(const KvSsdStore&) = delete;

    bool open(const std::string& dir, uint64_t max_blocks, uint32_t block_bytes, std::string& err);
    void close();
    bool register_buffer(void* aligned_buf, size_t bytes, uint32_t& buf_id);
    bool read_batch(const KvSsdReadReq* reqs, int count, std::string& err);
    bool write_batch(const KvSsdWriteReq* reqs, int count, std::string& err);

    KvSsdStoreStats stats() const;
    bool is_open() const;
    uint32_t block_bytes() const;
    uint64_t max_blocks() const;
    std::string temp_path() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

void* kv_ssd_aligned_alloc(size_t bytes, size_t alignment = 4096);
void kv_ssd_aligned_free(void* p);

}  // namespace strata::platform
