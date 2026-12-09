// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 VecSzn and the PolyStrata contributors
//
// Design informed by:
// - MiniMax MFlashKV (MIT, Copyright (c) 2026 MiniMax-AI)
// - Basalt PR #1820 (MIT, Copyright (c) 2026 Jesus Gulfo / polackangry)
//
// Unit tests for strata::platform::KvSsdStore.

#include "strata/platform/kv_ssd_store.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using strata::platform::KvSsdReadReq;
using strata::platform::KvSsdStore;
using strata::platform::KvSsdStoreStats;
using strata::platform::KvSsdWriteReq;
using strata::platform::kv_ssd_aligned_alloc;
using strata::platform::kv_ssd_aligned_free;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

void fill_pattern(uint8_t* dst, size_t bytes, uint32_t block_idx) {
    for (size_t i = 0; i < bytes; ++i) {
        dst[i] = static_cast<uint8_t>((block_idx * 131u + i * 17u + 0x5Au) & 0xFFu);
    }
}

}  // namespace

int main() {
    try {
        KvSsdStore store;
        std::string err;

        // 1. Reject non-4 KiB aligned block_bytes and invalid counts.
        check(!store.open("", 64, 2048, err), "expected open() to reject 2048-byte blocks");
        check(!err.empty(), "expected error message for unaligned block_bytes");
        check(!store.is_open(), "store must remain closed after failed open");

        err.clear();
        check(!store.open("", 64, 5000, err), "expected open() to reject non-multiple-of-4096 block_bytes");
        err.clear();
        check(!store.open("", 64, 0, err), "expected open() to reject 0 block_bytes");
        err.clear();
        check(!store.open("", 0, 4096, err), "expected open() to reject 0 max_blocks");

        // 2. Open with max_blocks=128, block_bytes=4096 in default OS temp dir.
        constexpr uint64_t kMaxBlocks = 128;
        constexpr uint32_t kBlockBytes = 4096;
        constexpr int kNumBlocks = 32;

        err.clear();
        check(store.open("", kMaxBlocks, kBlockBytes, err),
              ("open() failed: " + err).c_str());
        check(store.is_open(), "store should be open");
        check(store.block_bytes() == kBlockBytes, "block_bytes mismatch");
        check(store.max_blocks() == kMaxBlocks, "max_blocks mismatch");

        const std::string created_path = store.temp_path();
        check(!created_path.empty(), "temp_path() must be non-empty when open");

        // Allocate separate aligned buffers per block so pointers are non-contiguous
        // (exercising bounce-buffer coalescing as well as sort + run-length merging).
        std::vector<uint8_t*> write_bufs(kNumBlocks, nullptr);
        std::vector<uint8_t*> read_bufs(kNumBlocks, nullptr);
        for (int i = 0; i < kNumBlocks; ++i) {
            write_bufs[i] = static_cast<uint8_t*>(kv_ssd_aligned_alloc(kBlockBytes, 4096));
            read_bufs[i]  = static_cast<uint8_t*>(kv_ssd_aligned_alloc(kBlockBytes, 4096));
            check(write_bufs[i] != nullptr && read_bufs[i] != nullptr, "aligned alloc failed");
            check((reinterpret_cast<uintptr_t>(write_bufs[i]) % 4096u) == 0, "write_buf not 4 KiB aligned");
            check((reinterpret_cast<uintptr_t>(read_bufs[i]) % 4096u) == 0, "read_buf not 4 KiB aligned");
            fill_pattern(write_bufs[i], kBlockBytes, static_cast<uint32_t>(i));
            std::memset(read_bufs[i], 0, kBlockBytes);
        }

        // Write 32 blocks in forward order.
        std::vector<KvSsdWriteReq> wreqs(kNumBlocks);
        for (int i = 0; i < kNumBlocks; ++i) {
            wreqs[i] = KvSsdWriteReq{static_cast<uint64_t>(i), write_bufs[i], kBlockBytes};
        }
        err.clear();
        check(store.write_batch(wreqs.data(), kNumBlocks, err),
              ("write_batch() failed: " + err).c_str());

        // Read back 32 blocks in reverse order (31 down to 0) to exercise sorting +
        // contiguous run-length coalescing up to 64 KiB.
        std::vector<KvSsdReadReq> rreqs(kNumBlocks);
        for (int i = 0; i < kNumBlocks; ++i) {
            const int blk = kNumBlocks - 1 - i;
            rreqs[i] = KvSsdReadReq{
                static_cast<uint64_t>(blk),
                read_bufs[blk],
                kBlockBytes,
                static_cast<uint32_t>(1000 + blk),
            };
        }
        err.clear();
        check(store.read_batch(rreqs.data(), kNumBlocks, err),
              ("read_batch() failed: " + err).c_str());

        // Verify bit-exact match for every block.
        for (int i = 0; i < kNumBlocks; ++i) {
            if (std::memcmp(write_bufs[i], read_bufs[i], kBlockBytes) != 0) {
                throw std::runtime_error("data mismatch at block " + std::to_string(i));
            }
        }

        // Verify stats.
        const KvSsdStoreStats st = store.stats();
        check(st.write_bytes == static_cast<uint64_t>(kNumBlocks) * kBlockBytes, "write_bytes mismatch");
        check(st.read_bytes == static_cast<uint64_t>(kNumBlocks) * kBlockBytes, "read_bytes mismatch");
        check(st.write_ops > 0, "write_ops should be > 0");
        check(st.read_ops > 0, "read_ops should be > 0");
        check(st.coalesced_ops > 0, "coalesced_ops should be > 0");

        // Verify out-of-range block rejection.
        KvSsdReadReq bad_req{kMaxBlocks, read_bufs[0], kBlockBytes, 0};
        err.clear();
        check(!store.read_batch(&bad_req, 1, err), "expected out-of-range read to fail");

        // Verify register_buffer + registered-buffer I/O roundtrip.
        uint8_t* reg_buf = static_cast<uint8_t*>(kv_ssd_aligned_alloc(kBlockBytes * 2, 4096));
        check(reg_buf != nullptr, "registered buffer alloc failed");
        uint32_t reg_id = 999u;
        check(store.register_buffer(reg_buf, kBlockBytes * 2, reg_id), "register_buffer() failed");
        check(reg_id == 0u, "expected first registered buffer id to be 0");
        fill_pattern(reg_buf, kBlockBytes, 99u);
        std::memset(reg_buf + kBlockBytes, 0, kBlockBytes);
        KvSsdWriteReq reg_w{64, reg_buf, kBlockBytes};
        err.clear();
        check(store.write_batch(&reg_w, 1, err), ("registered write_batch() failed: " + err).c_str());
        KvSsdReadReq reg_r{64, reg_buf + kBlockBytes, kBlockBytes, 99u};
        err.clear();
        check(store.read_batch(&reg_r, 1, err), ("registered read_batch() failed: " + err).c_str());
        check(std::memcmp(reg_buf, reg_buf + kBlockBytes, kBlockBytes) == 0,
              "registered buffer roundtrip data mismatch");

        for (int i = 0; i < kNumBlocks; ++i) {
            kv_ssd_aligned_free(write_bufs[i]);
            kv_ssd_aligned_free(read_bufs[i]);
        }

        // 3. Verify close() removes the temporary backing file.
        store.close();
        kv_ssd_aligned_free(reg_buf);
        check(!store.is_open(), "store should be closed after close()");
        check(!std::filesystem::exists(created_path),
              ("temp backing file still exists after close(): " + created_path).c_str());

        std::cout << "kv_ssd_store_test: PASS (using_ioring=" << (st.using_ioring ? 1 : 0)
                  << ", read_ops=" << st.read_ops
                  << ", write_ops=" << st.write_ops
                  << ", coalesced_ops=" << st.coalesced_ops << ")\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "kv_ssd_store_test: FAIL: " << e.what() << '\n';
        return 1;
    }
}
