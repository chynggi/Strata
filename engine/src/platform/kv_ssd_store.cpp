// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 VecSzn and the PolyStrata contributors
//
// Design informed by:
// - MiniMax MFlashKV (MIT, Copyright (c) 2026 MiniMax-AI)
// - Basalt PR #1820 (MIT, Copyright (c) 2026 Jesus Gulfo / polackangry)
//
// Platform NVMe backing store implementation for --kv-ssd.

#include "strata/platform/kv_ssd_store.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <malloc.h>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace strata::platform {

namespace {

constexpr uint32_t kMinAlign = 4096u;
constexpr uint32_t kMaxCoalesceBytes = 64u * 1024u;  // 16 * 4 KiB
constexpr uint64_t kFreeSpaceHeadroomBytes = 256ull << 20;  // 256 MiB
constexpr size_t kBouncePoolCount = 16;

std::atomic<uint64_t> g_temp_file_seq{0};

bool is_power_of_two(size_t v) {
    return v != 0 && (v & (v - 1)) == 0;
}

bool is_aligned_ptr(const void* p, size_t align) {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) % align) == 0;
}

uint64_t next_unique_id() {
    const uint64_t seq = g_temp_file_seq.fetch_add(1, std::memory_order_relaxed);
    const auto now = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    return (now << 16) ^ seq;
}

struct CoalescedRun {
    uint64_t file_offset = 0;
    uint32_t total_bytes = 0;
    size_t first_sorted_idx = 0;
    size_t count = 0;
    bool contiguous_user_ptrs = false;
    void* direct_ptr = nullptr;
    int bounce_slot = -1;
};

#if defined(_WIN32)

// Dynamic Win11 IoRing ABI definitions (matching Windows SDK ioringapi.h / ntioring_x.h).
// Declared locally so builds succeed even against older Windows 10 SDKs while binding
// dynamically to kernelbase.dll at runtime.
struct IoRingHandleTag;
using HIORING_DYN = IoRingHandleTag*;

enum IoRingVersion : uint32_t {
    kIoRingVersionInvalid = 0,
    kIoRingVersion1 = 1,
    kIoRingVersion2 = 2,
    kIoRingVersion3 = 300,
    kIoRingVersion4 = 400,
};

enum IoRingFeatureFlags : uint32_t {
    kIoRingFeatureNone = 0,
    kIoRingFeatureUmEmulation = 0x00000001u,
};

enum IoRingOpCode : uint32_t {
    kIoRingOpNop = 0,
    kIoRingOpRead = 1,
    kIoRingOpRegisterFiles = 2,
    kIoRingOpRegisterBuffers = 3,
    kIoRingOpCancel = 4,
    kIoRingOpWrite = 5,
};

enum IoRingRefKind : uint32_t {
    kIoRingRefRaw = 0,
    kIoRingRefRegistered = 1,
};

struct IoRingCreateFlags {
    uint32_t required;
    uint32_t advisory;
};

struct IoRingCapabilities {
    uint32_t max_version;
    uint32_t max_sq_size;
    uint32_t max_cq_size;
    uint32_t feature_flags;
};

struct IoRingHandleRef {
    IoRingRefKind kind;
    union {
        HANDLE handle;
        uint32_t index;
    } h;
};

struct IoRingRegisteredBuffer {
    uint32_t buffer_index;
    uint32_t offset;
};

struct IoRingBufferRef {
    IoRingRefKind kind;
    union {
        void* address;
        IoRingRegisteredBuffer index_and_offset;
    } b;
};

struct IoRingBufferInfo {
    void* address;
    uint32_t length;
};

struct IoRingCqe {
    uintptr_t user_data;
    HRESULT result_code;
    ULONG_PTR information;
};

using PFN_QueryIoRingCapabilities = HRESULT(WINAPI*)(IoRingCapabilities*);
using PFN_IsIoRingOpSupported = BOOL(WINAPI*)(HIORING_DYN, IoRingOpCode);
using PFN_CreateIoRing = HRESULT(WINAPI*)(uint32_t, IoRingCreateFlags, uint32_t, uint32_t, HIORING_DYN*);
using PFN_CloseIoRing = HRESULT(WINAPI*)(HIORING_DYN);
using PFN_BuildIoRingRegisterFileHandles = HRESULT(WINAPI*)(HIORING_DYN, uint32_t, const HANDLE*, uintptr_t);
using PFN_BuildIoRingRegisterBuffers = HRESULT(WINAPI*)(HIORING_DYN, uint32_t, const IoRingBufferInfo*, uintptr_t);
using PFN_BuildIoRingReadFile = HRESULT(WINAPI*)(HIORING_DYN, IoRingHandleRef, IoRingBufferRef,
                                                 uint32_t, uint64_t, uintptr_t, uint32_t);
using PFN_BuildIoRingWriteFile = HRESULT(WINAPI*)(HIORING_DYN, IoRingHandleRef, IoRingBufferRef,
                                                  uint32_t, uint64_t, uint32_t, uintptr_t, uint32_t);
using PFN_SubmitIoRing = HRESULT(WINAPI*)(HIORING_DYN, uint32_t, uint32_t, uint32_t*);
using PFN_PopIoRingCompletion = HRESULT(WINAPI*)(HIORING_DYN, IoRingCqe*);

struct IoRingApi {
    HMODULE kernelbase = nullptr;
    PFN_QueryIoRingCapabilities query_caps = nullptr;
    PFN_IsIoRingOpSupported is_op_supported = nullptr;
    PFN_CreateIoRing create = nullptr;
    PFN_CloseIoRing close = nullptr;
    PFN_BuildIoRingRegisterFileHandles register_files = nullptr;
    PFN_BuildIoRingRegisterBuffers register_buffers = nullptr;
    PFN_BuildIoRingReadFile build_read = nullptr;
    PFN_BuildIoRingWriteFile build_write = nullptr;
    PFN_SubmitIoRing submit = nullptr;
    PFN_PopIoRingCompletion pop_cqe = nullptr;

    bool load() {
        kernelbase = GetModuleHandleW(L"kernelbase.dll");
        if (!kernelbase) {
            return false;
        }
        query_caps = reinterpret_cast<PFN_QueryIoRingCapabilities>(
            GetProcAddress(kernelbase, "QueryIoRingCapabilities"));
        is_op_supported = reinterpret_cast<PFN_IsIoRingOpSupported>(
            GetProcAddress(kernelbase, "IsIoRingOpSupported"));
        create = reinterpret_cast<PFN_CreateIoRing>(
            GetProcAddress(kernelbase, "CreateIoRing"));
        close = reinterpret_cast<PFN_CloseIoRing>(
            GetProcAddress(kernelbase, "CloseIoRing"));
        register_files = reinterpret_cast<PFN_BuildIoRingRegisterFileHandles>(
            GetProcAddress(kernelbase, "BuildIoRingRegisterFileHandles"));
        register_buffers = reinterpret_cast<PFN_BuildIoRingRegisterBuffers>(
            GetProcAddress(kernelbase, "BuildIoRingRegisterBuffers"));
        build_read = reinterpret_cast<PFN_BuildIoRingReadFile>(
            GetProcAddress(kernelbase, "BuildIoRingReadFile"));
        build_write = reinterpret_cast<PFN_BuildIoRingWriteFile>(
            GetProcAddress(kernelbase, "BuildIoRingWriteFile"));
        submit = reinterpret_cast<PFN_SubmitIoRing>(
            GetProcAddress(kernelbase, "SubmitIoRing"));
        pop_cqe = reinterpret_cast<PFN_PopIoRingCompletion>(
            GetProcAddress(kernelbase, "PopIoRingCompletion"));

        return query_caps && is_op_supported && create && close &&
               register_files && register_buffers && build_read && submit && pop_cqe;
    }
};

std::wstring wide_path_in(const std::string& path, UINT cp) {
    if (path.empty()) return std::wstring();
    const DWORD flags = (cp == CP_UTF8) ? MB_ERR_INVALID_CHARS : 0;
    const int n = MultiByteToWideChar(cp, flags, path.c_str(), -1, nullptr, 0);
    if (n <= 1) return std::wstring();
    std::wstring w(static_cast<size_t>(n), L'\0');
    if (MultiByteToWideChar(cp, flags, path.c_str(), -1, w.data(), n) <= 0) {
        return std::wstring();
    }
    w.resize(static_cast<size_t>(n - 1));
    return w;
}

std::string narrow_utf8(const std::wstring& w) {
    if (w.empty()) return std::string();
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()),
                                      nullptr, 0, nullptr, nullptr);
    if (n <= 0) return std::string();
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()),
                        s.data(), n, nullptr, nullptr);
    return s;
}

std::string format_win_err(const char* prefix, DWORD code) {
    std::ostringstream oss;
    oss << prefix << " (Win32 error " << static_cast<unsigned long>(code) << ")";
    return oss.str();
}

std::string format_hresult(const char* prefix, HRESULT hr) {
    std::ostringstream oss;
    oss << prefix << " (HRESULT 0x" << std::hex << static_cast<uint32_t>(hr) << ")";
    return oss.str();
}

#endif  // _WIN32

}  // namespace

void* kv_ssd_aligned_alloc(size_t bytes, size_t alignment) {
    if (bytes == 0) return nullptr;
    if (alignment == 0) alignment = kMinAlign;
    if (!is_power_of_two(alignment) || alignment < sizeof(void*)) {
        return nullptr;
    }
#if defined(_WIN32)
    return _aligned_malloc(bytes, alignment);
#else
    void* p = nullptr;
    if (posix_memalign(&p, alignment, bytes) != 0) {
        return nullptr;
    }
    return p;
#endif
}

void kv_ssd_aligned_free(void* p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

struct KvSsdStore::Impl {
    mutable std::mutex mu;
    bool open_flag = false;
    uint64_t max_blocks = 0;
    uint32_t block_bytes = 0;
    std::string temp_path;
    KvSsdStoreStats stats{};

    uint32_t max_wave_ops = 64;
    std::vector<void*> bounce_pool;

    struct RegisteredBuf {
        void* ptr = nullptr;
        size_t bytes = 0;
    };
    std::vector<RegisteredBuf> registered_bufs;

#if defined(_WIN32)
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE iocp = nullptr;
    IoRingApi ioring_api{};
    HIORING_DYN ioring = nullptr;
    bool ioring_read_ok = false;
    bool ioring_write_ok = false;
    bool ioring_file_registered = false;
    bool ioring_buffers_registered = false;
#else
    int fd = -1;
    bool use_fadvise_dontneed = false;
#endif

    void alloc_bounce_pool() {
        free_bounce_pool();
        bounce_pool.reserve(kBouncePoolCount);
        for (size_t i = 0; i < kBouncePoolCount; ++i) {
            void* p = kv_ssd_aligned_alloc(kMaxCoalesceBytes, kMinAlign);
            if (!p) break;
            bounce_pool.push_back(p);
        }
    }

    void free_bounce_pool() {
        for (void* p : bounce_pool) {
            kv_ssd_aligned_free(p);
        }
        bounce_pool.clear();
    }

#if defined(_WIN32)
    void invalidate_ioring_locked(bool clear_stat = true) {
        if (ioring != nullptr) {
            if (ioring_api.close) {
                ioring_api.close(ioring);
            }
            ioring = nullptr;
        }
        ioring_read_ok = false;
        ioring_write_ok = false;
        ioring_file_registered = false;
        ioring_buffers_registered = false;
        if (clear_stat) {
            stats.using_ioring = false;
        }
        max_wave_ops = 64;
    }

    IoRingHandleRef file_ref() const {
        IoRingHandleRef ref{};
        if (ioring_file_registered) {
            ref.kind = kIoRingRefRegistered;
            ref.h.index = 0;
        } else {
            ref.kind = kIoRingRefRaw;
            ref.h.handle = file;
        }
        return ref;
    }

    IoRingBufferRef buffer_ref_for(void* ptr, uint32_t len) const {
        if (ioring_buffers_registered) {
            const auto addr = reinterpret_cast<uintptr_t>(ptr);
            for (size_t i = 0; i < registered_bufs.size(); ++i) {
                const auto base = reinterpret_cast<uintptr_t>(registered_bufs[i].ptr);
                const size_t sz = registered_bufs[i].bytes;
                if (addr >= base && (addr - base) <= sz && len <= sz - (addr - base)) {
                    const uint64_t off = static_cast<uint64_t>(addr - base);
                    if (off <= std::numeric_limits<uint32_t>::max()) {
                        IoRingBufferRef ref{};
                        ref.kind = kIoRingRefRegistered;
                        ref.b.index_and_offset.buffer_index = static_cast<uint32_t>(i);
                        ref.b.index_and_offset.offset = static_cast<uint32_t>(off);
                        return ref;
                    }
                }
            }
        }
        IoRingBufferRef ref{};
        ref.kind = kIoRingRefRaw;
        ref.b.address = ptr;
        return ref;
    }

    bool init_ioring() {
        if (!ioring_api.load()) return false;
        IoRingCapabilities caps{};
        if (FAILED(ioring_api.query_caps(&caps))) return false;
        if (caps.max_version == kIoRingVersionInvalid) return false;
        if ((caps.feature_flags & kIoRingFeatureUmEmulation) != 0) return false;

        const uint32_t ver = (caps.max_version >= kIoRingVersion3)
                                 ? static_cast<uint32_t>(kIoRingVersion3)
                                 : caps.max_version;
        const uint32_t sq = std::min<uint32_t>(caps.max_sq_size ? caps.max_sq_size : 64u, 64u);
        const uint32_t cq = std::min<uint32_t>(caps.max_cq_size ? caps.max_cq_size : 128u, 128u);

        IoRingCreateFlags flags{0, 0};
        HIORING_DYN ring = nullptr;
        if (FAILED(ioring_api.create(ver, flags, sq, cq, &ring)) || !ring) {
            return false;
        }
        if (!ioring_api.is_op_supported(ring, kIoRingOpRead)) {
            ioring_api.close(ring);
            return false;
        }

        ioring = ring;
        max_wave_ops = std::max<uint32_t>(1u, sq);
        ioring_read_ok = true;
        ioring_write_ok = (ioring_api.build_write != nullptr) &&
                          (ioring_api.is_op_supported(ring, kIoRingOpWrite) != FALSE);

        // Register the backing file handle at index 0 for zero-lookup submissions.
        if (ioring_api.is_op_supported(ring, kIoRingOpRegisterFiles)) {
            HANDLE handles[1] = {file};
            if (SUCCEEDED(ioring_api.register_files(ring, 1, handles, 0xF11E0001u))) {
                uint32_t submitted = 0;
                if (FAILED(ioring_api.submit(ring, 1, INFINITE, &submitted)) || submitted != 1) {
                    invalidate_ioring_locked();
                    return false;
                }
                IoRingCqe cqe{};
                if (ioring_api.pop_cqe(ring, &cqe) == S_OK && SUCCEEDED(cqe.result_code)) {
                    ioring_file_registered = true;
                }
            }
        }
        return true;
    }

    bool submit_ioring_runs(const std::vector<CoalescedRun>& runs,
                            size_t begin_idx,
                            size_t end_idx,
                            bool is_write,
                            std::string& err) {
        const size_t n = end_idx - begin_idx;
        if (n == 0) return true;

        const IoRingHandleRef fref = file_ref();
        size_t queued = 0;
        for (size_t i = begin_idx; i < end_idx; ++i) {
            const CoalescedRun& run = runs[i];
            void* buf = (run.bounce_slot >= 0) ? bounce_pool[static_cast<size_t>(run.bounce_slot)]
                                               : run.direct_ptr;
            const IoRingBufferRef bref = buffer_ref_for(buf, run.total_bytes);
            const uintptr_t user_data = static_cast<uintptr_t>(i - begin_idx);
            HRESULT hr = E_FAIL;
            if (is_write) {
                hr = ioring_api.build_write(ioring, fref, bref, run.total_bytes,
                                            run.file_offset, 0u /* FILE_WRITE_FLAGS_NONE */,
                                            user_data, 0u /* IOSQE_FLAGS_NONE */);
            } else {
                hr = ioring_api.build_read(ioring, fref, bref, run.total_bytes,
                                           run.file_offset, user_data, 0u /* IOSQE_FLAGS_NONE */);
            }
            if (FAILED(hr)) {
                err = format_hresult(is_write ? "KvSsdStore: BuildIoRingWriteFile failed"
                                              : "KvSsdStore: BuildIoRingReadFile failed",
                                     hr);
                if (queued > 0) {
                    // Discard any partially queued SQEs by tearing down the ring so
                    // subsequent calls fall back cleanly without corrupting CQE accounting.
                    invalidate_ioring_locked();
                }
                return false;
            }
            ++queued;
        }

        uint32_t submitted = 0;
        const HRESULT shr = ioring_api.submit(ioring, static_cast<uint32_t>(n), INFINITE, &submitted);
        if (FAILED(shr) || submitted != static_cast<uint32_t>(n)) {
            for (uint32_t d = 0; d < submitted; ++d) {
                IoRingCqe drain_cqe{};
                if (ioring_api.pop_cqe(ioring, &drain_cqe) != S_OK) break;
            }
            err = FAILED(shr)
                      ? format_hresult("KvSsdStore: SubmitIoRing failed", shr)
                      : ("KvSsdStore: SubmitIoRing submitted " + std::to_string(submitted) +
                         " of " + std::to_string(n) + " ops");
            invalidate_ioring_locked();
            return false;
        }

        size_t completed = 0;
        bool ok = true;
        while (completed < n) {
            IoRingCqe cqe{};
            const HRESULT phr = ioring_api.pop_cqe(ioring, &cqe);
            if (phr != S_OK) {
                if (ok) {
                    err = (phr == S_FALSE)
                              ? "KvSsdStore: PopIoRingCompletion returned S_FALSE (missing completion)"
                              : format_hresult("KvSsdStore: PopIoRingCompletion failed", phr);
                }
                invalidate_ioring_locked();
                return false;
            }
            ++completed;
            if (FAILED(cqe.result_code)) {
                if (ok) {
                    err = format_hresult(is_write ? "KvSsdStore: IoRing write completion error"
                                                  : "KvSsdStore: IoRing read completion error",
                                         cqe.result_code);
                }
                ok = false;
            } else {
                const size_t local_idx = static_cast<size_t>(cqe.user_data);
                if (local_idx < n && cqe.information != runs[begin_idx + local_idx].total_bytes) {
                    if (ok) err = "KvSsdStore: short IoRing transfer";
                    ok = false;
                }
            }
        }
        return ok;
    }

    bool submit_overlapped_runs(const std::vector<CoalescedRun>& runs,
                                size_t begin_idx,
                                size_t end_idx,
                                bool is_write,
                                std::string& err) {
        const size_t n = end_idx - begin_idx;
        if (n == 0) return true;

        // If the file handle is associated with an IOCP, issue all ops in parallel and
        // harvest via GetQueuedCompletionStatusEx. Otherwise (e.g. Win11 21H2 where IoRing
        // handles reads but not writes), use overlapped events so we don't mix IOCP + IoRing.
        if (iocp != nullptr) {
            struct OvSlot {
                OVERLAPPED ov{};
                uint32_t expected_bytes = 0;
                bool pending = false;
            };
            static_assert(offsetof(OvSlot, ov) == 0, "OVERLAPPED must be first member of OvSlot");
            std::vector<OvSlot> slots(n);
            size_t in_flight = 0;
            bool ok = true;

            for (size_t k = 0; k < n; ++k) {
                const CoalescedRun& run = runs[begin_idx + k];
                void* buf = (run.bounce_slot >= 0) ? bounce_pool[static_cast<size_t>(run.bounce_slot)]
                                                   : run.direct_ptr;
                OvSlot& s = slots[k];
                s.ov.Offset = static_cast<DWORD>(run.file_offset & 0xFFFFFFFFull);
                s.ov.OffsetHigh = static_cast<DWORD>(run.file_offset >> 32);
                s.expected_bytes = run.total_bytes;

                BOOL res = FALSE;
                if (is_write) {
                    res = WriteFile(file, buf, run.total_bytes, nullptr, &s.ov);
                } else {
                    res = ReadFile(file, buf, run.total_bytes, nullptr, &s.ov);
                }
                if (!res) {
                    const DWORD le = GetLastError();
                    if (le != ERROR_IO_PENDING) {
                        if (ok) {
                            err = format_win_err(is_write ? "KvSsdStore: WriteFile failed"
                                                          : "KvSsdStore: ReadFile failed",
                                                 le);
                        }
                        ok = false;
                        continue;
                    }
                }
                // Synchronous completion on an IOCP-bound handle still posts a completion packet.
                s.pending = true;
                ++in_flight;
            }

            size_t harvested = 0;
            OVERLAPPED_ENTRY entries[64];
            while (harvested < in_flight) {
                const ULONG want = static_cast<ULONG>(std::min<size_t>(in_flight - harvested, 64));
                ULONG got = 0;
                if (!GetQueuedCompletionStatusEx(iocp, entries, want, &got, INFINITE, FALSE)) {
                    if (ok) err = format_win_err("KvSsdStore: GetQueuedCompletionStatusEx failed", GetLastError());
                    return false;
                }
                for (ULONG e = 0; e < got; ++e) {
                    ++harvested;
                    auto* slot = reinterpret_cast<OvSlot*>(entries[e].lpOverlapped);
                    const uint32_t ntstatus = static_cast<uint32_t>(slot->ov.Internal);
                    if (ntstatus != 0 || entries[e].dwNumberOfBytesTransferred != slot->expected_bytes) {
                        if (ok) {
                            std::ostringstream oss;
                            oss << "KvSsdStore: overlapped " << (is_write ? "write" : "read")
                                << " completion failed (NTSTATUS 0x" << std::hex << ntstatus
                                << ", bytes=" << std::dec << entries[e].dwNumberOfBytesTransferred
                                << "/" << slot->expected_bytes << ")";
                            err = oss.str();
                        }
                        ok = false;
                    }
                }
            }
            return ok;
        }

        // Event-based overlapped fallback (no IOCP bound to handle).
        std::vector<OVERLAPPED> ovs(n);
        std::vector<HANDLE> events(n, nullptr);
        bool ok = true;
        size_t issued = 0;

        for (size_t k = 0; k < n; ++k) {
            events[k] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (!events[k]) {
                err = format_win_err("KvSsdStore: CreateEventW failed", GetLastError());
                ok = false;
                break;
            }
            const CoalescedRun& run = runs[begin_idx + k];
            void* buf = (run.bounce_slot >= 0) ? bounce_pool[static_cast<size_t>(run.bounce_slot)]
                                               : run.direct_ptr;
            ovs[k].Offset = static_cast<DWORD>(run.file_offset & 0xFFFFFFFFull);
            ovs[k].OffsetHigh = static_cast<DWORD>(run.file_offset >> 32);
            ovs[k].hEvent = events[k];

            BOOL res = FALSE;
            if (is_write) {
                res = WriteFile(file, buf, run.total_bytes, nullptr, &ovs[k]);
            } else {
                res = ReadFile(file, buf, run.total_bytes, nullptr, &ovs[k]);
            }
            if (!res) {
                const DWORD le = GetLastError();
                if (le != ERROR_IO_PENDING) {
                    err = format_win_err(is_write ? "KvSsdStore: WriteFile failed"
                                                  : "KvSsdStore: ReadFile failed",
                                         le);
                    ok = false;
                    break;
                }
            }
            ++issued;
        }

        for (size_t k = 0; k < issued; ++k) {
            DWORD xfer = 0;
            if (!GetOverlappedResult(file, &ovs[k], &xfer, TRUE)) {
                if (ok) err = format_win_err("KvSsdStore: GetOverlappedResult failed", GetLastError());
                ok = false;
            } else if (xfer != runs[begin_idx + k].total_bytes) {
                if (ok) err = "KvSsdStore: short overlapped transfer";
                ok = false;
            }
        }
        for (HANDLE ev : events) {
            if (ev) CloseHandle(ev);
        }
        return ok;
    }

    bool execute_runs(const std::vector<CoalescedRun>& runs,
                      size_t begin_idx,
                      size_t end_idx,
                      bool is_write,
                      std::string& err) {
        if (is_write ? ioring_write_ok : ioring_read_ok) {
            return submit_ioring_runs(runs, begin_idx, end_idx, is_write, err);
        }
        return submit_overlapped_runs(runs, begin_idx, end_idx, is_write, err);
    }
#else
    bool execute_runs(const std::vector<CoalescedRun>& runs,
                      size_t begin_idx,
                      size_t end_idx,
                      bool is_write,
                      std::string& err) {
        for (size_t i = begin_idx; i < end_idx; ++i) {
            const CoalescedRun& run = runs[i];
            uint8_t* base = static_cast<uint8_t*>(
                (run.bounce_slot >= 0) ? bounce_pool[static_cast<size_t>(run.bounce_slot)]
                                       : run.direct_ptr);
            uint32_t done = 0;
            while (done < run.total_bytes) {
                const ssize_t rc = is_write
                    ? ::pwrite(fd, base + done, run.total_bytes - done,
                               static_cast<off_t>(run.file_offset + done))
                    : ::pread(fd, base + done, run.total_bytes - done,
                              static_cast<off_t>(run.file_offset + done));
                if (rc < 0) {
                    if (errno == EINTR) continue;
                    err = std::string("KvSsdStore: ") + (is_write ? "pwrite" : "pread") +
                          " failed: " + std::strerror(errno);
                    return false;
                }
                if (rc == 0) {
                    err = std::string("KvSsdStore: unexpected EOF during ") +
                          (is_write ? "pwrite" : "pread");
                    return false;
                }
                done += static_cast<uint32_t>(rc);
            }
#if defined(POSIX_FADV_DONTNEED)
            if (use_fadvise_dontneed) {
                (void)::posix_fadvise(fd, static_cast<off_t>(run.file_offset),
                                      static_cast<off_t>(run.total_bytes), POSIX_FADV_DONTNEED);
            }
#endif
        }
        return true;
    }
#endif

    void close_locked() {
#if defined(_WIN32)
        invalidate_ioring_locked(/*clear_stat=*/false);
        if (iocp != nullptr) {
            CloseHandle(iocp);
            iocp = nullptr;
        }
        if (file != INVALID_HANDLE_VALUE) {
            CloseHandle(file);
            file = INVALID_HANDLE_VALUE;
        }
#else
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        use_fadvise_dontneed = false;
#endif
        free_bounce_pool();
        registered_bufs.clear();
        max_wave_ops = 64;
        open_flag = false;
        max_blocks = 0;
        block_bytes = 0;
        temp_path.clear();
    }
};

KvSsdStore::KvSsdStore() : impl_(new Impl) {}

KvSsdStore::~KvSsdStore() {
    close();
    delete impl_;
}

bool KvSsdStore::open(const std::string& dir, uint64_t max_blocks, uint32_t block_bytes, std::string& err) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->close_locked();
    impl_->stats = KvSsdStoreStats{};

    if (block_bytes < kMinAlign || (block_bytes % kMinAlign) != 0) {
        err = "KvSsdStore: block_bytes must be >= 4096 and a multiple of 4096 (got " +
              std::to_string(block_bytes) + ")";
        return false;
    }
    if (max_blocks == 0) {
        err = "KvSsdStore: max_blocks must be > 0";
        return false;
    }
    if (max_blocks > (std::numeric_limits<uint64_t>::max() - kFreeSpaceHeadroomBytes) / block_bytes) {
        err = "KvSsdStore: requested capacity overflows uint64_t";
        return false;
    }
    const uint64_t required_bytes = max_blocks * static_cast<uint64_t>(block_bytes) + kFreeSpaceHeadroomBytes;

#if defined(_WIN32)
    std::wstring wdir;
    if (dir.empty()) {
        wchar_t buf[MAX_PATH + 1]{};
        const DWORD n = GetTempPathW(MAX_PATH, buf);
        if (n == 0 || n >= MAX_PATH) {
            err = format_win_err("KvSsdStore: GetTempPathW failed", GetLastError());
            return false;
        }
        wdir.assign(buf, n);
    } else {
        wdir = wide_path_in(dir, CP_UTF8);
        if (wdir.empty()) {
            wdir = wide_path_in(dir, CP_ACP);
        }
        if (wdir.empty()) {
            err = "KvSsdStore: invalid directory path";
            return false;
        }
    }

    ULARGE_INTEGER free_avail{};
    if (!GetDiskFreeSpaceExW(wdir.c_str(), &free_avail, nullptr, nullptr)) {
        err = format_win_err("KvSsdStore: GetDiskFreeSpaceExW failed", GetLastError());
        return false;
    }
    if (static_cast<uint64_t>(free_avail.QuadPart) < required_bytes) {
        err = "KvSsdStore: insufficient free disk space (available=" +
              std::to_string(static_cast<uint64_t>(free_avail.QuadPart)) +
              " B, required=" + std::to_string(required_bytes) + " B)";
        return false;
    }

    if (!wdir.empty() && wdir.back() != L'\\' && wdir.back() != L'/') {
        wdir.push_back(L'\\');
    }
    const std::wstring wpath = wdir + L"strata-kv-ssd-" +
                               std::to_wstring(GetCurrentProcessId()) + L"-" +
                               std::to_wstring(next_unique_id()) + L".tmp";

    HANDLE h = CreateFileW(
        wpath.c_str(),
        GENERIC_READ | GENERIC_WRITE,
        0,
        nullptr,
        CREATE_NEW,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_DELETE_ON_CLOSE | FILE_ATTRIBUTE_TEMPORARY,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = format_win_err("KvSsdStore: CreateFileW failed", GetLastError());
        return false;
    }

    impl_->file = h;
    impl_->temp_path = narrow_utf8(wpath);

    const bool have_ioring = impl_->init_ioring();
    if (!have_ioring) {
        impl_->iocp = CreateIoCompletionPort(impl_->file, nullptr, 0, 1);
        if (!impl_->iocp) {
            err = format_win_err("KvSsdStore: CreateIoCompletionPort failed", GetLastError());
            impl_->close_locked();
            return false;
        }
    }
    impl_->stats.using_ioring = have_ioring;
#else
    std::string dir_path = dir;
    if (dir_path.empty()) {
        const char* tmp = std::getenv("TMPDIR");
        dir_path = (tmp && tmp[0] != '\0') ? std::string(tmp) : std::string("/tmp");
    }

    struct statvfs vfs{};
    if (::statvfs(dir_path.c_str(), &vfs) != 0) {
        err = std::string("KvSsdStore: statvfs failed for ") + dir_path + ": " + std::strerror(errno);
        return false;
    }
    const uint64_t frag = static_cast<uint64_t>(vfs.f_frsize ? vfs.f_frsize : vfs.f_bsize);
    const uint64_t free_bytes = static_cast<uint64_t>(vfs.f_bavail) * frag;
    if (free_bytes < required_bytes) {
        err = "KvSsdStore: insufficient free disk space (available=" +
              std::to_string(free_bytes) + " B, required=" + std::to_string(required_bytes) + " B)";
        return false;
    }

    if (!dir_path.empty() && dir_path.back() != '/') {
        dir_path.push_back('/');
    }
    const std::string fpath = dir_path + "strata-kv-ssd-" +
                              std::to_string(static_cast<long long>(::getpid())) + "-" +
                              std::to_string(next_unique_id()) + ".tmp";

    int fd = -1;
#if defined(__APPLE__)
    fd = ::open(fpath.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd >= 0) {
        if (::fcntl(fd, F_NOCACHE, 1) != 0) {
            impl_->use_fadvise_dontneed = true;
        }
    }
#else
    fd = ::open(fpath.c_str(), O_RDWR | O_CREAT | O_EXCL | O_DIRECT, 0600);
    if (fd < 0 && errno == EINVAL) {
        fd = ::open(fpath.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd >= 0) {
            impl_->use_fadvise_dontneed = true;
        }
    }
#endif
    if (fd < 0) {
        err = std::string("KvSsdStore: open failed for ") + fpath + ": " + std::strerror(errno);
        return false;
    }
    // Unlink immediately so the backing file is always reclaimed on close or crash.
    (void)::unlink(fpath.c_str());

    impl_->fd = fd;
    impl_->temp_path = fpath;
    impl_->stats.using_ioring = false;
#endif

    impl_->alloc_bounce_pool();
    if (impl_->bounce_pool.empty()) {
        err = "KvSsdStore: failed to allocate 4 KiB-aligned bounce buffer";
        impl_->close_locked();
        return false;
    }

    impl_->open_flag = true;
    impl_->max_blocks = max_blocks;
    impl_->block_bytes = block_bytes;
    return true;
}

void KvSsdStore::close() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->close_locked();
}

bool KvSsdStore::register_buffer(void* aligned_buf, size_t bytes, uint32_t& buf_id) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->open_flag) return false;
    if (!is_aligned_ptr(aligned_buf, kMinAlign) || bytes == 0 || (bytes % kMinAlign) != 0) {
        return false;
    }
    if (bytes > std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    impl_->registered_bufs.push_back(Impl::RegisteredBuf{aligned_buf, bytes});
    const uint32_t new_id = static_cast<uint32_t>(impl_->registered_bufs.size() - 1);

#if defined(_WIN32)
    if (impl_->ioring != nullptr && impl_->ioring_api.is_op_supported(impl_->ioring, kIoRingOpRegisterBuffers)) {
        std::vector<IoRingBufferInfo> infos;
        infos.reserve(impl_->registered_bufs.size());
        for (const auto& rb : impl_->registered_bufs) {
            infos.push_back(IoRingBufferInfo{rb.ptr, static_cast<uint32_t>(rb.bytes)});
        }
        HRESULT hr = impl_->ioring_api.register_buffers(
            impl_->ioring, static_cast<uint32_t>(infos.size()), infos.data(), 0xB0FF0001u);
        if (FAILED(hr)) {
            impl_->registered_bufs.pop_back();
            return false;
        }
        uint32_t submitted = 0;
        hr = impl_->ioring_api.submit(impl_->ioring, 1, INFINITE, &submitted);
        if (FAILED(hr) || submitted != 1) {
            impl_->registered_bufs.pop_back();
            impl_->invalidate_ioring_locked();
            return false;
        }
        IoRingCqe cqe{};
        hr = impl_->ioring_api.pop_cqe(impl_->ioring, &cqe);
        if (hr != S_OK || FAILED(cqe.result_code)) {
            impl_->registered_bufs.pop_back();
            impl_->ioring_buffers_registered = false;
            return false;
        }
        impl_->ioring_buffers_registered = true;
    }
#endif

    buf_id = new_id;
    return true;
}

bool KvSsdStore::read_batch(const KvSsdReadReq* reqs, int count, std::string& err) {
    if (count == 0) return true;
    if (count < 0 || reqs == nullptr) {
        err = "KvSsdStore: invalid read_batch arguments";
        return false;
    }

    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->open_flag) {
        err = "KvSsdStore: store is not open";
        return false;
    }

    const uint32_t blk_bytes = impl_->block_bytes;
    const uint64_t max_blks = impl_->max_blocks;
    for (int i = 0; i < count; ++i) {
        const KvSsdReadReq& r = reqs[i];
        if (r.block_idx >= max_blks) {
            err = "KvSsdStore: read block_idx out of range";
            return false;
        }
        if (r.bytes == 0 || (r.bytes % kMinAlign) != 0 || r.bytes > blk_bytes) {
            err = "KvSsdStore: read request bytes must be a non-zero 4 KiB multiple <= block_bytes";
            return false;
        }
        if (!is_aligned_ptr(r.dst_aligned, kMinAlign)) {
            err = "KvSsdStore: read destination buffer is not 4 KiB aligned";
            return false;
        }
    }

    // Sort request indices by block_idx ascending for contiguous run-length coalescing.
    std::vector<int> order(static_cast<size_t>(count));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return reqs[a].block_idx < reqs[b].block_idx;
    });

    std::vector<CoalescedRun> runs;
    runs.reserve(static_cast<size_t>(count));

    size_t i = 0;
    while (i < order.size()) {
        const KvSsdReadReq& first = reqs[order[i]];
        CoalescedRun run{};
        run.file_offset = first.block_idx * static_cast<uint64_t>(blk_bytes);
        run.total_bytes = first.bytes;
        run.first_sorted_idx = i;
        run.count = 1;
        run.direct_ptr = first.dst_aligned;

        size_t j = i + 1;
        bool contiguous_ptrs = true;
        uint64_t prev_block = first.block_idx;
        uint32_t prev_bytes = first.bytes;
        const auto first_ptr = reinterpret_cast<uintptr_t>(first.dst_aligned);

        while (j < order.size()) {
            const KvSsdReadReq& cur = reqs[order[j]];
            if (prev_bytes != blk_bytes || cur.block_idx != prev_block + 1) break;
            if (static_cast<uint64_t>(run.total_bytes) + cur.bytes > kMaxCoalesceBytes) break;

            if (reinterpret_cast<uintptr_t>(cur.dst_aligned) != first_ptr + run.total_bytes) {
                contiguous_ptrs = false;
            }
            run.total_bytes += cur.bytes;
            run.count += 1;
            prev_block = cur.block_idx;
            prev_bytes = cur.bytes;
            ++j;
        }
        run.contiguous_user_ptrs = (run.count == 1) || contiguous_ptrs;
        runs.push_back(run);
        i = j;
    }

    // Execute runs in waves bounded by available bounce-buffer slots and SQ depth.
    const size_t max_bounce = impl_->bounce_pool.size();
    const size_t max_wave = std::max<size_t>(1, impl_->max_wave_ops);
    size_t wave_begin = 0;
    while (wave_begin < runs.size()) {
        size_t wave_end = wave_begin;
        size_t bounce_used = 0;
        while (wave_end < runs.size() && (wave_end - wave_begin) < max_wave) {
            if (!runs[wave_end].contiguous_user_ptrs) {
                if (bounce_used >= max_bounce) break;
                runs[wave_end].bounce_slot = static_cast<int>(bounce_used++);
            } else {
                runs[wave_end].bounce_slot = -1;
            }
            ++wave_end;
        }

        if (!impl_->execute_runs(runs, wave_begin, wave_end, /*is_write=*/false, err)) {
            return false;
        }

        // Scatter bounce-buffer reads back to caller destinations and update stats.
        for (size_t r = wave_begin; r < wave_end; ++r) {
            const CoalescedRun& run = runs[r];
            if (run.bounce_slot >= 0) {
                const auto* src = static_cast<const uint8_t*>(
                    impl_->bounce_pool[static_cast<size_t>(run.bounce_slot)]);
                size_t off = 0;
                for (size_t k = 0; k < run.count; ++k) {
                    const KvSsdReadReq& req = reqs[order[run.first_sorted_idx + k]];
                    std::memcpy(req.dst_aligned, src + off, req.bytes);
                    off += req.bytes;
                }
            }
            impl_->stats.read_ops += 1;
            impl_->stats.read_bytes += run.total_bytes;
            if (run.count > 1) {
                impl_->stats.coalesced_ops += 1;
            }
        }

        wave_begin = wave_end;
    }

    return true;
}

bool KvSsdStore::write_batch(const KvSsdWriteReq* reqs, int count, std::string& err) {
    if (count == 0) return true;
    if (count < 0 || reqs == nullptr) {
        err = "KvSsdStore: invalid write_batch arguments";
        return false;
    }

    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->open_flag) {
        err = "KvSsdStore: store is not open";
        return false;
    }

    const uint32_t blk_bytes = impl_->block_bytes;
    const uint64_t max_blks = impl_->max_blocks;
    for (int i = 0; i < count; ++i) {
        const KvSsdWriteReq& w = reqs[i];
        if (w.block_idx >= max_blks) {
            err = "KvSsdStore: write block_idx out of range";
            return false;
        }
        if (w.bytes == 0 || (w.bytes % kMinAlign) != 0 || w.bytes > blk_bytes) {
            err = "KvSsdStore: write request bytes must be a non-zero 4 KiB multiple <= block_bytes";
            return false;
        }
        if (!is_aligned_ptr(w.src_aligned, kMinAlign)) {
            err = "KvSsdStore: write source buffer is not 4 KiB aligned";
            return false;
        }
    }

    // Sort request indices by block_idx ascending for contiguous run-length coalescing.
    std::vector<int> order(static_cast<size_t>(count));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return reqs[a].block_idx < reqs[b].block_idx;
    });

    std::vector<CoalescedRun> runs;
    runs.reserve(static_cast<size_t>(count));

    size_t i = 0;
    while (i < order.size()) {
        const KvSsdWriteReq& first = reqs[order[i]];
        CoalescedRun run{};
        run.file_offset = first.block_idx * static_cast<uint64_t>(blk_bytes);
        run.total_bytes = first.bytes;
        run.first_sorted_idx = i;
        run.count = 1;
        run.direct_ptr = const_cast<void*>(first.src_aligned);

        size_t j = i + 1;
        bool contiguous_ptrs = true;
        uint64_t prev_block = first.block_idx;
        uint32_t prev_bytes = first.bytes;
        const auto first_ptr = reinterpret_cast<uintptr_t>(first.src_aligned);

        while (j < order.size()) {
            const KvSsdWriteReq& cur = reqs[order[j]];
            if (prev_bytes != blk_bytes || cur.block_idx != prev_block + 1) break;
            if (static_cast<uint64_t>(run.total_bytes) + cur.bytes > kMaxCoalesceBytes) break;

            if (reinterpret_cast<uintptr_t>(cur.src_aligned) != first_ptr + run.total_bytes) {
                contiguous_ptrs = false;
            }
            run.total_bytes += cur.bytes;
            run.count += 1;
            prev_block = cur.block_idx;
            prev_bytes = cur.bytes;
            ++j;
        }
        run.contiguous_user_ptrs = (run.count == 1) || contiguous_ptrs;
        runs.push_back(run);
        i = j;
    }

    // Execute runs in waves bounded by available bounce-buffer slots and SQ depth.
    const size_t max_bounce = impl_->bounce_pool.size();
    const size_t max_wave = std::max<size_t>(1, impl_->max_wave_ops);
    size_t wave_begin = 0;
    while (wave_begin < runs.size()) {
        size_t wave_end = wave_begin;
        size_t bounce_used = 0;
        while (wave_end < runs.size() && (wave_end - wave_begin) < max_wave) {
            if (!runs[wave_end].contiguous_user_ptrs) {
                if (bounce_used >= max_bounce) break;
                const int slot = static_cast<int>(bounce_used++);
                runs[wave_end].bounce_slot = slot;

                // Gather non-contiguous source blocks into the aligned bounce buffer.
                auto* dst = static_cast<uint8_t*>(impl_->bounce_pool[static_cast<size_t>(slot)]);
                size_t off = 0;
                for (size_t k = 0; k < runs[wave_end].count; ++k) {
                    const KvSsdWriteReq& req = reqs[order[runs[wave_end].first_sorted_idx + k]];
                    std::memcpy(dst + off, req.src_aligned, req.bytes);
                    off += req.bytes;
                }
            } else {
                runs[wave_end].bounce_slot = -1;
            }
            ++wave_end;
        }

        if (!impl_->execute_runs(runs, wave_begin, wave_end, /*is_write=*/true, err)) {
            return false;
        }

        for (size_t r = wave_begin; r < wave_end; ++r) {
            const CoalescedRun& run = runs[r];
            impl_->stats.write_ops += 1;
            impl_->stats.write_bytes += run.total_bytes;
            if (run.count > 1) {
                impl_->stats.coalesced_ops += 1;
            }
        }

        wave_begin = wave_end;
    }

    return true;
}

KvSsdStoreStats KvSsdStore::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->stats;
}

bool KvSsdStore::is_open() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->open_flag;
}

uint32_t KvSsdStore::block_bytes() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->block_bytes;
}

uint64_t KvSsdStore::max_blocks() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->max_blocks;
}

std::string KvSsdStore::temp_path() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->temp_path;
}

}  // namespace strata::platform
