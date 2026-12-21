// Compare the compiled KV conversion with its portable host implementation.
#include "strata/kernels/kv_fp8.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace strata::kernels;

struct Sample {
    float input;
    uint16_t pair;
    uint8_t encoded;
    float scalar, lo, hi;
};

__global__ void convert_samples(Sample* samples, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Sample& s = samples[i];
    s.encoded = kv_fp8_from_f32(s.input);
    s.scalar = kv_fp8_to_f32(uint8_t(s.pair));
#if defined(STRATA_KVF8_NATIVE)
    const float2 f = __half22float2(kv_fp8x2_to_half2(s.pair));
    s.lo = f.x;
    s.hi = f.y;
#else
    s.lo = s.scalar;
    s.hi = kv_fp8_to_f32(uint8_t(s.pair >> 8));
#endif
}

int main() {
    std::vector<Sample> cases;
    for (int c = 0; c < 126; ++c) {
        const float mid = (kv_fp8_to_f32(c) + kv_fp8_to_f32(c + 1)) * 0.5f;
        for (float x : {mid, std::nextafter(mid, 0.f), std::nextafter(mid, 448.f)}) {
            cases.push_back({x});
            cases.push_back({-x});
        }
    }
    for (float x : {0.f, -0.f, 448.f, -448.f, INFINITY, -INFINITY, NAN}) cases.push_back({x});
    for (size_t i = 0; i < cases.size(); ++i) {
        const unsigned c = i % 254;
        const unsigned lo = c < 127 ? c : c + 1;
        cases[i].pair = uint16_t(lo | ((lo ^ 128u) << 8));
    }
    Sample* d = nullptr;
    const size_t bytes = cases.size() * sizeof(Sample);
    if (cudaMalloc(&d, bytes) != cudaSuccess) return 1;
    if (cudaMemcpy(d, cases.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) return 1;
    convert_samples<<<(cases.size() + 127) / 128, 128>>>(d, int(cases.size()));
    if (cudaMemcpy(cases.data(), d, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
    cudaFree(d);
    for (const auto& s : cases) {
        const float lo = kv_fp8_to_f32(uint8_t(s.pair)), hi = kv_fp8_to_f32(uint8_t(s.pair >> 8));
        if (s.encoded != kv_fp8_from_f32(s.input) || s.scalar != lo || s.lo != lo || s.hi != hi) {
            std::printf("FP8 mismatch for %.9g, pair %04x\n", s.input, unsigned(s.pair));
            return 1;
        }
    }
    std::printf("KV FP8 host/device parity passed for %zu samples\n", cases.size());
    return 0;
}
