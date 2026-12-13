#include <cuda_runtime.h>
#include <stdint.h>
#include <new>
#include <algorithm>
#include <chrono>

using U = uint32_t;
constexpr U NONE = UINT32_MAX;
struct Node { U parent, base, token; };
struct Step { U count, prev, token; };

// General path for very long segments, sparse byte coverage or large token IDs.
// Keep the last 16 costs per lane to avoid dependent global loads for short keys.
__global__ void encode(const Node* __restrict__ nodes, const unsigned char* bytes,
                       const U* ends, const U* order, U n, Step* steps, U* ids, uint2* ranges, U* total) {
    U s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n) return;
    s = order[s];
    U start = s ? ends[s-1] : 0, end = ends[s];
    U recent[16];
    recent[start & 15] = 0;
    U cost = 0;
    for (U i = start; i < end; ++i) {
        Step best{NONE, 0, NONE};
        U parent = 0, base = nodes[0].base;
        for (U j = i + 1; j > start && base != NONE;) {
            U pos = base + bytes[--j];
            Node v = nodes[pos];
            if (v.parent != parent) break;
            parent = pos;
            base = v.base;
            if (v.token == NONE) continue;
            U prev = i - j < 16 ? recent[j & 15] : (j == start ? 0 : steps[j-1].count);
            if (prev != NONE && (prev + 1 < best.count ||
                (prev + 1 == best.count && v.token < best.token)))
                best = {prev + 1, j, v.token};
        }
        steps[i] = best;
        recent[(i+1) & 15] = cost = best.count;
    }
    U offset = cost == NONE ? 0 : atomicAdd(total, cost);
    ranges[s] = make_uint2(offset, cost);
    if (cost == NONE) return;
    for (U j = end; j > start;) {
        Step v = steps[j-1];
        ids[offset + --cost] = v.token;
        j = v.prev;
    }
}

// Low bits hold the matched length so unsigned min breaks ties by token ID.
constexpr U LENGTH_BITS = 12, LENGTH_MASK = (1u << LENGTH_BITS) - 1;
constexpr U ALL = 0xffffffff;
__device__ U decision(U id, U len) {
    return id == NONE ? NONE : (id << LENGTH_BITS) | len;
}

// One aligned 64-bit load per deeper edge. Reserve the all-ones field
// for absent links and terminals. Token, base and parent each use 20 bits.
using Packed = uint64_t;
constexpr U FIELD = (1u << 20) - 1;
__global__ void pack(const Node* nodes, Packed* packed, U n) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Node v = nodes[i];
    packed[i] = (v.parent & FIELD) | (Packed(v.base & FIELD) << 20)
                | (Packed(v.token & FIELD) << 40);
}

__device__ Node unpack(Packed p) {
    return {U(p) & FIELD, U(p >> 20) & FIELD, U(p >> 40)};
}

// Fold the first two reverse-trie probes into one load per byte.
__global__ void pairs(const Node* nodes, uint4* table) {
    U k = blockIdx.x * blockDim.x + threadIdx.x;
    U p = nodes[0].base + (k & 255);
    Node a = nodes[p];
    uint4 v = make_uint4(decision(a.token, 1), NONE, 0, NONE);
    if (a.base != NONE) {
        U pos = a.base + (k >> 8);
        Node b = nodes[pos];
        if (b.parent == p) v = make_uint4(v.x, decision(b.token, 2), pos, b.base);
    }
    table[k] = v;
}

__device__ void consider(U prev, U key, U& cost, U& best) {
    if (prev < cost || (prev == cost && key < best)) {
        cost = prev;
        best = key;
    }
}

// One warp per segment. Within a tile lane k owns the prefix ending at byte
// k. Edges from earlier tiles have known costs. Each other predecessor fits
// in one bit of a warp ballot, so one vote advances the entire DP by one token.
template<int Capacity, int Warps>
__global__ void encode_warp(const Packed* __restrict__ nodes, const uint4* __restrict__ table,
                            const unsigned char* __restrict__ bytes, const U* ends,
                            const U* order, U n, U* ids, uint2* ranges, U* total) {
    __shared__ U costs[Warps][Capacity], trace[Warps][Capacity];
    U lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    U s = blockIdx.x * Warps + warp;
    if (s >= n) return;
    U* dp = costs[warp];
    U* path = trace[warp];
    s = order[s];
    U start = s ? ends[s-1] : 0, size = ends[s] - start;
    if (!lane) dp[0] = 0;
    __syncwarp();
    for (U tile = 0; tile < size; tile += 32) {
        U i = tile + lane + 1;
        U b = i <= size ? bytes[start+i-1] : 0;
        U prev = __shfl_up_sync(ALL, b, 1);
        if (!lane && tile) prev = bytes[start+tile-1];
        uint4 pair = table[(prev << 8) | b];
        U bit = 1u << lane;
        // All single-byte tokens exist on this path.
        U mask = bit >> 1;
        U cross = lane ? NONE : dp[tile];
        U win = lane ? NONE : pair.x;
        if (i >= 2 && pair.y != NONE) {
            if (lane >= 2) mask |= bit >> 2;
            else consider(dp[i-2], pair.y, cross, win);
        }
        U parent = pair.z, base = pair.w;
        U first = NONE, second = NONE;
        if (i <= size && i >= 3) {
            for (U j = i-2; j && base != NONE;) {
                U pos = base + bytes[start + --j];
                Node v = unpack(nodes[pos]);
                if (v.parent != parent) break;
                parent = pos;
                base = v.base == FIELD ? NONE : v.base;
                if (v.token == FIELD) continue;
                U key = decision(v.token, i-j);
                if (j <= tile) {
                    consider(dp[j], key, cross, win);
                } else {
                    mask |= 1u << (j-tile-1);
                    if (first == NONE) first = key;
                    else if (second == NONE) second = key;
                    else second = 0; // More matches than the register cache holds.
                }
            }
        }
        // At depth d the ballot covers all prefixes costing at most d.
        // Save all optimal predecessors on first arrival for exact tie-breaking.
        U depth = __reduce_min_sync(ALL, cross);
        U reachable = 0, from = 0, cost = 0;
        U active = __ballot_sync(ALL, i <= size);
        while ((reachable & active) != active) {
            U hit = mask & reachable;
            bool ok = hit || cross <= depth;
            if (ok && !cost) {
                cost = depth + 1;
                from = hit;
            }
            reachable = __ballot_sync(ALL, ok);
            ++depth;
        }
        if (i <= size) {
            U key = (cost-1 == cross) ? win : NONE;
            if (from & (bit >> 1)) key = min(key, pair.x);
            if (from & (bit >> 2)) key = min(key, pair.y);
            if (first != NONE && (from & (bit >> (first & LENGTH_MASK)))) key = min(key, first);
            if (second == 0) {
                // Replay only intra-tile edges on cache overflow.
                parent = pair.z;
                base = pair.w;
                for (U j = i-2; j > tile+1 && base != NONE;) {
                    U pos = base + bytes[start + --j];
                    Node v = unpack(nodes[pos]);
                    if (v.parent != parent) break;
                    parent = pos;
                    base = v.base == FIELD ? NONE : v.base;
                    if (v.token != FIELD && (from & (1u << (j-tile-1))))
                        key = min(key, decision(v.token, i-j));
                }
            } else if (second != NONE && (from & (bit >> (second & LENGTH_MASK)))) {
                key = min(key, second);
            }
            dp[i] = cost;
            path[i] = key;
        }
        __syncwarp();
    }
    // Reuse the dead costs for a coalesced copy of the selected path.
    U count = dp[size], offset = 0;
    if (!lane) {
        offset = atomicAdd(total, count);
        ranges[s] = make_uint2(offset, count);
        U out = count;
        for (U j = size; j;) {
            U key = path[j];
            dp[--out] = key >> LENGTH_BITS;
            j -= key & LENGTH_MASK;
        }
    }
    offset = __shfl_sync(ALL, offset, 0);
    __syncwarp();
    for (U i = lane; i < count; i += 32) ids[offset+i] = dp[i];
}

template<class T, bool Host = false> struct Buffer {
    T* p = nullptr;
    size_t capacity = 0;
    ~Buffer() { release(); }
    void release() {
        if (p) {
            if (Host) cudaFreeHost(p);
            else cudaFree(p);
            p = nullptr;
            capacity = 0;
        }
    }
    cudaError_t reserve(size_t n) {
        if (n <= capacity) return cudaSuccess;
        release();
        auto err = Host ? cudaMallocHost(&p, n * sizeof(T)) : cudaMalloc(&p, n * sizeof(T));
        if (err == cudaSuccess) capacity = n;
        return err;
    }
};

struct Encoder {
    Buffer<Node> trie;
    Buffer<uint4> table;
    Buffer<Packed> packed;
    Buffer<unsigned char> bytes;
    Buffer<U> ends, order, ids, total;
    Buffer<uint2> ranges;
    Buffer<Step> steps;
    Buffer<U, true> staging;
    Buffer<uint2, true> host_ranges;
    cudaEvent_t upload = nullptr, begin = nullptr, end = nullptr;
    ~Encoder() {
        if (upload) cudaEventDestroy(upload);
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
    }
};
#define CHECK(call) do { auto err = (call); if (err != cudaSuccess) return cudaGetErrorString(err); } while(0)

extern "C" void kt_free(Encoder* e) { delete e; }
extern "C" const char* kt_new(Encoder** out, const Node* nodes, size_t n) {
    Encoder* e = *out = new (std::nothrow) Encoder;
    if (!e) return "encoder allocation failed";
    CHECK(cudaEventCreate(&e->upload));
    CHECK(cudaEventCreate(&e->begin));
    CHECK(cudaEventCreate(&e->end));
    CHECK(e->trie.reserve(n));
    CHECK(cudaMemcpy(e->trie.p, nodes, n*sizeof(Node), cudaMemcpyHostToDevice));
    if (nodes[0].base == NONE || n > FIELD) return nullptr;
    for (U b = 0; b < 256; ++b) {
        Node v = nodes[nodes[0].base+b];
        if (v.parent != 0 || v.token == NONE) return nullptr;
    }
    for (size_t i = 0; i < n; ++i)
        if (nodes[i].token != NONE && nodes[i].token >= FIELD) return nullptr;
    CHECK(e->table.reserve(65536));
    CHECK(e->packed.reserve(n));
    pack<<<(n+127)/128,128>>>(e->trie.p, e->packed.p, n);
    pairs<<<256,256>>>(e->trie.p, e->table.p);
    CHECK(cudaGetLastError());
    return nullptr;
}

// Reuse pinned input storage for the return trip after the H2D copy.
extern "C" const char* kt_prepare(Encoder* e, U size, U n, U** staging, uint2** ranges) {
    CHECK(e->staging.reserve(size));
    CHECK(e->host_ranges.reserve(n));
    *staging = e->staging.p;
    *ranges = e->host_ranges.p;
    return nullptr;
}

template<int Capacity, int Warps>
void launch(Encoder* e, U first, U last) {
    if (first == last) return;
    encode_warp<Capacity,Warps><<<(last-first-1)/Warps+1,Warps*32>>>(
        e->packed.p, e->table.p, e->bytes.p, e->ends.p, e->order.p + first,
        last-first, e->ids.p, e->ranges.p, e->total.p);
}

extern "C" const char* kt_run(Encoder* e, U size, const U* ends, const U* order, U n,
                              U* used, float* kernel_ms, double* total_ms, double* prepare_ms) {
    auto prepare = std::chrono::steady_clock::now();
    CHECK(e->bytes.reserve(size));
    CHECK(e->ends.reserve(n));
    CHECK(e->order.reserve(n));
    CHECK(e->ids.reserve(size));
    CHECK(e->ranges.reserve(n));
    CHECK(e->total.reserve(1));
    // schedule() partitions by the highest set bit of segment length.
    auto split = [&](U limit) -> U {
        if (!e->table.p) return n;
        return std::partition_point(order, order+n, [&](U s) {
            return ends[s] - (s ? ends[s-1] : 0) >= limit;
        }) - order;
    };
    U general = split(2048), large = split(512), medium = split(128);
    if (general) CHECK(e->steps.reserve(size));
    auto start = std::chrono::steady_clock::now();
    CHECK(cudaEventRecord(e->upload));
    CHECK(cudaMemcpy(e->bytes.p, e->staging.p, size, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(e->ends.p, ends, n*sizeof(U), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(e->order.p, order, n*sizeof(U), cudaMemcpyHostToDevice));
    CHECK(cudaEventRecord(e->begin));
    CHECK(cudaMemset(e->total.p, 0, sizeof(U)));
    if (general) {
        encode<<<(general-1)/128+1,128>>>(e->trie.p, e->bytes.p, e->ends.p, e->order.p,
            general, e->steps.p, e->ids.p, e->ranges.p, e->total.p);
    }
    launch<2048,2>(e, general, large);
    launch<512,4>(e, large, medium);
    launch<128,4>(e, medium, n);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(e->end));
    CHECK(cudaMemcpy(used, e->total.p, sizeof(U), cudaMemcpyDeviceToHost));
    if (*used > size) return "CUDA token count exceeds batch size";
    CHECK(cudaMemcpy(e->host_ranges.p, e->ranges.p, n*sizeof(uint2), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(e->staging.p, e->ids.p, *used*sizeof(U), cudaMemcpyDeviceToHost));
    *total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
    CHECK(cudaEventElapsedTime(kernel_ms, e->begin, e->end));
    float upload_ms;
    CHECK(cudaEventElapsedTime(&upload_ms, e->upload, e->begin));
    *prepare_ms = std::chrono::duration<double, std::milli>(start-prepare).count() + upload_ms;
    return nullptr;
}
