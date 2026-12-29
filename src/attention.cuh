#pragma once
#include "attention_launch.cuh"
#include "kv.cuh"
#include "stripe_sync.cuh"

namespace hy {
// high-water marks are monotonic between request resets. A rejected
// speculative tail must never evict the same valid row a second time.
__global__ void spill(Cache c, const int *base) {
    int incoming = c.bind(base, blockIdx.y, 32);
    if (incoming < c.hot || incoming < (c.rows ? c.rows[blockIdx.y].previous : base[-2]))
        return;
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= c.rowUnits(32) / 8)
        return;
    auto from = reinterpret_cast<const Vec *>(c.write(incoming, 32));
    auto to = reinterpret_cast<Vec *>(c.cold + size_t(incoming - c.hot) * c.rowUnits(32));
    to[i] = from[i];
}
struct SlidingState {
    int control[3];
    float sink[32];
    Placement slots[MaxVerifyRows];
};
struct AttentionPeers {
    static constexpr int Blocks = 2 + (Hidden + 2047) / 2048;
    static constexpr int QueryTiles = 1024 / 8, KeyTiles = 576 / 8;
    static constexpr int Extra = QueryTiles + KeyTiles - 2;
    PeerRows rows;
    SlidingState *state[3]{};
    const B *hidden = nullptr;
};
// For each sliding row, the last projection tile of each matrix
// normalizes and publishes just that latent. No CTA waits for another
// to be scheduled. The counters are zero on entry and reset on exit.
template <bool Publish = false, bool Project = false>
__global__ void latentNormalize(const int *base, Cache cache, Attn a, B *q, B *kv, B *k, int heads,
                                AttentionPeers peers = {}, unsigned *counts = nullptr) {
    static_assert(!Project || Publish);
    int token = blockIdx.y, rows = gridDim.y;
    q += token * 1024;
    kv += token * 576;
    k += token * 512;
    int block = blockIdx.x;
    if constexpr (Project) {
        constexpr int tiles = AttentionPeers::QueryTiles + AttentionPeers::KeyTiles;
        if (block < tiles) {
            bool key = block >= AttentionPeers::QueryTiles;
            int row = (block - (key ? AttentionPeers::QueryTiles : 0)) * 8 + threadIdx.x / 32;
            auto mat = key ? a.kva : a.qa;
            float v = dotRow<false, Hidden>(mat, peers.hidden + token * Hidden, row);
            if (!(threadIdx.x % 32))
                (key ? kv : q)[row] = b(v);
            int count = key ? AttentionPeers::KeyTiles : AttentionPeers::QueryTiles;
            if (!lastTile(counts[2 * token + int(key)], count))
                return;
            block = int(key);
        } else
            block -= AttentionPeers::Extra;
    }
    if constexpr (Publish) {
        if (block >= AttentionPeers::Blocks) {
            prefetchTile(a.gate.w, AttentionPeers::Blocks + (Project ? AttentionPeers::Extra : 0));
            return;
        }
        // Send hidden rows concurrently with the two RMS reductions. The
        // global latent path only needs hidden and normalized Q on peers.
        if (block >= 2) {
            int i = (block - 2) * blockDim.x + threadIdx.x;
            if (i < Hidden / 8) {
                int index = token * (Hidden / 8) + i;
                peers.rows.store(index, vec(peers.hidden + 8 * index));
            }
            int localHeads = peers.state[1] ? 16 : 32;
            if (heads == 64 && i < localHeads) {
                if (token)
                    return;
#pragma unroll
                for (int r = 0; r < 3; ++r) {
                    if (!peers.state[r])
                        continue;
                    if (i < 3)
                        peers.state[r]->control[i] = base[i - 2];
                    if (cache.rows && i < rows)
                        peers.state[r]->slots[i] = cache.rows[i];
                    peers.state[r]->sink[i] = a.sink[localHeads * (r + 1) + i];
                }
            }
            return;
        }
    }
    int n = block ? 512 : 1024;
    const B *x = block ? kv : q;
    B *y = block ? k : q;
    const B *w = block ? a.knorm : a.qnorm;
    float r = rms(x, n);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[i] = norm(x[i], r, w[i]);
    if constexpr (Publish) {
        if (block && heads == 64 && threadIdx.x < 8) {
            int tail = rows * (Hidden + 1024 + 512) + token * 576 + 512;
            peers.rows.store(tail / 8 + threadIdx.x, vec(kv + 512 + threadIdx.x * 8));
        }
        if (!block || heads == 64) {
            __syncthreads();
            int start = rows * (Hidden + (block ? 1024 : 0)) + token * n;
            if (threadIdx.x < n / 8)
                peers.rows.store(start / 8 + threadIdx.x, vec(y + threadIdx.x * 8));
        }
        if (heads == 32 || rows > 1 || cache.rows)
            return; // packLatent or packKV owns the rotary key.
    }
    if (block && threadIdx.x < 64)
        cache.pe[(*base % cache.capacity) * 64 + threadIdx.x] =
            rope(kv + 512, threadIdx.x, cache.rotary(*base, threadIdx.x), heads == 32 ? 1e7f : 1e4f);
}
template <bool FP8, bool Window = false>
__global__ void expandQKV(const int *base, Cache cache, Attn a, int heads, const B *qa, const B *k, const B *x,
                          B *q, B *gate, B *queries, B *expanded, int offset = 0, const B *posKey = nullptr,
                          const __grid_constant__ StripeLink link = {}, unsigned ticket = 0) {
    if constexpr (Window && FP8)
        link.release(ticket);
    if (posKey && blockIdx.x + 1 == gridDim.x) {
        int t = threadIdx.x;
        if (t < 64)
            cache.pe[(*base % cache.capacity) * 64 + t] =
                rope(posKey + 512, t, cache.rotary(*base, t), 1e4f);
        return;
    }
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int width = a.qb.n;
    q += offset * 256;
    gate += offset * 256;
    bool write = threadIdx.x % 32 == 0;
    if (row < width) {
        float v = dotRow<FP8, 1024>(a.qb, qa, row);
        int rot = row % 256 - 192;
        if (rot >= 0) {
            __shared__ B tile[8];
            if (write)
                tile[threadIdx.x / 32] = b(v);
            __syncthreads();
            if (write) {
                float phase =
                    cache.rotary(*base, rot) * __powf(!Window && heads == 32 ? 1e7f : 1e4f, -float(rot / 2) / 32.f);
                float cs, sn;
                __sincosf(phase, &sn, &cs);
                q[row] = b(roundB(v) * cs + f(tile[(threadIdx.x / 32) ^ 1]) * ((rot & 1) ? sn : -sn));
            }
        } else if (write)
            q[row] = b(v);
    } else if (row < width * 2) {
        float v = dotRow<FP8, Hidden>(a.gate, x, row - width);
        if (write)
            gate[row - width] = b(v);
    } else if (row < width * 2 + a.kvb.n) {
        int j = row - width * 2;
        float v = dotRow<false, 512>(a.kvb, k, j);
        if (write)
            (expanded ? expanded : cache.write(*base, heads))[offset * 448 + j] = b(v);
    } else {
        int j = row - width * 2 - a.kvb.n;
        float v = dotRow<false>(a.index.query, qa, j);
        if (write)
            queries[j] = b(v);
    }
}
__global__ void normQK(Attn a, B *q, const B *kv, B *k, B *peOut = nullptr) {
    int n = blockIdx.y ? 512 : 1024;
    auto x = blockIdx.y ? kv + blockIdx.x * 576 : q + blockIdx.x * 1024;
    B *y = blockIdx.y ? k + blockIdx.x * 512 : q + blockIdx.x * 1024;
    auto w = blockIdx.y ? a.knorm : a.qnorm;
    float r = rms(x, n);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[i] = norm(x[i], r, w[i]);
    if (blockIdx.y && peOut && threadIdx.x < 8)
        reinterpret_cast<Vec *>(peOut + blockIdx.x * 64)[threadIdx.x] = vec(x + 512 + threadIdx.x * 8);
}
__global__ void compressKV(const int *base, Cache cache, const B *expanded, int heads) {
    int t = threadIdx.x;
    if (t < 56)
        quantStore(cache.write(*base, heads) + blockIdx.x * cache.units, cache.units, t,
                   vec(expanded + blockIdx.x * 448 + t * 8));
}
__global__ void packKV(Cache cache, const B *expanded, const B *kv, B *q, const int *base, int heads,
                       int offset = 0, bool window = false) {
    int pos = cache.bind(base, blockIdx.y + offset, heads), slot = pos % cache.capacity;
    int row = blockIdx.y * heads + blockIdx.x;
    float theta = heads == 32 && !window ? 1e7f : 1e4f;
    int t = threadIdx.x;
    if (t < 56) {
        auto v = vec(expanded + row * 448 + t * 8);
        B *dst = cache.write(pos, heads) + blockIdx.x * cache.units;
        if (cache.units == 448)
            *reinterpret_cast<Vec *>(dst + t * 8) = v;
        else
            quantStore(dst, cache.units, t, v);
    }
    B *x = q + row * 256 + 192;
    B v = rope(x, t, cache.rotary(pos, t), theta);
    if (!blockIdx.x)
        cache.pe[slot * 64 + t] = rope(kv + blockIdx.y * 576 + 512, t, cache.rotary(pos, t), theta);
    __syncthreads();
    x[t] = v;
}
// Compressed indexer. Store unpooled tokens for incremental writes and
// speculative rewind; publish the group only after its fourth key arrives.
__device__ inline void publishPool(int pos, Index ix, Cache cache) {
    if (pos % 4 != 3)
        return;
    const B *keys = cache.unpooled(pos - 3);
    int i = threadIdx.x;
    float s[4], v[4], maxval = -CUDART_INF_F;
    for (int j = 0; j < 4; j++) {
        s[j] = ix.ape[j * 128 + i];
        v[j] = 0;
    }
#pragma unroll
    for (int col = 0; col < 128; ++col) {
        float a = ix.gate[i * 128 + col], b = ix.value[i * 128 + col];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = f(keys[j * 128 + col]);
            s[j] = fmaf(x, a, s[j]);
            v[j] = fmaf(x, b, v[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
        maxval = fmaxf(maxval, s[j]);
    float sum = 0, d = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float p = __expf(s[j] - maxval);
        sum += p;
        d = fmaf(p, v[j], d);
    }
    d /= sum;
    float inv = rsqrtf(reduce(d * d) / 128 + 1e-5f);
    __shared__ B pooled[128];
    pooled[i] = b(d * inv * ix.norm[i]);
    __syncthreads();
    cache.groups[(pos / 4) * 128 + i] =
        i < 64 ? pooled[i] : rope(pooled + 64, i - 64, cache.rotary(pos - 3, i - 64), 1e7f);
}
// A decode block has at most eight consecutive rows from one request.
// The final new row in each four-key group owns its update. Older rows
// are already in the ring, including the prefix of a rewound group.
__device__ inline void publishIndexKeys(int pos, Index ix, Cache cache, const B *key) {
    int row = blockIdx.y;
    if (pos % 4 != 3 && row + 1 != gridDim.y)
        return;
    for (int i = min(row, pos % 4); i >= 0; --i) {
        const B *x = key + (row - i) * 128;
        int t = threadIdx.x;
        float r = rms(x, 128);
        cache.unpooled(pos - i)[t] = norm(x[t], r, ix.gamma[t]);
    }
    __syncthreads();
    publishPool(pos, ix, cache);
}
__device__ inline void rotateIndexQuery(int pos, Cache cache, B *query, int head) {
    int t = threadIdx.x;
    if (t < 64) {
        B *q = query + blockIdx.y * 2048 + head * 128 + 64;
        B v = rope(q, t, cache.rotary(pos, t), 1e7f);
        __syncwarp();
        q[t] = v;
    }
}
template <bool Incremental = false>
__global__ void indexNormalize(const int *base, Index ix, const B *key, B *query, Cache cache) {
    int pos = cache.bind(base, blockIdx.y, 32), t = threadIdx.x;
    if (!blockIdx.x) {
        key += blockIdx.y * 128;
        float r = rms(key, 128);
        cache.unpooled(pos)[t] = norm(key[t], r, ix.gamma[t]);
        if constexpr (Incremental) {
            __syncthreads();
            publishPool(pos, ix, cache);
        }
    } else
        rotateIndexQuery(pos, cache, query, blockIdx.x - 1);
}
__global__ void poolKeys(const int *base, Index ix, Cache cache) {
    int pos = cache.bind(base, blockIdx.x, 32);
    publishPool(pos, ix, cache);
}
// Single-CTA-per-token index normalization and 16-head RoPE (computes cos/sin once).
__global__ void indexNormalizeFast(const int *base, Index ix, const B *key, B *query, Cache cache,
                                   bool rotateQ) {
    int row = blockIdx.x, t = threadIdx.x;
    int pos = cache.bind(base, row, 32);
    __shared__ float cs[32], sn[32], sq[4];
    if (t < 128) {
        float v = f(key[row * 128 + t]);
        float s = warp(v * v);
        if ((t & 31) == 0)
            sq[t / 32] = s;
        __syncthreads();
        float r = rsqrtf((sq[0] + sq[1] + sq[2] + sq[3]) / 128.f + 1e-5f);
        cache.unpooled(pos)[t] = b(roundB(v * r) * f(ix.gamma[t]));
    } else {
        if (rotateQ && t < 160) {
            int p = t - 128;
            float angle = pos * __powf(1e7f, -float(p) / 32.f);
            __sincosf(angle, &sn[p], &cs[p]);
        }
        __syncthreads();
    }
    if (!rotateQ)
        return;
    __syncthreads();
#pragma unroll
    for (int idx = t; idx < 16 * 32; idx += 256) {
        int h = idx / 32, pair = idx % 32;
        auto *ptr = reinterpret_cast<unsigned *>(query + row * 2048 + h * 128 + 64) + pair;
        unsigned u = *ptr;
        float x0 = f(B(u)), x1 = f(B(u >> 16));
        *ptr = bits(b(x0 * cs[pair] - x1 * sn[pair]), b(x1 * cs[pair] + x0 * sn[pair]));
    }
}
// Launch only completed 4-token groups and stage the 4x128 keys in shared memory.
__global__ void poolKeysFast(const int *base, Index ix, Cache cache, int n) {
    int startPos = *base;
    int first = (3 - (startPos & 3)) & 3;
    int row = first + blockIdx.x * 4;
    if (row >= n)
        return;
    int pos = startPos + row;
    const B *keys = cache.unpooled(pos - 3);
    int i = threadIdx.x;
    __shared__ float sk[4][128];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        sk[j][i] = f(keys[j * 128 + i]);
    __syncthreads();
    float s[4], v[4], maxval = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s[j] = ix.ape[j * 128 + i];
        v[j] = 0.f;
    }
#pragma unroll 4
    for (int col = 0; col < 128; ++col) {
        float a = ix.gate[i * 128 + col], b1 = ix.value[i * 128 + col];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x = sk[j][col];
            s[j] = fmaf(x, a, s[j]);
            v[j] = fmaf(x, b1, v[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
        maxval = fmaxf(maxval, s[j]);
    float sum = 0, d = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float p = __expf(s[j] - maxval);
        sum += p;
        d = fmaf(p, v[j], d);
    }
    d /= sum;
    float inv = rsqrtf(reduce(d * d) / 128.f + 1e-5f);
    __shared__ B pooled[128];
    pooled[i] = b(d * inv * ix.norm[i]);
    __syncthreads();
    cache.groups[(pos / 4) * 128 + i] =
        i < 64 ? pooled[i] : rope(pooled + 64, i - 64, cache.rotary(pos - 3, i - 64), 1e7f);
}
template <int Heads, bool Draft = false, bool Quant = false, int Warps = 8, bool ResidentPrefill = false,
          bool Window = Heads == 16>
__global__ void __launch_bounds__(Warps * 32) attend(const int *base, Cache cache, const B *q, const B *gate,
                                                     const float *sinks, const int *chosen, B *output,
                                                     PeerRows peers = {}) {
    // Run consecutive queries for the same head together, keeping
    // their common K/V rows in L2 even after sparse selection begins.
    static_assert(!ResidentPrefill || (Heads == 32 && !Draft && !Quant && Warps == 8));
    int token = ResidentPrefill ? blockIdx.x : blockIdx.y;
    if (cache.owners > 1 && cache.rows && cache.rows[token].slot % cache.owners != cache.rank)
        return;
    constexpr bool Sparse = Heads == 32 && !Window;
    constexpr int Limit = Draft ? 2056 : Sparse ? 2048 : 512;
    int tid = threadIdx.x, lane = tid % 32, w = tid / 32, head = ResidentPrefill ? blockIdx.y : blockIdx.x;
    int pos = ResidentPrefill ? *base + token : cache.bind(base, token, Heads);
    int count = Sparse && pos >= 2048 ? 2044 + (pos % 4) + 1 : min(pos + 1, Limit);
    int history = *base <= 2048 ? *base : 2045 + ((*base - 1) % 4);
    if constexpr (Draft)
        count = history + token + 1;
    int start = Sparse ? 0 : pos + 1 - count;
    // A sliding window wraps at most once. Hoist the variable divisor
    // out of both QK and PV, including the single-token graph.
    int ring = Sparse ? 0 : start % cache.capacity;
    int row = (token * Heads + head) * 256;
    __shared__ float scores[Limit], acc[8][256];
    constexpr int Pack = 64 / Warps;
    static_assert(Warps == 8 || Warps == 16 || Warps == 32);
    constexpr bool stage = Sparse && (Warps > 8 || ResidentPrefill);
    __shared__ int group[stage ? 512 : 1];
    if constexpr (stage) {
        if (pos >= 2048) {
            for (int t = tid; t < 512; t += Warps * 32)
                group[t] = chosen[token * 512 + t] * 4;
            __syncthreads();
        }
    }
    auto slot = [&](int i) {
        if constexpr (Draft) {
            if (i >= history)
                return int(*base + i - history);
            if (*base <= 2048)
                return i;
            return chosen[((*base - 1) % 8) * 512 + i / 4] * 4 + i % 4;
        }
        if constexpr (!Sparse) {
            int idx = ring + i;
            return idx >= cache.capacity ? idx - cache.capacity : idx;
        }
        return pos >= 2048 ? (stage ? group[i / 4] : chosen[token * 512 + i / 4] * 4) + i % 4 : i;
    };
    auto address = [&](int index) -> const B * {
        if constexpr (Draft) {
            if (index >= *base)
                return cache.kv + size_t(cache.hot + index % 8) * Heads * 448;
        }
        if constexpr (ResidentPrefill || (!Sparse && !Quant))
            return cache.kv + size_t(index) * Heads * 448;
        return cache.read(index, Heads, cache.rows ? cache.rows[token].high : base[-1]);
    };
    auto load = [&](int index, int t) {
        auto p = address(index);
        if constexpr (Quant)
            return quantLoad(p + head * cache.units, cache.units, t);
        else
            return vec(p + head * 448 + t * 8);
    };
    Vec query = vec(q + row + lane * 8);
    float mx = sinks[head];
#pragma unroll(ResidentPrefill ? 8 : 4)
    for (int i = w; i < count; i += Warps) {
        int s = slot(i);
        auto key = lane < 24 ? load(s, lane) : vec(cache.pe + s * 64 + (lane - 24) * 8);
        float v = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            v = fmaf(f(query.x[j]), f(key.x[j]), v);
        v = warp(v) * (1.f / 16);
        if (!lane)
            scores[i] = v;
        mx = fmaxf(mx, v);
    }
    mx = reduce<true>(mx);
    float sum = 0;
    if (tid < 256)
        for (int i = tid; i < count; i += 256) {
            float p = __expf(scores[i] - mx);
            sum += p;
            scores[i] = p;
        }
    float inv = 1.f / (reduce(sum) + __expf(sinks[head] - mx));
    // PV retains eight independent reduction stripes in every variant.
    // Additional warps split output channels, never the reduction itself.
    int stripe = w % 8, col = ((w / 8) * 32 + lane) * Pack;
    float result[Pack] = {};
#pragma unroll(ResidentPrefill || (!Sparse && Warps == 32) ? 8 : 4)
    for (int i = stripe; i < count; i += 8) {
        int key = slot(i);
        Vec value;
        if constexpr (Pack == 8)
            value = load(key, 24 + lane);
        else {
            const B *src = address(key) + head * 448 + 192 + col;
            if constexpr (Pack == 4)
                *reinterpret_cast<uint2 *>(value.x) = *reinterpret_cast<const uint2 *>(src);
            else
                *reinterpret_cast<unsigned *>(value.x) = *reinterpret_cast<const unsigned *>(src);
        }
        float p = roundB(scores[i] * inv);
#pragma unroll
        for (int j = 0; j < Pack; ++j)
            result[j] = fmaf(p, f(value.x[j]), result[j]);
    }
#pragma unroll
    for (int j = 0; j < Pack; ++j)
        acc[stripe][col + j] = result[j];
    __syncthreads();
    if (tid >= 256)
        return;
    float v = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        v += acc[j][tid];
    constexpr int outputHeads = Window ? 64 : Heads;
    B resultValue = b(roundB(v) * roundB(sig(f(gate[row + tid]))));
    int index = (token * outputHeads + head) * 256 + tid;
    output[index] = resultValue;
    if constexpr (Window)
        peers.publish(index, resultValue);
}
// Reuse the sliding K/V across adjacent verification queries. Shift the PV
// stripes by the window displacement so every query retains its own order.
__global__ void attendWindow(const int *base, Cache c, int n, const B *q, const B *gate, const float *sink, B *out) {
    constexpr int N = 2, Warps = 16;
    int tid = threadIdx.x, lane = tid % 32, w = tid / 32;
    int token = blockIdx.x * N, head = blockIdx.y, pos = *base + token;
    int heads = gridDim.y;
    int row = (token * heads + head) * 256;
    int start = max(0, pos - 511), ring = start % c.capacity;
    int end = min(pos + 1, 512) + min(N, n - token) - 1;
    auto slot = [&](int i) {
        int index = ring + i;
        return index >= c.capacity ? index - c.capacity : index;
    };
    __shared__ float scores[N][512], acc[N][8][256];
    Vec query[N];
    float mx[N], inv[N];
    int delta[N], count[N];
#pragma unroll
    for (int t = 0; t < N; ++t) {
        int offset = min(t, n - token - 1);
        query[t] = vec(q + row + heads * 256 * offset + lane * 8);
        mx[t] = sink[head];
        count[t] = min(pos + 1 + offset, 512);
        delta[t] = pos + 1 + offset - count[t] - start;
    }
#pragma unroll 4
    for (int i = w; i < end; i += Warps) {
        int idx = slot(i);
        auto key = lane < 24 ? vec(c.kv + (size_t(idx) * heads + head) * 448 + lane * 8)
                             : vec(c.pe + idx * 64 + (lane - 24) * 8);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float v = warp(dot8(query[t], key, 0)) * .0625f;
            int j = i - delta[t];
            if (unsigned(j) < unsigned(count[t])) {
                if (!lane)
                    scores[t][j] = v;
                mx[t] = fmaxf(mx[t], v);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        mx[t] = reduce<true>(mx[t]);
        float sum = 0;
        if (tid < 256)
            for (int i = tid; i < count[t]; i += 256) {
                float p = __expf(scores[t][i] - mx[t]);
                sum += p;
                scores[t][i] = p;
            }
        inv[t] = 1.f / (reduce(sum) + __expf(sink[head] - mx[t]));
    }
    constexpr int Pack = 64 / Warps;
    int stripe = w % 8, col = ((w / 8) * 32 + lane) * Pack;
    float result[N][Pack]{};
#pragma unroll 4
    for (int i = stripe; i < end; i += 8) {
        auto src = c.kv + (size_t(slot(i)) * heads + head) * 448 + 192 + col;
        auto val = *reinterpret_cast<const uint2 *>(src);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            int j = i - delta[t];
            if (unsigned(j) < unsigned(count[t])) {
                float p = roundB(scores[t][j] * inv[t]);
#pragma unroll
                for (int k = 0; k < Pack; ++k)
                    result[t][k] = fmaf(p, f(B((k < 2 ? val.x : val.y) >> ((k % 2) * 16))), result[t][k]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t)
#pragma unroll
        for (int j = 0; j < Pack; ++j)
            acc[t][(stripe + 8 - delta[t]) % 8][col + j] = result[t][j];
    __syncthreads();
    if (tid >= 256)
        return;
#pragma unroll
    for (int t = 0; t < N; ++t) {
        if (token + t < n) {
            float v = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                v += acc[t][j][tid];
            int idx = row + t * heads * 256 + tid;
            out[((token + t) * 64 + head) * 256 + tid] = b(roundB(v) * roundB(sig(f(gate[idx]))));
        }
    }
}
} // namespace hy
