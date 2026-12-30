#include "weights.h"
#include "host_kernels.h"
#include "gguf.h"
#include "placement.h"
#include "dense_encoder.h"
#include "check.h"
#include "metadata.h"
#include <fastllm_runtime/host.h>
#include <fastllm_runtime/upload.h>
#include <fastllm_runtime/readers.h>
#include <sys/stat.h>
#include <condition_variable>
#include <mutex>
#include <fastllm_runtime/moe/frequency.h>
#include <numeric>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <map>
#include <thread>
#include <cstring>
#include <unordered_map>
#include <cmath>
#include <cstdio>

namespace hy {
namespace {
using namespace meta;
using std::string;
using std::to_string;
using Path = std::filesystem::path;

struct Mapping;
struct Tensor {
    const Byte *data;
    string type;
    std::vector<int> shape;
    size_t bytes;
    Mapping *file = nullptr;
};
using Table = std::map<string, Tensor>;
struct Mapping {
    const Byte *data;
    size_t bytes;
    Path path;
    dev_t device;
    ino_t inode;

    explicit Mapping(const Path &file) : path(file) {
        int fd = flrt::io::openRead(path);
        require(fd >= 0, "Cannot open " + file.string());
        struct stat info{};
        if (fstat(fd, &info) || info.st_size <= 8) {
            close(fd);
            throw std::runtime_error("Invalid shard " + file.string());
        }
        bytes = info.st_size;
        device = info.st_dev;
        inode = info.st_ino;
        auto p = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        require(p != MAP_FAILED, "Cannot map " + file.string());
        data = static_cast<const Byte *>(p);
    }

    // Keep only one active reader descriptor, even for many shards or ranks.
    int reopen() const {
        int fd = flrt::io::openRead(path);
        require(fd >= 0, "Cannot reopen " + path.string());
        struct stat info{};
        if (fstat(fd, &info) || info.st_dev != device || info.st_ino != inode || info.st_size != off_t(bytes)) {
            close(fd);
            throw std::runtime_error("Checkpoint changed during load: " + path.string());
        }
        return fd;
    }
    ~Mapping() { munmap(const_cast<Byte *>(data), bytes); }
    Mapping(const Mapping &) = delete;
    bool retain = false;
};
#include "gg_weights.inc"
struct IndexFiles {
    std::map<string, Mapping> files;
    Table tensors;
    std::unique_ptr<GGWeights> gguf;
    explicit IndexFiles(const Path &dir) {
        if (gg::present(dir)) {
            gguf = std::make_unique<GGWeights>(dir, files);
            return;
        }
        auto index = load(dir / "model.safetensors.index.json");
        const auto &names = field(index, "weight_map");
        require(names.IsObject(), "Expected tensor map");
        std::unordered_map<std::string_view, std::string_view> owners;
        owners.reserve(names.MemberCount());
        for (auto &e : names.GetObject()) {
            require(owners.emplace(text(e.name), text(e.value)).second, "Duplicate index key");
            string file(text(e.value));
            require(file.size() > 12 && file.find_first_of("/\\") == string::npos &&
                        file.substr(file.size() - 12) == ".safetensors",
                    "Bad shard name");
            files.try_emplace(file, dir / file);
        }
        for (auto &[file, m] : files) {
            uint64_t size;
            std::memcpy(&size, m.data, 8);
            require(size < MaxBytes && size <= m.bytes - 8, "Bad header in " + file);
            const auto header = parse({reinterpret_cast<const char *>(m.data + 8), size_t(size)});
            std::vector<std::pair<size_t, size_t>> spans;
            for (auto &e : header.GetObject()) {
                string name(text(e.name));
                if (name == "__metadata__")
                    continue;
                require(owners.count(name) && owners.at(name) == file, "Wrong shard for " + name);
                auto &v = e.value;
                auto span = tensorSpan(v, m.bytes - size - 8);
                Tensor t{m.data + size + 8 + span.offset, string(text(field(v, "dtype"))), {}, span.size, &m};
                for (auto &d : array(field(v, "shape")))
                    t.shape.push_back(integer(d));
                require(tensors.emplace(name, std::move(t)).second, "Repeated tensor " + name);
                spans.emplace_back(span.offset, span.offset + span.size);
            }
            std::sort(spans.begin(), spans.end());
            for (size_t i = 1; i < spans.size(); ++i)
                require(spans[i - 1].second <= spans[i].first, "Overlapping tensors in " + file);
        }
        require(tensors.size() == names.MemberCount(), "Missing checkpoint tensors");
    }
    const Tensor &get(const string &name, const string &type, std::vector<int> shape) const {
        if (gguf)
            return gguf->get(name, type, shape);
        auto i = tensors.find(name);
        require(i != tensors.end(), "Missing " + name);
        auto &t = i->second;
        size_t bytes = type == "BF16" ? 2 : (type == "F8_E4M3" || type == "U8") ? 1 : 4;
        for (auto v : shape) {
            require(v > 0 && size_t(v) <= SIZE_MAX / bytes, "Invalid size " + name);
            bytes *= v;
        }
        require(t.type == type && shape == t.shape && bytes == t.bytes,
                "Unexpected dtype or dimensions of " + name);
        return t;
    }
};
struct HostArena {
    Byte *base;
    size_t bytes;
    HostArena(size_t size) : base(static_cast<Byte *>(flrt::host::allocate(size))), bytes(size) {
        if (!base)
            throw std::bad_alloc();
    }
    bool pinned = false;
    bool pin() {
        auto rc = cudaHostRegister(base, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (rc != cudaSuccess) {
            if (rc != cudaErrorMemoryAllocation && rc != cudaErrorHostMemoryAlreadyRegistered &&
                rc != cudaErrorNotSupported && rc != cudaErrorInvalidValue)
                GPU(rc);
            cudaGetLastError();
            return false;
        }
        pinned = true;
        void *mapped = nullptr;
        GPU(cudaHostGetDevicePointer(&mapped, base, 0));
        return mapped == base;
    }
    void unpin() {
        if (pinned) {
            cudaHostUnregister(base);
            pinned = false;
        }
    }
    ~HostArena() {
        unpin();
        flrt::host::release(base, bytes);
    }
    HostArena(const HostArena &) = delete;
};
// Reuse the same pinned workers for checkpoint reads. A worker owns the same
// first-touch tiles as in the host expert path, even across successive layers.
class Readers {
    std::mutex mutex;
    std::condition_variable start, done;
    std::vector<std::thread> team;
    int epoch = 0, remaining = 0;
    const int count;
    const Mapping *active = nullptr;
    int fd = -1;
    Byte *dst;
    size_t offset, bytes, grain, projectionBytes = 0;
    bool failed;
    static constexpr size_t EncodeWindow = 64u << 10;
    static_assert(EncodeWindow % DenseEncoder::Tile == 0);
    DenseEncoder *encoder = nullptr;
    bool firstTouch = false;
    // A scale row and its E2M1 codes are in different parts of each
    // matrix. Fault both ranges on the worker owning this output tile.
    // Assign a page crossing a boundary to the tile covering its centre.
    void touchNV(int id) {
        constexpr size_t tiles = Width / HostTile;
        size_t page = flrt::host::pageSize();
        auto touch = [&](size_t lo, size_t hi) {
            for (size_t i = ((lo + page / 2 - 1) / page) * page; i + page / 2 < hi; i += page)
                dst[i] = 0;
        };
        for (size_t i = id; i < bytes / NvMatrix * tiles; i += count) {
            size_t base = i / tiles * NvMatrix;
            size_t row = i % tiles * HostTile;
            auto stripe = [&](size_t start, size_t stride) {
                touch(start + row * stride, start + (row + HostTile) * stride);
            };
            stripe(base, Width / 2);
            stripe(base + Matrix / 2, Width / 16);
        }
    }
    void submit(std::unique_lock<std::mutex> &lock) {
        remaining = count;
        failed = false;
        ++epoch;
        start.notify_all();
        done.wait(lock, [&] { return remaining == 0; });
        require(!failed, "Cannot read weight");
    }
    void run(int id) {
        flrt::host::pinTeamWorker(id, count);
        Byte block[EncodeWindow];
        std::unique_lock lock(mutex);
        for (int seen = 0;;) {
            start.wait(lock, [&] { return seen != epoch; });
            if (epoch < 0)
                return;
            seen = epoch;
            lock.unlock();
            bool ok = true;
            if (firstTouch) {
                touchNV(id);
            } else {
                for (size_t i = id * grain; i < bytes && ok; i += grain * count) {
                    size_t n = std::min(bytes - i, grain);
                    // GGUF stores gate and up separately. Scatter the two
                    // projections into alternating slots as the workers read.
                    auto to = i + (projectionBytes ? i / projectionBytes * projectionBytes : 0);
                    ok = flrt::io::readExact(fd, encoder ? block : dst + to, n, offset + i);
                    if (ok && encoder)
                        encoder->append(block, i, n);
                }
            }
            lock.lock();
            failed |= !ok;
            if (!--remaining)
                done.notify_one();
        }
    }
    void finish() {
        {
            std::lock_guard lock(mutex);
            epoch = -1;
        }
        start.notify_all();
        for (auto &t : team)
            t.join();
    }

  public:
    explicit Readers(int workers) : count(workers) {
        try {
            for (int i = 0; i < count; i++)
                team.emplace_back([this, i] { run(i); });
        } catch (...) {
            finish();
            throw;
        }
    }
    ~Readers() {
        finish();
        if (fd >= 0)
            close(fd);
    }
    size_t position(const Tensor &t) {
        if (active != t.file) {
            if (fd >= 0)
                close(fd);
            fd = -1;
            fd = t.file->reopen();
            active = t.file;
        }
        return size_t(t.data - t.file->data);
    }
    void direct(void *out, const Tensor &t) {
        size_t pos = position(t);
        require(flrt::io::readExact(fd, out, t.bytes, pos), "Cannot read expert");
    }
    void read(void *out, const Tensor &t, size_t pos, size_t n, size_t tile = 0, DenseEncoder *pack = nullptr,
              size_t interleave = 0) {
        const size_t from = position(t) + pos;
        if (!pack && n < (512u << 10)) {
            require(flrt::io::readExact(fd, out, n, from), "Cannot read weight");
            return;
        }
        std::unique_lock lock(mutex);
        dst = static_cast<Byte *>(out);
        offset = from;
        bytes = n;
        const auto page = flrt::host::pageSize();
        const auto perThread = (bytes + count - 1) / count;
        grain = tile ? tile : std::min<size_t>(2ul << 20, (perThread + page - 1) / page * page);
        projectionBytes = interleave;
        require(!interleave || (tile && interleave % tile == 0 && n % interleave == 0),
                "Invalid projection stride");
        encoder = pack;
        if (encoder)
            grain = EncodeWindow;
        submit(lock);
        encoder = nullptr;
    }
    void placeNV(HostArena &arena, int workers) {
        auto nodes = flrt::host::topology().nodes.size();
        if (nodes < 2 || count % nodes || workers % nodes || (Width / HostTile) % nodes ||
            !flrt::host::pageSize()) {
            flrt::host::distribute(arena.base, arena.bytes);
            return;
        }
#ifdef MADV_NOHUGEPAGE
        madvise(arena.base, arena.bytes, MADV_NOHUGEPAGE);
#endif
        std::unique_lock lock(mutex);
        dst = arena.base;
        bytes = arena.bytes;
        firstTouch = true;
        submit(lock);
        firstTouch = false;
    }
};
class Transfers {
    static constexpr size_t Window = 32ul << 20;
    flrt::io::UploadWindows upload{Window};
    Readers readers;

  public:
    explicit Transfers(int workers) : readers(workers) {}
    void placeNV(HostArena &arena, int workers) { readers.placeNV(arena, workers); }
    void device(void *dst, const Tensor &t, size_t offset, size_t bytes) {
        if (!t.file || bytes < (128u << 10)) {
            GPU(cudaMemcpy(dst, t.data + offset, bytes, cudaMemcpyHostToDevice));
            return;
        }
        for (size_t i = 0; i < bytes; i += Window) {
            size_t n = std::min(bytes - i, Window);
            auto slot = upload.acquire(n);
            readers.read(slot.data, t, offset + i, n);
            GPU(cudaMemcpyAsync(static_cast<Byte *>(dst) + i, slot.data, n, cudaMemcpyHostToDevice,
                                slot.stream));
        }
    }
    using Destinations = std::array<Byte *, 8>;
    // The source contains a window of matrices. Each rank takes its
    // contiguous output rows, with interleaved gate/up at the destination.
    static void stripes(const std::vector<Shard> &ranks, const Destinations &dst, const char *src, size_t pitch,
                        int first, int count, int planes, int step = 1, int index = 0, bool nv = false) {
        for (size_t r = 0; r < ranks.size(); ++r) {
            auto p = ranks[r].part;
            int lo = std::max(first, p.begin * planes);
            int hi = std::min(first + count, p.end * planes);
            if (hi <= lo)
                continue;
            auto from = src + (lo - first) * pitch;
            size_t bytes = nv ? NvRowBytes : pitch / Width;
            size_t stripe = bytes * p.width;
            auto to = dst[r] + ((lo - p.begin * planes) * step + index) * stripe;
            GPU(cudaSetDevice(r));
            // Finish all reads before handing the window back to the loader.
            auto copy = [&](size_t row, size_t before) {
                auto rc =
                    cudaMemcpy2D(to + before * p.width, stripe * step, from + before * Width + p.col * row,
                                 pitch, p.width * row, hi - lo, cudaMemcpyHostToDevice);
                if (rc != cudaSuccess) {
                    cudaSetDevice(0);
                    GPU(rc);
                }
            };
            if (nv) {
                copy(Width / 2, 0);
                copy(Width / 16, Width / 2);
            } else
                copy(bytes, 0);
            GPU(cudaSetDevice(0));
        }
    }
    void shards(const Tensor &t, int keep, int planes, const std::vector<Shard> &ranks, const Destinations &dst,
                int step = 1, int index = 0) {
        size_t pitch = t.bytes / (Experts * planes);
        int limit = Window / pitch;
        require(limit > 0, "Oversized projection");
        for (int first = 0; first < keep * planes; first += limit) {
            int count = std::min(keep * planes - first, limit);
            auto slot = upload.acquire(count * pitch);
            readers.read(slot.data, t, first * pitch, count * pitch);
            stripes(ranks, dst, slot.data, pitch, first, count, planes, step, index);
        }
    }
    void gguf(const Tensor &t, int keep, int planes, int index, Byte *cpu, const std::vector<Shard> &ranks,
              const Destinations &dst) {
        size_t bytes = t.bytes / Experts;
        if (!ranks.empty())
            shards(t, keep, 1, ranks, dst, planes, index);
        else if (keep) {
            size_t limit = Window / bytes;
            require(limit > 0, "Oversized expert matrix");
            for (size_t id = 0; id < size_t(keep); id += limit) {
                size_t count = std::min(limit, keep - id);
                auto buf = upload.acquire(bytes * count);
                readers.read(buf.data, t, id * bytes, bytes * count);
                size_t pitch = planes * bytes;
                GPU(cudaMemcpy2DAsync(dst[0] + id * pitch + index * bytes, pitch, buf.data, bytes, bytes, count,
                                      cudaMemcpyHostToDevice, buf.stream));
            }
        }
        if (keep < Experts) {
            size_t tile = bytes / Width * HostTile;
            readers.read(cpu + index * bytes, t, keep * bytes, (Experts - keep) * bytes, tile, nullptr,
                         planes == 2 ? bytes : 0);
        }
    }
    // Each NVFP4 expert has three separately named tensors per projection.
    // Read only the resident window or the final cold slot. Never fault the
    // whole checkpoint into the process to extract the packed weights.
    void nv(IndexFiles &files, const string &prefix, int keep, int planes, Byte *cpu,
            const std::vector<Shard> &ranks, const Destinations &dst, std::vector<NvScale> &scales) {
        size_t unit = planes * NvMatrix;
        auto fill = [&](int id, Byte *dest) {
            for (int j = 0; j < planes; ++j) {
                int plane = planes == 1 ? 2 : j;
                string key = prefix + to_string(id) +
                             (plane == 2 ? ".down_proj."
                              : plane    ? ".up_proj."
                                         : ".gate_proj.");
                auto &w = files.get(key + "weight", "U8", {Width, Width / 2});
                auto &sc = files.get(key + "weight_scale", "F8_E4M3", {Width, Width / 16});
                auto &sc2 = files.get(key + "weight_scale_2", "F32", {});
                float global;
                readers.direct(dest, w);
                readers.direct(dest + w.bytes, sc);
                readers.direct(&global, sc2);
                require(std::isfinite(global) && global > 0, "Invalid NVFP4 multiplier");
                if (!ranks.empty() && id < keep)
                    scales[id].v[plane] = global;
                else
                    std::memcpy(dest + w.bytes + sc.bytes, &global, sizeof(global));
                dest += NvMatrix;
            }
        };
        int limit = Window / unit;
        for (int first = 0; first < keep; first += limit) {
            int count = std::min(keep - first, limit);
            auto slot = upload.acquire(count * unit);
            for (int j = 0; j < count; ++j)
                fill(first + j, reinterpret_cast<Byte *>(slot.data) + j * unit);
            if (ranks.empty())
                GPU(cudaMemcpyAsync(dst[0] + first * unit, slot.data, count * unit, cudaMemcpyHostToDevice,
                                    slot.stream));
            else
                stripes(ranks, dst, slot.data, NvMatrix, first * planes, count * planes, planes, 1, 0, true);
        }
        for (int id = keep; id < Experts; ++id)
            fill(id, cpu + (id - keep) * unit);
    }
    void finish() { upload.finish(); }
    void encode(DenseEncoder &pack, const Tensor &t) { readers.read(nullptr, t, 0, t.bytes, 0, &pack); }
    void host(void *dst, const Tensor &t, size_t offset, int workers, size_t tileBytes) {
        const auto nodes = flrt::host::topology().nodes.size();
        const bool stripe = tileBytes && nodes > 1 && workers % nodes == 0 && 24 % nodes == 0 &&
                            tileBytes % flrt::host::pageSize() == 0;
#ifdef MADV_NOHUGEPAGE
        if (stripe)
            madvise(dst, t.bytes - offset, MADV_NOHUGEPAGE);
#endif
        readers.read(dst, t, offset, t.bytes - offset, stripe ? tileBytes : 2ul << 20);
    }
};
constexpr int ExchangePeriod = 128;
} // namespace
struct HotSet {
    using Policy = flrt::moe::MoeFrequencyPolicy;
    Policy policy;
    std::array<int, Experts> physical, owner, order;
    std::vector<int> counts, active;
    int layer;
    bool promoted = false;
    HotSet(int id, int keep)
        : policy(std::vector<int>(Experts, 0), std::vector<int>(keep, 0), 1), counts(Experts, 0),
          active(Experts, 0), layer(id) {
        std::iota(owner.begin(), owner.end(), 0);
        physical = order = owner;
        policy.SetResidents(owner.data());
        policy.SetExclusivePrefix(keep);
    }
    void observe(int rows, int keep, Stats &stats, const int *recent = nullptr, int weight = 1) {
        for (int id = 0; id < Experts; ++id) {
            stats.lookups += counts[id];
            if (physical[id] < keep)
                stats.hits += counts[id];
            // Charge real routes once. Only the ranking sees the reweighting.
            counts[id] *= weight;
            if (recent)
                counts[id] += (rows / 256) * recent[physical[id]];
        }
        const int samples = rows * weight + (recent ? (rows / 256) * Promotions::Mass : 0);
        policy.ObservePrefill(0, counts, samples);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            float x = policy.Score(a), y = policy.Score(b);
            return x == y ? a < b : x > y;
        });
    }
    void select(int keep, const int *staged, int limit, Promotions &plan, Stats &stats);
    int admit(int id) {
        auto a = policy.SelectPrefill(id, 0, active);
        if (a.slot < 0)
            return -1;
        int cold = physical[id], hot = a.slot;
        policy.Admit(0, a);
        std::swap(physical[owner[hot]], physical[id]);
        std::swap(owner[hot], owner[cold]);
        return hot;
    }
};
struct Store::Allocations {
    std::array<std::unique_ptr<HotSet>, Layers> hot;
    std::vector<Byte> transit;
    int period = 0, limit = 0, workers = 1;
    bool tracking = false;
    IndexFiles input;
    std::vector<std::unique_ptr<HostArena>> host;
    std::vector<void *> gpu;
    std::vector<int> openFiles;
    std::vector<std::pair<int, void *>> remote;
    explicit Allocations(const Path &dir) : input(dir) {}
    void unpin() {
        for (auto &b : host)
            b->unpin();
    }
    ~Allocations() {
        unpin();
        for (auto fd : openFiles)
            close(fd);
        int prev = 0;
        cudaGetDevice(&prev);
        for (auto [id, ptr] : remote) {
            cudaSetDevice(id);
            cudaFree(ptr);
        }
        cudaSetDevice(prev);
        for (void *p : gpu)
            cudaFree(p);

        // Drop private pages and PTEs concurrently. This does not evict shared
        // checkpoint data from the OS cache. Owners still munmap on all paths.
        const int count = std::min(workers, 8);
        if (count < 2 || (host.empty() && input.files.empty()))
            return;
        try {
            flrt::io::runReaders(count, flrt::io::Team::IncludeCaller, [&](int id, const auto &) {
                auto discard = [&](const Byte *data, size_t bytes) {
                    constexpr size_t block = 16ul << 20;
                    for (size_t i = id * block; i < bytes; i += count * block)
                        madvise(const_cast<Byte *>(data) + i, std::min(block, bytes - i), MADV_DONTNEED);
                };
                for (const auto &b : host)
                    discard(b->base, b->bytes);
                for (const auto &[_, m] : input.files)
                    discard(m.data, m.bytes);
            });
        } catch (...) {
            // Thread creation is optional during teardown.
        }
    }
};
Store::~Store() = default;
// Query after allocating KV and the per-request staging buffers. Leave
// room for the file cache, device mappings and other processes.
static size_t expertPinBudget(bool duplex) {
    size_t total = 0, available = 0;
    if (auto *info = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        while ((!total || !available) && std::fgets(line, sizeof(line), info)) {
            if (std::sscanf(line, "MemTotal: %zu kB", &total) != 1)
                std::sscanf(line, "MemAvailable: %zu kB", &available);
        }
        std::fclose(info);
    }
    // In a container /proc/meminfo can describe the entire host.
    auto readLimit = [](const char *path, size_t &value) {
        auto *file = std::fopen(path, "r");
        if (!file)
            return false;
        bool ok = std::fscanf(file, "%zu", &value) == 1;
        std::fclose(file);
        return ok;
    };
    size_t limit, current;
    if (readLimit("/sys/fs/cgroup/memory.max", limit)) {
        if (!readLimit("/sys/fs/cgroup/memory.current", current) || current >= limit)
            return 0;
        total = std::min(total, limit / 1024);
        available = std::min(available, (limit - current) / 1024);
    }
    // A fully mapped EP pair avoids the large fallback upload packet.
    // Keep the available-memory and container limits even on that path.
    size_t cap = duplex ? total * 1024 / 5 * 4 : total * 1024 / 4 * 3;
    return std::min(cap, available * 1024 / 6 * 5);
}
size_t expertPinBudget() {
    return expertPinBudget(false);
}
Store::Store(const string &dir, const Options &o, int first, int end,
             const std::function<RankLayout(bool)> &prepareRanks)
    : mem(std::make_unique<Allocations>(dir)) {
    auto cfg = load(Path(dir) / "config.json");
    auto &c = field(cfg, "text_config");
    require(text(field(cfg, "model_type")) == "hy_v4_flash", "Expected Hy4.1 Flash");
    for (auto [key, v] : std::map<string, int>{{"hidden_size", Hidden},
                                               {"num_hidden_layers", Layers},
                                               {"vocab_size", Vocab},
                                               {"n_routed_experts", Experts},
                                               {"num_experts_per_tok", Routes},
                                               {"routed_expert_hidden_size", Width},
                                               {"moe_intermediate_size", Width},
                                               {"hc_mult", 4},
                                               {"sliding_window", 512},
                                               {"compressed_indexer_compress_ratio", 4},
                                               {"compressed_indexer_group_topk", 512},
                                               {"engram_seed", 0},
                                               {"engram_pad_id", 120002}})
        require(integer(field(c, key.c_str())) == v, "Unsupported " + key);
    require(o.context <= integer(field(c, "max_position_embeddings")), "Context exceeds checkpoint limit");
    auto layers = array(field(c, "layer_types"));
    require(layers.Size() == Layers, "Invalid layer types");
    auto &files = mem->input;
    bool quant = files.tensors.count("model.layers.1.mlp.experts.down_proj_packed");
    const bool nv = files.tensors.count("model.layers.1.mlp.experts.0.gate_proj.weight_scale_2");
    if (nv) {
        auto config = load(Path(dir) / "hf_quant_config.json");
        const auto &q = field(config, "quantization");
        require(!quant && text(field(q, "quant_algo")) == "NVFP4" && integer(field(q, "group_size")) == 16,
                "Expected ModelOpt NVFP4 group size 16");
        require(!o.disk, "NVFP4 requires in-memory CPU experts");
    }
    auto *gguf = files.gguf.get();
    if (gguf)
        require(!o.disk && o.pp == 1 && !o.vision && o.engram != Engram::Cuda,
                "GGUF does not support PP, disk experts, GPU Engram or vision");
    require(o.draftModel.empty() || (gguf && o.dfly), "--draft-model requires GGUF and --dfly 1..7");
    if (o.dfly && gguf)
        gguf->loadDraft(o.draftModel.empty() ? gguf->manifest.findDraft(dir) : Path(o.draftModel));
    else if (o.dfly) {
        require(text(field(cfg, "dfly_mtp_fusion")) == "fuse012" &&
                    integer(field(cfg, "dfly_mask_token_id")) == 120009 &&
                    integer(field(cfg, "dfly_num_hidden_layers")) == 5 &&
                    integer(field(cfg, "dfly_logit_correction_rank")) == 128 &&
                    field(cfg, "dfly_attn_causal").IsTrue() && field(cfg, "dfly_sample_from_anchor").IsTrue(),
                "Expected DFly2.1 causal fuse012");
        auto ids = array(field(cfg, "dfly_target_kv_layers"));
        require(ids.Size() == 5, "Expected 5 DFly2.1 KV providers");
        for (int i = 0; i < 5; ++i)
            require(integer(ids[i]) == 25 + 4 * i, "DFly2.1 provider mismatch");
    }
    model.format = gguf ? Format::GGUF : nv ? Format::NVFP4 : quant ? Format::Int4 : Format::BF16;
    mem->workers = std::min(o.threads, o.loadThreads);
    Transfers transfers(mem->workers);
    auto allocateDevice = [&](size_t bytes) {
        mem->gpu.push_back(nullptr);
        GPU(cudaMalloc(&mem->gpu.back(), bytes));
        stats.deviceBytes += bytes;
        return static_cast<Byte *>(mem->gpu.back());
    };
    auto device = [&](const Tensor &t, size_t offset = 0, size_t bytes = 0) -> const void * {
        if (!bytes)
            bytes = t.bytes - offset;
        auto dst = allocateDevice(bytes);
        transfers.device(dst, t, offset, bytes);
        return dst;
    };
    auto host = [&](const Tensor &t, size_t offset, bool mapping, size_t tileBytes = 0) -> const Byte * {
        if (mapping) {
            t.file->retain = true;
            return t.data + offset;
        }
        size_t bytes = t.bytes - offset;
        auto &b = mem->host.emplace_back(std::make_unique<HostArena>(bytes));
        transfers.host(b->base, t, offset, o.threads, tileBytes);
        return b->base;
    };
    auto diskTable = [&](const Tensor &t, int &fd, size_t &offset) {
        mem->openFiles.emplace_back(-1);
        fd = mem->openFiles.back() = t.file->reopen();
        offset = t.data - t.file->data;
        posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    };
    auto bf = [&](const string &k, int n) { return static_cast<const B *>(device(files.get(k, "BF16", {n}))); };
    auto fp = [&](const string &k, int n, int w = 0) {
        std::vector<int> shape = {n};
        if (w)
            shape.push_back(w);
        return static_cast<const float *>(device(files.get(k, "F32", shape)));
    };
    const int parts = model.format == Format::Int4 && tensorParallel(o) ? o.tp : 1;
    // Account for rank scratch and sliding rings before computing the
    // automatic expert budget. The callback also checks duplex transfers.
    const auto layout = prepareRanks ? prepareRanks(parts > 1) : RankLayout{};
    const bool streamExperts = layout.streamExperts;
    auto upload = [&](int rank, const Tensor &t) -> const void * {
        if (rank <= 0)
            return device(t);
        auto &dst = mem->remote.emplace_back(rank, nullptr).second;
        GPU(cudaSetDevice(rank));
        auto rc = cudaMalloc(&dst, t.bytes);
        if (rc == cudaSuccess)
            rc = cudaMemcpy(dst, t.data, t.bytes, cudaMemcpyHostToDevice);
        GPU(cudaSetDevice(0));
        GPU(rc);
        stats.deviceBytes += t.bytes;
        return dst;
    };
    // Only projections with a compact-aware GEMV and a bounded GEMM
    // scratch path may opt in. Embeddings and absorbed MLA use direct
    // weight pointers. Draft sizes stay independent of the cache split.
    auto linear = [&](const string &key, int n, int k, bool allowFP8 = false, bool compact = false,
                      int rank = -1, int owner = -1) {
        const string w = key + ".weight";
        const bool f8 = files.tensors.count(w + "_scale");
        require(!f8 || allowFP8, "Unsupported FP8 projection " + key);
        const int rows = n;
        if (rank >= 0) {
            require(n % (parts * 8) == 0, "Misaligned TP projection " + key);
            n /= parts;
        }
        auto slice = [&](Tensor t) {
            if (rank >= 0) {
                t.bytes /= parts;
                t.data += rank * t.bytes;
            }
            return t;
        };
        auto t = slice(files.get(w, f8 ? "F8_E4M3" : "BF16", {rows, k}));
        if (owner < 0)
            owner = rank;
        if (quant && compact && !f8 && k % 256 == 0) {
            DenseEncoder pack(t.bytes);
            transfers.encode(pack, t);
            if (pack.size() < t.bytes) {
                Tensor blob{pack.data(), "U8", {}, pack.size()};
                return pack.view(upload(owner, blob), n, k);
            }
        }
        MatrixView out{upload(owner, t), nullptr, n, k};
        if (f8) {
            require(n % 128 == 0 && k % 128 == 0, "Non-block FP8 " + key);
            auto scales = slice(files.get(w + "_scale", "BF16", {rows / 128, k / 128}));
            out.scale = static_cast<const B *>(upload(owner, scales));
            for (size_t i = 0; i < scales.bytes; i += sizeof(B)) {
                B bits;
                std::memcpy(&bits, scales.data + i, sizeof(bits));
                projectionScalesFit &= bits >= 0x0080 && bits < 0x4380;
            }
        }
        return out;
    };
    // Each sliding attention owner consumes only its own heads. Split
    // the input columns of O and the corresponding FP8 scale columns at
    // load time. No second layout or all-gather is needed for decode.
    auto splitOutput = [&](Layer &l, const string &key) {
        constexpr int cols = 64 * 256;
        bool fp8 = files.tensors.count(key + "_scale");
        auto scatter = [&](const Tensor &t, int rows, bool scales) {
            size_t pitch = t.bytes / rows, stripe = pitch / parts;
            std::vector<Byte> panel(rows * stripe);
            for (int r = 0; r < parts; ++r) {
                for (int i = 0; i < rows; ++i)
                    std::memcpy(panel.data() + i * stripe, t.data + i * pitch + r * stripe, stripe);
                auto ptr = upload(r, {panel.data(), t.type, {}, panel.size()});
                auto &out = l.tensors[r].out;
                if (scales)
                    out.scale = static_cast<const B *>(ptr);
                else
                    out = {ptr, nullptr, Hidden, cols / parts};
            }
        };
        scatter(files.get(key, fp8 ? "F8_E4M3" : "BF16", {Hidden, cols}), Hidden, false);
        if (fp8)
            scatter(files.get(key + "_scale", "BF16", {Hidden / 128, cols / 128}), Hidden / 128, true);
        return l.tensors.front().out;
    };
    auto hc = [&](string p, string gamma, string after, bool last = false) {
        return HC{fp(p + "fn", last ? 4 : 8, 4 * Hidden), fp(p + "base", last ? 4 : 8),
                  fp(p + "scale", last ? 1 : 2), bf(gamma, Hidden), last ? nullptr : bf(after, Hidden)};
    };
    if (first == 0) {
        // Free 708 MiB on the coordinator. Only one 6 KiB row per input
        // token is read over P2P, including by the shared draft embedding.
        int owner = 0;
        for (int r = parts - 1; r > 0; --r)
            if (tryPeerAccess(0, r)) {
                owner = r;
                break;
            }
        auto &embedding = files.get("model.embed_tokens.weight", "BF16", {Vocab, Hidden});
        model.embed = {upload(owner, embedding), nullptr, Vocab, Hidden};
    }
    if (end == Layers) {
        if (parts > 1) {
            for (int r = 0; r < parts; ++r)
                model.vocab.push_back(linear("lm_head", Vocab, Hidden, false, true, r));
            model.head = model.vocab.front();
        } else
            model.head = linear("lm_head", Vocab, Hidden, false, true);
        model.final = hc("model.hc_head.hc_head_", "model.norm.weight", "", true);
    }
    for (int i = first; i < end; ++i) {
        auto &l = model.layers[i];
        const string p = "model.layers." + to_string(i) + ".", a = p + "self_attn.", m = p + "mlp.";
        int heads = sparse(i) ? 32 : 64;
        require(text(layers[i]) == (sparse(i) ? "deepseek_sparse_attention" : "sliding_attention"),
                "Wrong attention layout");
        l.attn = hc(p + "hc_attn_layer.hc_pre.hc_", p + "input_layernorm.weight", a + "post_proj_norm.weight");
        l.mlp = hc(p + "hc_mlp_layer.hc_pre.hc_", p + "post_attention_layernorm.weight",
                   m + (i ? "combine_output_norm.weight" : "post_fc2_norm.weight"));
        l.a.qa = linear(a + "q_a_proj", 1024, Hidden, false, true);
        l.a.kva = linear(a + "kv_a_proj_with_mqa", 576, Hidden, false, true);
        if (parts > 1)
            l.tensors.resize(parts);
        auto project = [&](MatrixView TensorShard::*field, const string &key, int n, int k,
                           bool fp8 = false, bool pack = true) {
            if (l.tensors.empty())
                return linear(key, n, k, fp8, pack);
            for (int r = 0; r < parts; ++r)
                l.tensors[r].*field = linear(key, n, k, fp8, pack, r);
            return l.tensors.front().*field;
        };
        bool near = heads == 32 && layout.pairs && o.fastPrefill && o.mla != Mla::Off &&
                    (!i || (files.tensors.count(a + "linear_gate.weight_scale") &&
                            files.tensors.count(a + "q_b_proj.weight_scale") &&
                            files.tensors.count(a + "o_proj.weight_scale")));
        if (!near)
            l.a.qb = project(&TensorShard::qb, a + "q_b_proj", heads * 256, 1024, true, false);
        if (parts == 1 || heads == 64 || o.mla == Mla::Off || !layout.relay)
            l.a.kvb = project(&TensorShard::kvb, a + "kv_b_proj", heads * 448, 512, false, heads == 64);
        if (!near)
            l.a.gate = project(&TensorShard::gate, a + "linear_gate", heads * 256, Hidden, true, false);
        if (heads == 64 && layout.pairs && o.fastPrefill)
            l.a.out = splitOutput(l, a + "o_proj.weight");
        else if (!near)
            l.a.out = project(&TensorShard::out, a + "o_proj", Hidden, heads * 256, true, false);
        require(bool(l.a.qb.scale) == bool(l.a.gate.scale), "Mismatched Q/gate formats");
        l.a.qnorm = bf(a + "q_a_layernorm.weight", 1024);
        l.a.knorm = bf(a + "kv_a_layernorm.weight", 512);
        l.a.sink = fp(a + "learnable_sink_param", heads);
        if (sparse(i) && o.context > 2048) {
            auto u = a + "compressed_indexer.";
            l.a.index = {linear(u + "query_projection", 2048, 1024),
                         linear(u + "token_key_projection", 128, Hidden),
                         linear(u + "head_weight_projection", 16, Hidden),
                         bf(u + "token_key_norm.weight", 128),
                         fp(u + "intra_group_ape", 4, 128),
                         fp(u + "key_gate_projection.weight", 128, 128),
                         fp(u + "key_value_projection.weight", 128, 128),
                         fp(u + "key_norm.weight", 128)};
        }
        const string dense = i ? m + "shared_experts." : m;
        int width = i ? Width : 13824;
        if ((gguf || nv) && i) {
            // Keep the two views for decode. Prefill consumes the same allocation
            // as a single concatenated [gate, up] matrix.
            size_t bytes = size_t(width) * Hidden * sizeof(B);
            auto ptr = allocateDevice(2 * bytes);
            auto copy = [&](const char *name, Byte *dst) {
                auto &t = files.get(dense + name + ".weight", "BF16", {width, Hidden});
                transfers.device(dst, t, 0, bytes);
                return MatrixView{dst, nullptr, width, Hidden};
            };
            l.gate = copy("gate_proj", ptr);
            l.up = copy("up_proj", ptr + bytes);
        } else if (parts == 1 || !i) {
            if (parts == 4 && !i && layout.pairs && o.fastPrefill) {
                // Align each shard to 256 columns for 12-bit down-projection packing.
                // Give the remote pair smaller shards to limit its memory use.
                static constexpr int cols[4] = {3584, 3584, 3328, 3328};
                auto splitRows = [&](MatrixView TensorShard::*field, const string &name) {
                    auto t = files.get(dense + name + ".weight", "BF16", {width, Hidden});
                    size_t off = 0;
                    for (int r = 0; r < 4; ++r) {
                        size_t bytes = size_t(cols[r]) * Hidden * sizeof(B);
                        Tensor sub{t.data + off, t.type, {cols[r], Hidden}, bytes, t.file};
                        off += bytes;
                        DenseEncoder pack(bytes);
                        transfers.encode(pack, sub);
                        if (pack.size() < bytes) {
                            Tensor blob{pack.data(), "U8", {}, pack.size()};
                            l.tensors[r].*field = pack.view(upload(r, blob), cols[r], Hidden);
                        } else
                            l.tensors[r].*field = {upload(r, sub), nullptr, cols[r], Hidden};
                    }
                    return l.tensors.front().*field;
                };
                l.gate = splitRows(&TensorShard::gateProj, "gate_proj");
                l.up = splitRows(&TensorShard::upProj, "up_proj");
            } else {
                l.gate = project(&TensorShard::gateProj, dense + "gate_proj", width, Hidden);
                l.up = project(&TensorShard::upProj, dense + "up_proj", width, Hidden);
            }
        }
        if (parts == 1 || !i) {
            if (parts == 4 && !i && layout.pairs && o.fastPrefill) {
                static constexpr int cols[4] = {3584, 3584, 3328, 3328};
                auto t = files.get(dense + "down_proj.weight", "BF16", {Hidden, width});
                size_t pitch = t.bytes / Hidden, colOff = 0;
                for (int r = 0; r < 4; ++r) {
                    size_t stripe = size_t(cols[r]) * sizeof(B);
                    std::vector<Byte> panel(Hidden * stripe);
                    for (int row = 0; row < Hidden; ++row)
                        std::memcpy(panel.data() + row * stripe, t.data + row * pitch + colOff, stripe);
                    colOff += stripe;
                    Tensor sub{panel.data(), t.type, {Hidden, cols[r]}, panel.size()};
                    DenseEncoder pack(panel.size());
                    pack.append(panel.data(), 0, panel.size());
                    if (pack.size() < panel.size()) {
                        Tensor blob{pack.data(), "U8", {}, pack.size()};
                        l.tensors[r].downProj = pack.view(upload(r, blob), Hidden, cols[r]);
                    } else
                        l.tensors[r].downProj = {upload(r, sub), nullptr, Hidden, cols[r]};
                }
                l.down = l.tensors.front().downProj;
                l.localDown = true;
            } else
                l.down = project(&TensorShard::downProj, dense + "down_proj", Hidden, width);
        }
        if (i) {
            l.router = linear(m + "gate", Experts, Hidden, false, true);
            l.bias = fp(m + "gate.e_score_correction_bias", Experts);
            l.in = linear(m + "routed_expert_down_proj", Width, Hidden, false, true);
            if (parts == 1)
                l.out = linear(m + "routed_expert_up_proj", Hidden, Width, false, true);
        }
        if (memoryLayer(i)) {
            auto &e = l.mem;
            string b = p + "engram_layer.";
            const auto &orders = field(field(c, "engram_layer_head_vocab_sizes"), to_string(i + 1).c_str());
            auto sizes = array(orders);
            require(sizes.Size() == 2, "Bad ngram orders");
            int total = 0;
            for (int h = 0; h < 16; ++h) {
                auto group = array(sizes[h / 8]);
                require(group.Size() == 8, "Bad ngram group");
                int size = integer(group[h % 8]);
                require(size > 0 && size < 11000000, "Bad ngram modulus");
                e.offset[h] = total;
                e.sizes[h] = size;
                total += size;
                e.norm[h] = bf(b + "lookup_per_head_norms." + to_string(h) + ".weight", 96);
            }
            for (int j = 0; j < 5; ++j) {
                string name = b + (j == 4 ? "value_proj" : "key_projs." + to_string(j));
                e.proj[j] = linear(name, Hidden, Width, false, true);
                e.bias[j] = bf(name + ".bias", Hidden);
                if (j < 4) {
                    e.branch[j] = bf(b + "unified_per_hc_scales." + to_string(j), Hidden);
                    e.kn[j] = bf(b + "norm_key." + to_string(j) + ".weight", Hidden);
                    e.qn[j] = bf(b + "norm_query." + to_string(j) + ".weight", Hidden);
                }
            }
            e.gamma = bf(b + "unified_pre_gamma", Hidden);
            if (gguf) {
                gguf->memory(e, total, o.engram, host, diskTable);
                stats.tableBytes += size_t(total) * (e.rowBytes + (e.rowScale || e.scaleFd >= 0 ? 2 : 0));
                continue;
            }
            e.lookup =
                reinterpret_cast<const int *>(host(files.get(b + "lookup_table", "I32", {120818}), 0, false));
            auto &table = files.get(b + "multi_head_embedding.embedding.weight", "BF16", {total, 96});
            e.mode = o.engram;
            if (o.engram == Engram::Cuda)
                e.embedding = static_cast<const B *>(device(table));
            else if (o.engram == Engram::Disk)
                diskTable(table, e.fd, e.fileOffset);
            else
                e.embedding = reinterpret_cast<const B *>(host(table, 0, o.engram == Engram::Mmap));
            stats.tableBytes += table.bytes;
        }
    }
    if (o.vision && first == 0) {
        auto &v = model.vision;
        auto affine = [&](const string &name, int n, int k, std::vector<int> shape = {}) {
            if (shape.empty())
                shape = {n, k};
            auto w = device(files.get(name + ".weight", "BF16", shape));
            return Affine{{w, nullptr, n, k}, bf(name + ".bias", n)};
        };
        v.patches = affine("vit.embeddings.patch_embedding", 1152, 768, {1152, 3, 16, 16});
        v.pos = static_cast<const B *>(
            device(files.get("vit.embeddings.position_embedding.weight", "BF16", {16385, 1152})));
        for (int i = 0; i < 27; i++) {
            string p = "vit.layers." + to_string(i) + ".";
            auto &l = v.layers[i];
            l.pre = bf(p + "input_layernorm.weight", 1152);
            l.preBias = bf(p + "input_layernorm.bias", 1152);
            l.post = bf(p + "post_attention_layernorm.weight", 1152);
            l.postBias = bf(p + "post_attention_layernorm.bias", 1152);
            l.q = affine(p + "self_attn.q_proj", 1152, 1152);
            l.k = affine(p + "self_attn.k_proj", 1152, 1152);
            l.v = affine(p + "self_attn.v_proj", 1152, 1152);
            l.o = affine(p + "self_attn.o_proj", 1152, 1152);
            l.up = affine(p + "mlp.dense_h_to_4h", 4304, 1152);
            l.down = affine(p + "mlp.dense_4h_to_h", 1152, 4304);
        }
        v.norm = bf("vit.perceive.norm.weight", 1152);
        v.newline = bf("vit.perceive.image_newline", Hidden);
        v.merge = affine("vit.perceive.proj.0", 4608, 4608, {4608, 1152, 2, 2});
        v.project = affine("vit.perceive.proj.2", Hidden, 4608, {Hidden, 4608, 1, 1});
    }
    size_t targetBytes = stats.deviceBytes;
    if (o.dfly) {
        auto &d = model.draft;
        const string root = "model.dfly_layers.", fus = root + "mtp_fusion.", lc = root + "logit_correction.";
        for (int i = 0; i < 5; ++i) {
            auto &l = d.layers[i];
            string p = root + to_string(i) + ".", a = p + "self_attn.";
            l.input = bf(p + "input_layernorm.weight", Hidden);
            l.post = bf(p + "post_attention_layernorm.weight", Hidden);
            l.after = bf(a + "post_proj_norm.weight", Hidden);
            l.a.qa = linear(a + "q_a_proj", 1024, Hidden);
            l.a.kva = linear(a + "kv_a_proj_with_mqa", 576, Hidden);
            l.a.qb = linear(a + "q_b_proj", 8192, 1024, true);
            l.a.kvb = linear(a + "kv_b_proj", 14336, 512);
            l.a.gate = linear(a + "linear_gate", 8192, Hidden, true);
            l.a.out = linear(a + "o_proj", Hidden, 8192, true);
            require(bool(l.a.qb.scale) == bool(l.a.gate.scale), "Mismatched Q/gate formats");
            l.a.qnorm = bf(a + "q_a_layernorm.weight", 1024);
            l.a.knorm = bf(a + "kv_a_layernorm.weight", 512);
            if (gguf)
                l.a.sink = fp(a + "learnable_sink_param", 32);
            else {
                auto &t = files.get(a + "learnable_sink_param", "BF16", {32});
                float sinks[32];
                for (int j = 0; j < 32; ++j) {
                    uint32_t u = uint32_t(reinterpret_cast<const B *>(t.data)[j]) << 16;
                    std::memcpy(&sinks[j], &u, sizeof(float));
                }
                Tensor temp{reinterpret_cast<const Byte *>(sinks), "F32", {32}, sizeof(sinks)};
                l.a.sink = static_cast<const float *>(device(temp));
            }
            l.gate = linear(p + "mlp.gate_proj", 9216, Hidden, true);
            l.up = linear(p + "mlp.up_proj", 9216, Hidden, true);
            l.down = linear(p + "mlp.down_proj", Hidden, 9216, true);
            require(bool(l.gate.scale) == bool(l.up.scale), "Mismatched draft gate/up formats");
        }
        d.embedNorm = bf(fus + "enorm.weight", Hidden);
        d.targetNorm = bf(fus + "hnorm.weight", Hidden);
        d.fuse = linear(fus + "eh_proj", Hidden, 2 * Hidden);
        for (int j = 0; j < 3; ++j)
            d.gates[j] = bf(fus + "gate" + (j ? to_string(j) : ""), Hidden);
        d.finalNorm = bf(root + "final_norm.weight", Hidden);
        d.head = files.tensors.count(root + "lm_head.weight") ? linear(root + "lm_head", Vocab, Hidden, true)
                                                              : model.head;
        d.hiddenNorm = bf(lc + "hidden_norm.weight", Hidden);
        d.prevNorm = bf(lc + "embed_norm.weight", Hidden);
        d.slot = bf(lc + "slot_scale", 7);
        d.packed = quant;
        auto correct = [&](string name, int n, int k) {
            if (!quant)
                return linear(lc + name, n, k);
            auto base = lc + name + ".weight";
            return MatrixView{device(files.get(base + "_packed", "I32", {n, k / 8})),
                              static_cast<const B *>(device(files.get(base + "_scale", "BF16", {n, k / 128}))),
                              n, k};
        };
        d.gate = correct("gate_proj", Hidden, 2 * Hidden);
        d.up = correct("up_proj", Hidden, 2 * Hidden);
        d.down = correct("down_proj", 128, Hidden);
        d.out = correct("out_proj", Vocab, 128);
        d.confidence =
            static_cast<const B *>(device(files.get(root + "confidence_head.proj.weight", "BF16", {1, 3200})));
        d.bias = bf(root + "confidence_head.proj.bias", 1);
    }
    size_t draftBytes = stats.deviceBytes - targetBytes;
    size_t free = 0, total = 0;
    constexpr size_t GiB = 1ul << 30;
    // Decide after the attention, embedding and draft allocations. Preserve
    // explicit per-rank expert limits and leave room for graph capture.
    if (parts > 1) {
        bool paired = parts == 4 && layout.relay && o.fastPrefill && !o.spread && !o.exchange && !o.gpu;
        int begin = std::max(1, first);
        size_t latentBytes = 0, pairBytes = 0;
        for (int i = first; i < end; ++i) {
            if (!model.layers[i].a.kvb.n)
                latentBytes += 32 * 448 * 512 * sizeof(B);
            if (!model.layers[i].a.qb.n) {
                size_t elems = 32ul * 256 * (1024 + 2 * Hidden);
                if (!i)
                    pairBytes += (elems * 3 / 2 + (16ul << 20)) / 2; // Layer 0 BF16 12-bit packed (~42 MiB/GPU)
                else
                    pairBytes += (elems + elems / (128 * 128) * sizeof(B)) / 2;
            }
        }
        for (int r = 0; paired && r < 2; ++r) {
            GPU(cudaSetDevice(r));
            if (r)
                paired = tryPeerAccess(1, 0);
            size_t avail = 0;
            GPU(cudaMemGetInfo(&avail, &total));
            GPU(cudaSetDevice(0));
            double limit = o.deviceCache.empty() ? o.cache : o.deviceCache[r];
            size_t reserved = limit < 0 ? GiB : size_t(limit * GiB);
            if (!r && limit >= 0)
                reserved -= std::min(reserved, draftBytes);
            size_t panels = size_t(end - begin) * Width * Hidden * sizeof(B) * (r ? 3 : 1);
            paired &= avail >= panels + (r ? 0 : latentBytes) + pairBytes + reserved + (128u << 20);
        }
        for (int i = first; i < end; ++i) {
            auto &l = model.layers[i];
            if (!l.a.kvb.n) {
                string name = "model.layers." + to_string(i) + ".self_attn.kv_b_proj";
                for (int r = 0; r < parts; ++r)
                    l.tensors[r].kvb = linear(name, 32 * 448, 512, false, false, r, paired ? 0 : r);
                l.a.kvb = l.tensors.front().kvb;
                l.nearKvb = paired;
            }
            if (!l.a.qb.n) {
                auto name = "model.layers." + to_string(i) + ".self_attn.";
                bool pack0 = !i;
                for (int r = 0; r < parts; ++r) {
                    int owner = paired ? r % 2 : r;
                    auto &w = l.tensors[r];
                    w.qb = linear(name + "q_b_proj", 8192, 1024, true, pack0, r, owner);
                    w.gate = linear(name + "linear_gate", 8192, Hidden, true, pack0, r, owner);
                    w.out = linear(name + "o_proj", Hidden, 8192, true, pack0, r, owner);
                }
                l.a.qb = l.tensors[0].qb;
                l.a.gate = l.tensors[0].gate;
                l.a.out = l.tensors[0].out;
                l.nearMla = paired;
            }
            if (!i)
                continue;
            l.pairedFFN = paired;
            string m = "model.layers." + to_string(i) + ".mlp.", dense = m + "shared_experts.";
            if (paired) {
                // Keep shared FFN and routed up-projection as single contiguous
                // matrices on their owning near-pair rank instead of 3-4 stripes.
                l.gate = linear(dense + "gate_proj", Width, Hidden, false, false, -1, 1);
                l.up = linear(dense + "up_proj", Width, Hidden, false, false, -1, 1);
                l.down = linear(dense + "down_proj", Hidden, Width, false, true, -1, 1);
                l.out = linear(m + "routed_expert_up_proj", Hidden, Width, false, true, -1, 0);
            } else {
                // Rank one also owns rank zero's gate/up panels in striped mode.
                auto distribute = [&](MatrixView TensorShard::*field, const string &name) {
                    auto t = files.get(dense + name + ".weight", "BF16", {Width, Hidden});
                    size_t stripe = t.bytes / parts;
                    for (int r = 1; r < parts; ++r) {
                        int count = r == 1 ? 2 : 1;
                        t.bytes = stripe * count;
                        auto ptr = upload(r, t);
                        l.tensors[r].*field = {ptr, nullptr, count * (Width / parts), Hidden};
                        t.data += t.bytes;
                    }
                };
                distribute(&TensorShard::gateProj, "gate_proj");
                distribute(&TensorShard::upProj, "up_proj");
                for (int r = 0; r < parts; ++r) {
                    auto &w = l.tensors[r];
                    w.downProj = linear(dense + "down_proj", Hidden, Width, false, true, r, r);
                    w.routed = linear(m + "routed_expert_up_proj", Hidden, Width, false, true, r, r);
                }
                l.down = l.tensors.front().downProj;
                l.out = l.tensors.front().routed;
            }
        }
        targetBytes = stats.deviceBytes - draftBytes;
        if (paired)
            fprintf(stderr, "TP shared FFN on rank 1, routed output on rank 0\n");
    }
    GPU(cudaMemGetInfo(&free, &total));
    const size_t fixedStride = gguf ? 0 : expertBytes(model.format);
    if (gguf) {
        std::vector<uint32_t>().swap(gguf->temp);
        // The dense projections are resident. Release their file pages
        // before allocating the cold expert partition. Engram is read on demand.
        for (auto &[_, m] : files.files)
            madvise(const_cast<Byte *>(m.data), m.bytes, MADV_DONTNEED);
    }
    auto allowance = [&](double limit, size_t avail, size_t draft) {
        if (limit < 0)
            return avail > GiB ? avail - GiB : size_t(0);
        size_t proposed = size_t(limit * GiB);
        require(proposed >= draft, "Expert cache budget cannot cover DFly weights");
        return proposed - draft;
    };
    size_t budget = allowance(o.cache, free, draftBytes);
    PlacementPlan plan{o.tp, o.ep > 1, fixedStride};
    // GGUF may mix expert types across layers. Budget their actual sizes.
    auto expertBudget = [&](int stop) {
        size_t bytes = 0;
        for (int i = std::max(1, first); i < stop; ++i)
            bytes += (gguf ? gguf->stride(i) : fixedStride) * Experts;
        return bytes;
    };
    size_t allExperts = expertBudget(end);
    const bool streaming = streamExperts && model.format == Format::Int4 &&
                           hy::host::select(HostIsa::AVX512BF16).isa == HostIsa::AVX2;
    const bool livePair = streaming && o.ep == 2 && o.adaptiveExchange && o.cache < 0 &&
                          o.deviceCache.empty() && !o.gpu && !o.deviceMB;
    if (o.gpu)
        budget = allExperts;
    if (o.tp > 1) {
        budget = 0;
        for (int rank = 0; rank < o.tp; ++rank) {
            GPU(cudaSetDevice(rank));
            size_t avail = 0;
            GPU(cudaMemGetInfo(&avail, &total));
            double request = o.deviceCache.empty() ? o.cache : o.deviceCache[rank];
            size_t bytes = allowance(request, avail, rank ? 0 : draftBytes);
            if (o.gpu)
                bytes = allExperts / o.tp;
            if (std::min(bytes, allExperts) > avail)
                fprintf(stderr, "RANK %d avail=%.4f GiB need=%.4f GiB\n", rank, double(avail) / GiB,
                        double(std::min(bytes, allExperts)) / GiB);
            require(std::min(bytes, allExperts) <= avail, "Expert budget exceeds rank memory");
            plan.free[rank] = std::min(bytes, allExperts);
            budget += plan.free[rank];
        }
        GPU(cudaSetDevice(0));
        if (livePair) {
            // allowance() already held back 1 GiB per rank for CUDA graphs,
            // allocation rounding and runtime headroom. Charge the prefetch
            // windows separately before spreading experts over the layers.
            auto reserve = Int4Window::reserve(std::min(o.context, o.chunk), budget);
            for (int r = 0; r < 2; ++r) {
                size_t bytes = std::min(plan.free[r], reserve[r]);
                plan.free[r] -= bytes;
                budget -= bytes;
            }
        }
    }
    int firstExpert = std::max(1, first);
    int lastDense = Layers - o.layers;
    require(budget >= expertBudget(std::min(end, lastDense)), "Expert budget cannot hold GPU-only layers");
    const bool spread = o.spread || o.exchange;
    auto allocateRank = [&](int r, size_t bytes) {
        GPU(cudaSetDevice(r));
        auto &buf = mem->remote.emplace_back(r, nullptr).second;
        auto rc = cudaMalloc(&buf, bytes);
        GPU(cudaSetDevice(0));
        GPU(rc);
        return static_cast<Byte *>(buf);
    };
    Transfers::Destinations next{};
    if (parts > 1 && layout.relay && !spread && o.fastPrefill) {
        // Keep both projections on the owner. On twoPairs topologies also
        // place the partially resident tail layer as whole local experts so
        // prefill avoids TP W1/W2 PCIe gather and can stream cold experts on all 4 GPUs.
        PlacementPlan local = plan;
        if (layout.pairs && model.format == Format::Int4) {
            local.ep = true;
            for (int i = firstExpert; i < end; ++i) {
                auto &layer = model.layers[i];
                int got = local.split(Experts, layer.ranks);
                if (!got)
                    break;
                layer.localExperts = true;
            }
        } else {
            int whole = local.reserveStripes(end - firstExpert);
            for (int i = firstExpert; i < firstExpert + whole; ++i) {
                auto &layer = model.layers[i];
                require(local.split(Experts, layer.ranks) == Experts, "Incomplete local expert layer");
                layer.localExperts = true;
            }
        }
        for (int r = 0; r < o.tp; ++r) {
            plan.free[r] -= local.used[r];
            plan.used[r] += local.used[r];
            if (local.used[r])
                next[r] = allocateRank(r, local.used[r]);
        }
    }
    require(o.tp > 1 || std::min(budget, allExperts) <= free, "Expert budget exceeds free VRAM");
    const bool stream = streaming && budget < allExperts;
    size_t pinLimit = stream ? expertPinBudget(livePair) : 0;
    coldPinned = !stream && layout.pairs && !o.disk && o.fastPrefill && model.format == Format::Int4 &&
                 budget < allExperts && allExperts - budget <= (2ull << 30);
    // Plan before allocation. Spread by expert count, since GGUF block
    // sizes can vary by layer.
    size_t remaining = allExperts / Experts;
    for (int i = firstExpert; i < end; i++) {
        Layer &layer = model.layers[i];
        const size_t stride = gguf ? gguf->stride(i) : fixedStride;
        int keep = std::min<size_t>(Experts, budget / ((spread && i >= lastDense) ? remaining : stride));
        remaining -= stride;
        if (o.tp > 1) {
            plan.stride = stride;
            if (layer.localExperts) {
                keep = 0;
                for (const auto &s : layer.ranks)
                    keep = std::max(keep, s.part.end);
            } else
                keep = plan.split(keep, layer.ranks);
        }
        require(keep == Experts || (!o.gpu && i >= lastDense),
                "Not enough aligned slices to hold GPU-only layers");
        budget -= stride * keep;
        layer.resident = keep;
    }
    // A single allocation per rank leaves more room for the INT4 prefetch
    // window than rounding each layer and weight plane independently.
    const bool packed = stream && spread && o.tp > 1;
    if (packed)
        for (int r = 0; r < o.tp; ++r)
            if (plan.used[r])
                next[r] = allocateRank(r, plan.used[r]);
    for (int i = firstExpert; i < end; i++) {
        Layer &layer = model.layers[i];
        const size_t stride = gguf ? gguf->stride(i) : fixedStride;
        int keep = layer.resident;
        // Only whole layers may use DMA. Leave the tail on the existing
        // host staging path instead of locking nearly all physical RAM.
        size_t coldBytes = (Experts - keep) * stride;
        if (coldBytes && coldBytes <= pinLimit) {
            layer.directCold = true;
            pinLimit -= coldBytes;
        }
        if (o.exchange && keep > 0 && keep < Experts) {
            mem->limit = o.exchange;
            auto &hot = mem->hot[i];
            hot = std::make_unique<HotSet>(i, keep);
            mem->transit.resize(std::max(mem->transit.size(), stride));
            Tensor map{
                reinterpret_cast<const Byte *>(hot->physical.data()), "I32", {Experts}, Experts * sizeof(int)};
            Tensor counts{
                reinterpret_cast<const Byte *>(hot->counts.data()), "I32", {Experts}, Experts * sizeof(int)};
            layer.map = static_cast<const int *>(device(map));
            layer.counts = static_cast<int *>(const_cast<void *>(device(counts)));
        }
        auto prefix = "model.layers." + to_string(i) + ".mlp.experts.";
        auto allocateShards = [&](int planes, size_t rowBytes, bool scale = false) {
            Transfers::Destinations destinations{};
            for (int r = 0; r < o.tp; ++r) {
                auto &shard = layer.ranks[r];
                auto &w = shard.weights;
                auto p = shard.part;
                if (p.begin == p.end)
                    continue;
                size_t bytes = rowBytes * p.width * planes * (p.end - p.begin);
                bool pooled = layer.localExperts || packed;
                void *buf = pooled ? next[r] : allocateRank(r, bytes);
                if (pooled)
                    next[r] += bytes;
                destinations[r] = static_cast<Byte *>(buf);
                if (scale)
                    (planes == 1 ? w.downScale : w.guScale) = static_cast<const B *>(buf);
                else
                    (planes == 1 ? w.down : w.gu) = buf;
                stats.deviceBytes += bytes;
            }
            return destinations;
        };
        auto loadExpert = [&](string suffix, int n, bool scale = false) -> const void * {
            int k = scale ? Groups : quant ? Width / 8 : Width;
            auto &t = files.get(prefix + suffix +
                                    (scale   ? "_scale"
                                     : quant ? "_packed"
                                             : ""),
                                scale || !quant ? "BF16" : "I32", {Experts, n, k});
            size_t bytes = keep * t.bytes / Experts;
            if (keep < Experts) {
                const void *cold =
                    host(t, bytes, o.disk, scale ? 0 : HostTile * (quant ? Width / 2 : Width * 2));
                if ((layer.directCold || coldPinned) && !mem->host.back()->pin()) {
                    // Undo partial registrations before publishing any views.
                    mem->unpin();
                    for (auto &l : model.layers)
                        l.directCold = false;
                    pinLimit = 0;
                    coldPinned = false;
                }
                if (n == Width) {
                    if (scale)
                        layer.cold.downScale = static_cast<const B *>(cold);
                    else
                        layer.cold.down = cold;
                } else {
                    if (scale)
                        layer.cold.guScale = static_cast<const B *>(cold);
                    else
                        layer.cold.gu = cold;
                }
            }
            if (o.tp == 1)
                return keep ? device(t, 0, bytes) : nullptr;
            auto destinations = allocateShards(n / Width, t.bytes / (Experts * n), scale);
            transfers.shards(t, keep, n / Width, layer.ranks, destinations);
            return nullptr;
        };
        if (gguf || nv) {
            std::vector<NvScale> scales(nv && o.tp > 1 ? keep : 0);
            for (int planes : {2, 1}) {
                bool gu = planes == 2;
                auto base = "blk." + to_string(i) + ".ffn_";
                auto key = base + (gu ? "gate" : "down") + "_exps.weight";
                size_t bytes = gguf ? gguf->manifest.get(key).bytes / Experts : NvMatrix;
                size_t unit = planes * bytes;
                Transfers::Destinations dst{};
                if (o.tp > 1)
                    dst = allocateShards(planes, nv ? NvRowBytes : bytes / Width);
                else if (keep)
                    (gu ? layer.experts.gu : layer.experts.down) = dst[0] = allocateDevice(keep * unit);
                Byte *cpu = nullptr;
                if (keep < Experts) {
                    auto &buf = mem->host.emplace_back(std::make_unique<HostArena>((Experts - keep) * unit));
                    (gu ? layer.cold.gu : layer.cold.down) = cpu = buf->base;
                    if (nv)
                        transfers.placeNV(*buf, o.threads);
                }
                if (nv) {
                    transfers.nv(files, prefix, keep, planes, cpu, layer.ranks, dst, scales);
                    continue;
                }
                auto type = gu ? &Expert::guType : &Expert::downType;
                layer.cold.*type = layer.experts.*type = gguf->manifest.get(key).type;
                for (auto &shard : layer.ranks)
                    shard.weights.*type = layer.cold.*type;
                for (int j = 0; j < planes; ++j) {
                    auto &v = gguf->manifest.get(j ? base + "up_exps.weight" : key);
                    Tensor t{gguf->ptr(v), "GGUF", {}, v.bytes, &files.files.at(v.file)};
                    transfers.gguf(t, keep, planes, j, cpu, layer.ranks, dst);
                }
            }
            if (!scales.empty()) {
                auto *table = reinterpret_cast<NvScale *>(allocateDevice(keep * sizeof(NvScale)));
                GPU(cudaMemcpy(table, scales.data(), keep * sizeof(NvScale), cudaMemcpyHostToDevice));
                layer.experts.nv = table;
                for (auto &shard : layer.ranks)
                    shard.weights.nv = table + shard.part.begin;
            }
        } else {
            layer.experts.gu = loadExpert("gate_up_proj", 2 * Width);
            layer.experts.down = loadExpert("down_proj", Width);
            if (quant) {
                layer.experts.guScale = static_cast<const B *>(loadExpert("gate_up_proj", 2 * Width, true));
                layer.experts.downScale = static_cast<const B *>(loadExpert("down_proj", Width, true));
            }
        }
        stats.expertBytes += stride * keep;
        stats.hostBytes += (Experts - keep) * stride;
        stats.hostLayers += keep < Experts;
    }
    // Release checkpoint mappings immediately after their last transfer.
    transfers.finish();
    files.tensors.clear();
    for (auto it = files.files.begin(); it != files.files.end();) {
        if (it->second.retain) {
            if (o.ssdCache && o.engram != Engram::Mmap)
                madvise(const_cast<Byte *>(it->second.data), it->second.bytes, MADV_RANDOM);
            ++it;
        } else
            it = files.files.erase(it);
    }
    if (o.tp > 1)
        for (int r = 0; r < o.tp; ++r)
            fprintf(stderr, "RANK %d gpu_experts_GiB=%.3f\n", r, double(plan.used[r]) / GiB);
    if (draftBytes)
        fprintf(stderr, "DFLY bytes=%zu GiB=%.8f\n", draftBytes, double(draftBytes) / GiB);
    fprintf(stderr,
            "WEIGHTS layers=[%d,%d) format=%s dense_GiB=%.2f gpu_experts_GiB=%.2f host_experts_GiB=%.2f "
            "host_layers=%d engram=%s\n",
            first, end,
            gguf    ? "GGUF"
            : nv    ? "NVFP4"
            : quant ? "INT4"
                    : "BF16",
            double(targetBytes) / GiB, double(stats.expertBytes) / GiB, double(stats.hostBytes) / GiB,
            stats.hostLayers,
            o.engram == Engram::Cuda   ? "cuda"
            : o.engram == Engram::Disk ? "disk"
            : o.engram == Engram::Mmap ? "mmap"
                                       : "cpu");
}
namespace {

// TP holds one stripe of each plane per rank. EP holds all planes on
// the slot owner. CPU slots contain contiguous gate and up matrices.
void exchangeStripe(const Layer &l, const Expert &e, Partition p, int hot, int cold, Format format,
                    std::vector<Byte> &transit) {
    size_t bytes = format == Format::Int4 ? Matrix / 2 : Matrix * sizeof(B);
    auto swap = [&](const void *d, const void *c, size_t plane, int planes) {
        // A full NVFP4 matrix also has a 128-byte multiplier trailer.
        size_t stripe = plane * p.width / Width;
        auto gpu = static_cast<Byte *>(const_cast<void *>(d)) + stripe * planes * (hot - p.begin);
        auto cpu = static_cast<Byte *>(const_cast<void *>(c)) + plane * planes * cold + (plane / Width) * p.col;
        GPU(cudaMemcpy(transit.data(), gpu, stripe * planes, cudaMemcpyDeviceToHost));
        GPU(cudaMemcpy2D(gpu, stripe, cpu, plane, stripe, planes, cudaMemcpyHostToDevice));
        for (int j = 0; j < planes; ++j)
            std::memcpy(cpu + j * plane, transit.data() + j * stripe, stripe);
    };
    if (format == Format::GGUF) {
        auto layout = stageLayout(l.cold);
        swap(e.gu, l.cold.gu, layout.gu, 2);
        swap(e.down, l.cold.down, layout.down, 1);
        return;
    }
    if (format == Format::NVFP4) {
        if (!e.nv) {
            // Single-device and PP slots have the same padded layout as the CPU.
            swap(e.gu, l.cold.gu, NvMatrix, 2);
            swap(e.down, l.cold.down, NvMatrix, 1);
            return;
        }
        auto move = [&](const void *d, const void *c, int planes) {
            size_t stripe = p.width * NvRowBytes;
            auto gpu = static_cast<Byte *>(const_cast<void *>(d)) + stripe * planes * (hot - p.begin);
            auto cpu = static_cast<Byte *>(const_cast<void *>(c)) + NvMatrix * planes * cold;
            GPU(cudaMemcpy(transit.data(), gpu, stripe * planes, cudaMemcpyDeviceToHost));
            auto section = [&](size_t offset, size_t row) {
                auto src = cpu + Width * offset + p.col * row;
                GPU(cudaMemcpy2D(gpu + p.width * offset, stripe, src, NvMatrix, p.width * row, planes,
                                 cudaMemcpyHostToDevice));
                for (int j = 0; j < planes; ++j)
                    std::memcpy(src + j * NvMatrix, transit.data() + j * stripe + p.width * offset,
                                p.width * row);
            };
            section(0, Width / 2);
            section(Width / 2, Width / 16);
        };
        move(e.gu, l.cold.gu, 2);
        move(e.down, l.cold.down, 1);
        return;
    }
    swap(e.gu, l.cold.gu, bytes, 2);
    swap(e.down, l.cold.down, bytes, 1);
    if (format == Format::Int4) {
        constexpr size_t scale = Width * Groups * sizeof(B);
        swap(e.guScale, l.cold.guScale, scale, 2);
        swap(e.downScale, l.cold.downScale, scale, 1);
    }
}
} // namespace
int Store::exchangeWindow() const {
    // Start with a broader sample before charging for large swaps.
    // The verifier and ordinary decode share these exact boundaries.
    int window = decodePlan ? (mem->tracking ? Promotions::Band : ExchangePeriod / 2) : ExchangePeriod;
    return window - mem->period;
}
// Executed by the packing callback. This layer has already routed the
// current chunk, so only its next invocation will see the new owners.
void Store::promote(int layer, int rows, const int *staged, int limit, Promotions &plan,
                    bool useRecent) {
    auto &h = *mem->hot[layer];
    const int keep = model.layers[layer].resident;
    std::copy_n(plan.counts, Experts, h.counts.data());
    const int period = mem->period + rows;
    h.observe(period, keep, stats, useRecent ? plan.recent : nullptr);
    h.select(keep, staged, limit, plan, stats);
    h.promoted = true;
}
void HotSet::select(int keep, const int *staged, int limit, Promotions &plan, Stats &stats) {
    int next = 0;
    std::fill_n(plan.hot, limit, -1);
    for (int id : order) {
        if (next == limit)
            break;
        const int cold = physical[id];
        if (cold < keep || !counts[id])
            continue;
        const int slot = staged ? staged[cold] : next;
        if (slot < 0 || slot >= limit || plan.hot[slot] >= 0)
            continue;
        plan.cold[slot] = cold - keep;
        plan.hot[slot] = admit(id);
        if (plan.hot[slot] >= 0) {
            ++next;
            active[id] = 1; // Do not evict a second time in the same transaction.
            ++stats.exchanged;
        }
    }
    std::fill(active.begin(), active.end(), 0);
    std::copy_n(physical.data(), Experts, plan.map);
    plan.moved = next;
}
// Change ownership only at a completed step. Unlike a mirrored cache, both
// payload and scales are exchanged in the checkpoint's exact representation.
// The graph sees stable addresses and a refreshed logical -> physical map.
bool Store::update(int rows) {
    if (!mem->limit)
        return false;
    const bool ready = rows >= exchangeWindow();
    mem->period += rows;
    if (!ready)
        return false;
    const int period = mem->period;
    mem->period = 0;
    mem->tracking = true;
    // Below 512 rows there are no promotions from prefill staging
    // buffers. Collect all mapped histograms behind a single fence.
    if (decodePlan && rows < 512) {
        for (auto &entry : mem->hot) {
            if (!entry)
                continue;
            auto &l = model.layers[entry->layer];
            auto &p = decodePlan[entry->layer];
            GPU(cudaMemcpyAsync(p.counts, l.counts, sizeof(p.counts), cudaMemcpyDeviceToHost));
            GPU(cudaMemsetAsync(l.counts, 0, sizeof(p.counts)));
        }
        GPU(cudaStreamSynchronize(nullptr));
        for (auto &entry : mem->hot) {
            if (!entry)
                continue;
            auto &h = *entry;
            auto &p = decodePlan[h.layer];
            const int keep = model.layers[h.layer].resident;
            std::copy_n(p.counts, Experts, h.counts.data());
            // Two samples per accepted row give decode a 64-token
            // half-life with the runtime's 128-row frequency estimator.
            h.observe(period, keep, stats, nullptr, period < ExchangePeriod ? 2 : 1);
            h.select(keep, nullptr, Promotions::Band, p, stats);
        }
        return true;
    }
    for (auto &entry : mem->hot) {
        if (!entry)
            continue;
        auto &h = *entry;
        if (h.promoted) {
            h.promoted = false;
            continue;
        }
        auto &l = model.layers[h.layer];
        GPU(cudaMemcpy(h.counts.data(), l.counts, Experts * sizeof(int), cudaMemcpyDeviceToHost));
        GPU(cudaMemcpy(l.counts, h.active.data(), Experts * sizeof(int), cudaMemcpyHostToDevice));
        h.observe(period, l.resident, stats);
        int moved = 0;
        for (int id : h.order) {
            if (moved >= mem->limit)
                break;
            if (h.physical[id] < l.resident || !h.counts[id])
                continue;
            int cold = h.physical[id], hot = h.admit(id);
            if (hot < 0)
                continue;
            auto exchange = [&](const Expert &e, Partition p) {
                exchangeStripe(l, e, p, hot, cold - l.resident, model.format, mem->transit);
            };
            if (l.ranks.empty())
                exchange(l.experts, {});
            else {
                for (size_t r = 0; r < l.ranks.size(); ++r) {
                    const auto &shard = l.ranks[r];
                    if (hot < shard.part.begin || hot >= shard.part.end)
                        continue;
                    GPU(cudaSetDevice(r));
                    exchange(shard.weights, shard.part);
                    // Finish pageable uploads before the next replay on
                    // the worker's nonblocking stream.
                    if (r)
                        GPU(cudaStreamSynchronize(nullptr));
                }
                GPU(cudaSetDevice(0));
            }
            if (l.experts.nv) {
                // One shared table on rank zero, swapped once per expert.
                NvScale incoming, outgoing;
                auto slot = const_cast<NvScale *>(l.experts.nv) + hot;
                GPU(cudaMemcpy(&outgoing, slot, sizeof(outgoing), cudaMemcpyDeviceToHost));
                for (int j = 0; j < 3; ++j) {
                    auto cpu = static_cast<Byte *>(const_cast<void *>(j == 2 ? l.cold.down : l.cold.gu));
                    size_t matrix = j == 2 ? cold - l.resident : 2 * (cold - l.resident) + j;
                    auto scale = cpu + matrix * NvMatrix + Width * NvRowBytes;
                    std::memcpy(&incoming.v[j], scale, sizeof(float));
                    std::memcpy(scale, &outgoing.v[j], sizeof(float));
                }
                GPU(cudaMemcpy(slot, &incoming, sizeof(incoming), cudaMemcpyHostToDevice));
            }
            ++moved;
        }
        if (moved) {
            GPU(cudaMemcpy(const_cast<int *>(l.map), h.physical.data(), Experts * sizeof(int),
                           cudaMemcpyHostToDevice));
            stats.exchanged += moved;
        }
    }
    GPU(cudaStreamSynchronize(nullptr));
    return false;
}
} // namespace hy
