#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace hy {
inline constexpr int Vocab = 120832, Layers = 42, Hidden = 3072, Width = 1536, Routes = 16, Experts = 512;
enum class Engram { Cpu, Mmap, Disk, Cuda };
enum class Mla { Off, Native, FlashInfer };
struct Options {
    int context = 4096, chunk = 512, threads = 64, loadThreads = 48, pp = 1, tp = 1, ep = 1, dp = 1, batch = 1;
    int deviceMB = 0;
    std::vector<double> deviceCache;
    Engram engram = Engram::Cpu;
    int kvBits = 16, dfly = 0, kvmem = 0, layers = 41, exchange = 0;
    float confidence = 0;
    bool automatic = false;
    bool spread = false; // Distribute the fixed expert cache across the hybrid layers.
    bool adaptiveExchange = false; // Allow larger prefill admissions from the staging window.
    double ssdCache = 0; // GiB of hot CPU experts backed by mapped checkpoint shards
    double cache = -1;   // GiB per device for routed experts and draft, negative means automatic
    bool vision = false, history = false, fastPrefill = true, gpu = false, graph = true, disk = false;
    // Default to IMMA only for native INT4 on SM75. False keeps standard prefill precision.
    std::optional<bool> immaPrefill;
    // Bound nonzero rewind in compact mode. Keep at least 32 rows for
    // small forward passes, and never more than a full chunk.
    bool compactSliding = false;
    Mla mla = Mla::Off;
    int compactRewind = 512;
    int mlaQueryBlock = 1; // Opt-in causal index sharing for long SM75 prefill only.
    std::string draftModel; // Optional GGUF DFly2.1 companion file
};
struct Image {
    int height = 0, width = 0;
    std::vector<uint8_t> rgb;
    int tokens() const { return height / 32 * (width / 32 + 1); }
};
class Tokenizer {
  public:
    explicit Tokenizer(const char *model);
    ~Tokenizer();
    int encode(std::string_view text, int *out, int capacity, bool specials = false) const;
    std::string_view piece(int token) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> p;
};
struct Stats {
    size_t deviceBytes = 0, expertBytes = 0, hostBytes = 0, tableBytes = 0;
    int hostLayers = 0, graphs = 0;
    uint64_t hits = 0, lookups = 0, exchanged = 0, batches = 0, batchRows = 0, draft = 0, accepted = 0;
    int lastBatch = 0;
};
struct Store;
class Engine {
  public:
    Engine(const std::string &dir, Options options);
    ~Engine();
    Stats stats() const;
    // Calls on an Engine are serialized. Slots own separate token histories
    // and KV caches. A decode batch can contain each slot at most once.
    void select(int slot);
    void decode(const int *slots, const int *tokens, int n, int *outputs, float *const *logits = nullptr);
    // Reuse a text prefix and compute the first prediction of a new request.
    int prefill(const int *tokens, int count, int &cached, float *logits = nullptr);
    void reset();
    void setImage(const Image &image, int firstToken);
    void rewind(int length);
    int size() const;
    // Verify up to seven DFly2.1 candidates. Returns the accepted prefix
    // followed by a target prediction. Call only after a successful append.
    int speculate(int anchor, int limit, int *out, int &proposed, double *draftSeconds = nullptr);
    // A possible stop must be predicted by the target, never passed back
    // as an input in the same block. This keeps exchange heat on visible rows.
    int speculate(int anchor, int limit, int *out, int &proposed, double *draftSeconds,
                  const std::function<bool(int)> &mayStop);
    // Sample only target rows reached by the accepted prefix. The callback
    // gets the argmax and writable host logits for this row, valid during the
    // call. Exchange tracks greedy routes and cannot use sampled predictions.
    using TargetSampler = std::function<int(int, float *)>;
    int speculate(int anchor, int limit, int *out, int &proposed, double *draftSeconds,
                  const std::function<bool(int)> &mayStop, const TargetSampler &sample);
    // Append tokens and return the last predicted token. Optionally read logits.
    int append(const int *tokens, int count, float *logits = nullptr);

  private:
    friend struct Iteration;
#if defined(__GNUC__)
    __attribute__((visibility("hidden")))
#endif
    Engine(const std::string &, Options, Store *resident);
    struct Impl;
    std::unique_ptr<Impl> p;
};
} // namespace hy
