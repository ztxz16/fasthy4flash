#pragma once
#include "metadata.h"
#include "gguf.h"
#include "kv_layout.h"
#include "placement.h"
#include <thread>

#ifndef HY4_SM
#define HY4_SM "120"
#endif
#ifndef HY4_SM_LIST
#define HY4_SM_LIST HY4_SM
#endif
namespace hy {
inline bool supportsSM(int sm) {
    constexpr std::string_view targets = "," HY4_SM_LIST ",";
    return targets.find("," + std::to_string(sm) + ",") != targets.npos;
}
// Launch v1 has no vision field in its generic Request. Scope the extra
// option to this thread's current launch document, reset on every request.
inline thread_local bool launchVision = false;
enum class Checkpoint { Native, Int4, NVFP4, GGUF };
inline thread_local Checkpoint checkpoint = Checkpoint::Native;

// Runtime 0.2 uses generic names for built-in prediction and weight
// accounting. Only translate the planning JSON, never the loader's index.
inline rapidjson::Document launchMetadata(const std::string &s) {
    auto doc = meta::parse(s);
    if (doc.HasMember("schema")) {
        // Runtime 0.2 compares the device against a single build ID.
        // Only normalize targets explicitly included in this binary.
        if (doc.HasMember("sm") && supportsSM(meta::integer(doc["sm"])))
            doc["sm"].SetInt(std::stoi(HY4_SM));
        auto vision = doc.HasMember("vision") ? meta::text(doc["vision"]) : "auto";
        if (vision != "auto" && vision != "off" && vision != "on")
            throw std::invalid_argument("Invalid vision mode");
        launchVision = vision == "on";
#ifndef HY4_IMAGES
        if (launchVision)
            throw std::invalid_argument("Vision requires a build with PNG and JPEG");
#endif
        bool draft = (doc.HasMember("draft_tokens") && meta::integer(doc["draft_tokens"]) > 0) ||
                     (doc.HasMember("threshold") && meta::text(doc["threshold"]) != "auto");
        if (doc.HasMember("speculative")) {
            auto &value = doc["speculative"];
            auto method = meta::text(value);
            if (method == "dfly") {
                draft = true;
                value.SetString("mtp");
            } else if (method != "auto" && method != "off")
                throw std::invalid_argument("Hy4.1 Flash supports only DFly2.1");
        }
        // Vision and forced drafts need a single slot, even in the API
        // profile. Keep explicit nonzero concurrency for check() to validate.
        if (draft || launchVision) {
            if (!doc.HasMember("concurrency"))
                doc.AddMember("concurrency", 1, doc.GetAllocator());
            else if (!meta::integer(doc["concurrency"]))
                doc["concurrency"].SetInt(1);
        }
        return doc;
    }
    for (auto &member : doc.GetObject()) {
        if (!member.value.IsObject() || !member.value.HasMember("data_offsets"))
            continue;
        auto name = meta::text(member.name);
        // The official INT4 and BF16 configs both report bfloat16. Match
        // the loader's packed expert marker, not a directory name or dtype.
        if (name == "model.layers.1.mlp.experts.down_proj_packed" && checkpoint == Checkpoint::Native)
            checkpoint = Checkpoint::Int4;
        const char *category = nullptr;
        if (name.find("multi_head_embedding.embedding.") != name.npos)
            category = "engram.";
        else if (name.find("dfly_layers.") != name.npos)
            category = "mtp.";
        else if (name.substr(0, 4) == "vit.")
            category = "visual.";
        if (category) {
            auto key = category + std::string(name);
            member.name.SetString(key.data(), key.size(), doc.GetAllocator());
        }
    }
    return doc;
}
} // namespace hy

#define FASTLLM_HUB_RAPIDJSON
#define FASTLLM_HUB_JSON_PARSE hy::launchMetadata
#include <fastllm_runtime/hub/launch_v1.h>
#undef FASTLLM_HUB_JSON_PARSE
#undef FASTLLM_HUB_RAPIDJSON
namespace fhlaunch {
struct HyFlash : LaunchDefaults {
    static constexpr const char *name = "fasthy4flash", *method = "dfly", *port = "--port";
    static constexpr bool modelId = true;
    static constexpr int sm = architecture(HY4_SM), depth = 4;
    static constexpr int slidingReserve = 32, historyReserve = 512;
    static constexpr const char *description =
        R"({"schema":1,"engine":"fasthy4flash","family":"hy_v4_flash","sm":)" HY4_SM
        R"(,"supported_sms":[)" HY4_SM_LIST "]"
        R"(,"kv":["bf16","fp8","fp4"],"memory":["strict"],"speculative":["dfly"],"precision":[],"parallel":["tp","pp"],)"
        R"("engram":["cpu","mmap"],"limits":{"concurrency":8,"chunk":16384,"threads":256,)"
#ifdef HY4_IMAGES
        R"("vision":true,)"
#endif
        R"("draft_tokens":7,"resident":true,"threshold":true,"experts":false},"protocols":["chat/completions","completions"]})";
    static Weights inspect(const Path &dir) {
        auto c = metadata(dir / "config.json");
        auto &t = get(c, "text_config");
        require(text(get(c, "model_type")) == "hy_v4_flash" && number(get(t, "num_hidden_layers")) == 42 &&
                    number(get(t, "hidden_size")) == 3072 && number(get(t, "n_routed_experts")) == 512,
                "Expected Hy4.1 Flash model");
        Weights w;
        w.maxContext = integer(t, "max_position_embeddings", 2048, 1048576);
        w.draftLimit = integer(c, "dfly_logit_correction_num_slots", 0, 7);
        hy::checkpoint = hy::Checkpoint::Native;
        if (hy::gg::present(dir)) {
            hy::checkpoint = hy::Checkpoint::GGUF;
            hy::gg::Manifest gg(dir);
            w.fixed = mib(gg.fixed);
            w.experts = mib(gg.experts);
            w.table = mib(gg.table);
            w.draftLimit = 0;
            auto file = gg.findDraft(dir);
            if (!file.empty()) {
                hy::gg::Manifest draft(file, hy::gg::Manifest::Kind::DFly);
                w.draft = mib(draft.fixed);
                w.draftLimit = 7;
            }
            return w;
        }
        if (c.HasMember("quantization_config")) {
            const auto &q = c["quantization_config"];
            if (q.IsObject() && q.HasMember("quant_algo") && text(q["quant_algo"]) == "NVFP4")
                hy::checkpoint = hy::Checkpoint::NVFP4;
        }
        w.scan(dir, "model.safetensors.index.json");
        require(w.table > 0, "No Engram table");
        return w;
    }
    static void check(const Request &r, const Weights &w) {
        if (hy::checkpoint == hy::Checkpoint::GGUF) {
            require(r.parallel != "pp", "GGUF requires TP on two GPUs");
            require(w.draftLimit || (!r.width && r.spec != "mtp" && r.threshold == "auto"),
                    "GGUF DFly2.1 requires a companion GGUF");
        }
        if (hy::launchVision)
            require(w.vision && r.batch == 1 && r.prefix != "on" && (r.spec == "off" || r.spec == "auto") &&
                        !r.width && r.threshold == "auto",
                    "Vision requires a single slot, no prefix cache and no draft");
        require(r.kv != "fp16" && r.memory != "pooled" && r.precision == "auto",
                "Expected checkpoint precision and a supported KV format");
        require(r.spec == "auto" || r.spec == "off" || r.spec == "mtp", "Unsupported draft model");
        require(r.batch <= 8 && r.chunk <= 16384, "Batch or chunk above engine limit");
        require(!r.resident || r.resident >= std::max(256, r.chunk), "Resident KV must cover a prefill chunk");
        if (r.width || r.threshold != "auto" || r.spec == "mtp")
            require(r.parallel != "pp" && r.batch <= 1, "DFly requires one sequence without PP");
    }
    static int draftLimit(const Request &r, const Weights &w) {
        return !hy::launchVision && r.parallel != "pp" && r.batch <= 1 ? w.draftLimit : 0;
    }
    // The EP worker holds expert weights, two route panels, tasks and a
    // prefetch window. Dense weights, DFly and all KV live on rank zero.
    // Launch v1 reports one peak. Both ranks must fit that same budget.
    static Size expertPair(Plan &p, const Request &r, const Weights &w, Size indexScores, Size staging) {
        constexpr Size KiB = 1024, MiB = KiB * KiB;
        const Size n = std::min(p.context, p.chunk);
        const bool tiled = std::string_view(HY4_SM_LIST) == "75";
        const Size scores = hy::sharedIndexRows(int(n), (p.context + 3) / 4, tiled) ? 0 : mib(indexScores);
        // Coordinator: BLAS + unpacking + MLA split scratch, activations.
        // Peer: two BF16 route panels plus task and grouping metadata.
        p.workspace = 192 + mib(n * 284 * KiB) + scores + staging;
        Size peer = 512 + mib(n * 104 * KiB); // includes peer driver/graph reserve
        // Automatic GPU budgets already exclude at least 1 GiB per card.
        // The loader enforces that reserve after allocating dense weights
        // and KV. Keep the additional static margin for fixed cache limits.
        p.extra = r.budgetLocked ? 640 : 0;
        const Size stride = hy::expertBytes(hy::Format::Int4);
        auto window = hy::Int4Window::reserve(int(n), std::max<Size>(0, 2 * r.budget - p.peak() - peer) * MiB);
        p.workspace += mib(window[0]);
        peer += mib(window[1]);
        // Allow at least one whole expert per layer on the coordinator.
        // A larger peak makes Launch v1 try the next smaller chunk.
        p.experts = std::max(mib((hy::Layers - 1) * stride), r.budget - p.peak());
        Size other = std::min(std::max<Size>(0, r.budget - peer), w.experts - p.experts);
        // A cache limit includes the draft on rank zero. The loader
        // deducts the actual bytes and rounds each rank down to whole slots.
        Size slots = p.experts * MiB / stride + other * MiB / stride;
        // Per row: CPU intermediate + result (96 KiB), Engram, task and
        // grouping metadata (16 KiB), plus either the two relay panels
        // (96 KiB) or peer staging (48 KiB). The fixed part covers the
        // 512 MiB host slab, up to 96 local staged experts and CUDA mappings.
        // A fixed cache cannot recover unused device space at load time.
        Size overhead = r.budgetLocked ? 3072 : 1536;
        p.host = overhead + mib(n * 224 * KiB) + std::max<Size>(0, w.experts - slots * stride / MiB);
        return other;
    }
    static void fit(Plan &p, const Request &r, const Weights &w) {
        // Preserve automatic PP on NVFP4 for devices without P2P. A
        // requested draft or explicit TP uses the shared-KV TP path.
        if (r.cards > 1 && r.parallel == "auto" && !p.width && hy::checkpoint == hy::Checkpoint::NVFP4)
            p.parallel = "pp";
        const bool pair = hy::checkpoint == hy::Checkpoint::Int4 && p.parallel == "tp" && p.batch == 1 &&
                          !hy::launchVision && r.kv != "fp4" && r.offload != "deny";
        // Preserve GPU-only TP when it fits. Even when the expert weights
        // alone would fit on two cards, KV and the dense model may not.
        if (pair && w.experts <= 2 * Size(r.budget)) {
            Plan gpu = p;
            place(gpu, r, w, false);
            if (!gpu.hybrid) {
                p = std::move(gpu);
                return;
            }
        }
        // Launch v1 starts at 4096 and halves on a budget miss. Try
        // 8192 and 6144 before going below the size needed for prefetch.
        if (pair && !r.chunk)
            p.chunk = std::min(2 * p.chunk, r.resident ? r.resident : p.context);
        if (pair && !r.chunk && p.chunk > 6144) {
            Plan large = p;
            place(large, r, w, true);
            if (large.peak() <= r.budget && large.host <= r.host) {
                p = std::move(large);
                return;
            }
            p.chunk = 6144;
        }
        place(p, r, w, pair);
    }
    static void place(Plan &p, const Request &r, const Weights &w, bool pair) {
        if (!pair && !r.chunk) {
            // Larger groups amortize per-expert unpacking when there is
            // room for the working set. Respect resident and planner caps.
            const bool wide = (hy::checkpoint == hy::Checkpoint::NVFP4 || hy::checkpoint == hy::Checkpoint::GGUF) &&
                              r.budget >= 65536 && p.parallel != "pp" && p.batch == 1;
            p.chunk = std::min({p.chunk, wide ? 4096 : 512, r.resident ? r.resident : p.context});
        }
        if (hy::launchVision) {
            p.prefix = false;
            p.args.push_back("--vision");
        }
        p.dtype = r.kv == "auto" ? "bf16" : r.kv;
        p.arg("--kv", p.dtype);
        const bool mla = p.dtype == "bf16" || p.dtype == "fp8";
        if (mla)
            p.arg("--mla", "native");
        p.resident = r.resident;
        Size hot = r.resident ? r.resident : p.context;
        int slidingRows = p.chunk;
        if (mla && (!p.prefix || pair))
            slidingRows = std::min(p.chunk, p.prefix ? historyReserve : slidingReserve);
        Size sliding = std::min(p.context, 512 + slidingRows);
        // Conservative per-device estimate. The larger PP stage has 21
        // expert layers. Include allocator, graph and driver headroom.
        const int bits = p.dtype == "fp4" ? 4 : p.dtype == "fp8" ? 8 : 16;
        Size bytes = 2 * hy::kvUnits(mla ? 16 : bits);
        // Both native MLA formats share their rows with DFly.
        Size global = 2 * hy::globalRowUnits(bits, mla);
        Size providers = p.width && !mla ? 5 * hy::LatentBF16 * 2 : 0;
        Size rows = 12 * global + providers;
        Size local = sliding * 30 * (64 * bytes + 128);
        // Positional keys and pooled groups cover all positions. Unpooled
        // keys need a chunk plus three rows, rounded to four.
        Size index =
            12 * (Size(p.context) * 128 + Size((p.context + 3) / 4) * 256 + Size((p.chunk + 6) / 4) * 4 * 256);
        p.kv = mib((local + index + rows * hot) * p.batch);
        p.fixed = w.fixed + (hy::launchVision ? w.vision : 0);
        p.draft = p.width ? w.draft + 16 : 0;
        Size indexScores = Size(p.chunk) * ((p.context + 3) / 4) * 4;
        Size staging = mib(std::min<Size>(2048, (p.context - hot + 3) / 4) * 4 * global);
        p.graphs = 512 + p.batch * 96;
        Size peer = 0;
        if (pair) {
            p.hybrid = true;
            peer = expertPair(p, r, w, indexScores, staging);
        } else {
            // Shared attention/FFN scratch, both pipeline frames and the
            // asynchronous output fit in 384 KiB per row before score storage.
            Size denseScores = Size(std::min(p.chunk, 2048)) * 256 * 1024;
            Size visual = hy::launchVision ? mib(std::min<Size>(16384, Size(p.context) * 4) * 33152 +
                                                 std::min<Size>(8192, p.context) * 6144)
                                           : 0;
            p.workspace = 512 + visual + staging +
                          mib(Size(p.chunk) * 384 * 1024 + std::max(indexScores, denseScores));
            p.extra = 1536;
            Size full = r.cards == 1         ? w.experts
                        : p.parallel == "pp" ? (w.experts * 21 + 40) / 41
                                             : (w.experts + 1) / 2;
            Size room = std::max<Size>(0, r.budget - p.peak());
            p.hybrid = full > room && r.offload != "deny";
            p.experts = p.hybrid ? room / 1024 * 1024 : full;
            peer = p.experts;
            p.host = 6144 + (p.hybrid ? std::max<Size>(0, w.experts - p.experts * r.cards) + 64 : 0);
        }
        p.host += (r.engram == "cpu" ? w.table : 0) + mib(rows * (p.context - hot) * p.batch);
        if (r.cards > 1)
            p.arg("--" + p.parallel, r.cards);
        if (p.hybrid) {
            auto cache = std::to_string((p.experts + (p.width ? w.draft : 0)) / 1024.0);
            if (r.cards > 1 && (pair || p.width))
                cache += "," + std::to_string(peer / 1024.0);
            // An unlocked pair measures the two ranks again after dense
            // weights and KV are in place. Never override an explicit limit.
            if (!pair || r.budgetLocked)
                p.arg("--cache", cache);
        } else
            p.args.push_back("--gpu");
        if (pair) {
            p.arg("--ep", 2);
            p.arg("--exchange", "auto");
            p.arg("--load-threads", 6);
            if (!r.threads) {
                int cpus = int(std::thread::hardware_concurrency());
                p.arg("--threads", std::clamp(cpus - std::min(4, cpus / 4), 1, 64));
            }
        } else if (p.hybrid && p.parallel != "pp" && p.batch == 1 &&
                   (p.context <= 8192 || hy::checkpoint == hy::Checkpoint::NVFP4 ||
                    (hy::checkpoint == hy::Checkpoint::GGUF && r.budget >= 65536)))
            p.args.push_back("--spread");
        p.arg("--engram", r.engram == "auto" ? (pair ? "disk" : "mmap") : r.engram);
        if (r.threads)
            p.arg("--threads", r.threads);
        p.arg("--chunk", p.chunk);
        if (p.prefix)
            p.args.push_back("--history");
        if (r.resident)
            p.arg("--kvmem", r.resident);
        if (p.width) {
            p.arg("--dfly", p.width);
            p.arg("--confidence", r.threshold);
        }
    }
};
} // namespace fhlaunch
