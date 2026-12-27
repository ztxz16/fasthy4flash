#pragma once
#include "metadata.h"
#include "gguf.h"
#include "kv_layout.h"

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
enum class Checkpoint { Native, NVFP4, GGUF };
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
    static constexpr int slidingReserve = 32;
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
    static void fit(Plan &p, const Request &r, const Weights &w) {
        // Preserve automatic PP on NVFP4 for devices without P2P. A
        // requested draft or explicit TP uses the shared-KV TP path.
        if (r.cards > 1 && r.parallel == "auto" && !p.width && hy::checkpoint == hy::Checkpoint::NVFP4)
            p.parallel = "pp";
        if (!r.chunk) {
            // Larger groups amortize per-expert unpacking when there is
            // room for the working set. Respect resident and planner caps.
            const bool wide = hy::checkpoint != hy::Checkpoint::Native && r.budget >= 65536 &&
                              p.parallel != "pp" && p.batch == 1;
            int cap = wide ? 4096 : 512;
            p.chunk = std::min({p.chunk, cap, r.resident ? r.resident : p.context});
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
        int slidingRows = !p.prefix && mla ? std::min(p.chunk, slidingReserve) : p.chunk;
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
        Size denseScores = Size(std::min(p.chunk, 2048)) * 256 * 1024;
        // Shared attention/FFN scratch, both pipeline frames and the
        // asynchronous output fit in 384 KiB per row before score storage.
        // ViT activation buffers, attention tile, RGB scratch and all grids.
        Size visual = hy::launchVision ? mib(std::min<Size>(16384, Size(p.context) * 4) * 33152 +
                                             std::min<Size>(8192, p.context) * 6144)
                                       : 0;
        p.workspace = 512 + visual + mib(Size(p.chunk) * 384 * 1024 + std::max(indexScores, denseScores));
        if (p.resident && p.resident < p.context)
            p.workspace += mib(std::min<Size>(2048, (p.context - p.resident + 3) / 4) * 4 * global);
        p.graphs = 512 + p.batch * 96;
        p.extra = 1536;
        Size full = r.cards == 1         ? w.experts
                    : p.parallel == "pp" ? (w.experts * 21 + 40) / 41
                                         : (w.experts + 1) / 2;
        Size room = std::max<Size>(0, r.budget - p.peak());
        p.hybrid = full > room && r.offload != "deny";
        p.experts = p.hybrid ? room / 1024 * 1024 : full;
        Size cold = p.hybrid ? std::max<Size>(0, w.experts - p.experts * r.cards) + 64 : 0;
        p.host = 6144 + cold + (r.engram == "cpu" ? w.table : 0) + mib(rows * (p.context - hot) * p.batch);
        if (r.cards > 1)
            p.arg("--" + p.parallel, r.cards);
        if (p.hybrid) {
            auto cache = std::to_string((p.experts + (p.width ? w.draft : 0)) / 1024.0);
            if (r.cards > 1 && p.width)
                cache += "," + std::to_string(p.experts / 1024.0);
            p.arg("--cache", cache);
        } else
            p.args.push_back("--gpu");
        if (p.hybrid && p.parallel != "pp" && p.batch == 1 &&
            (p.context <= 8192 || hy::checkpoint == hy::Checkpoint::NVFP4 ||
             (hy::checkpoint == hy::Checkpoint::GGUF && r.budget >= 65536)))
            p.args.push_back("--spread");
        p.arg("--engram", r.engram == "cpu" ? "cpu" : "mmap");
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
