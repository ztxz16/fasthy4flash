#include "launch_policy.h"
using namespace fhlaunch;
int main() {
    try {
        auto target = hy::meta::parse(HyFlash::description);
        for (auto &sm : hy::meta::array(target["supported_sms"])) {
            auto id = hy::meta::integer(sm);
            auto doc = parse(std::string(R"({"schema":1,"sm":)") + std::to_string(id) + "}");
            require(hy::meta::integer(doc["sm"]) == HyFlash::sm, "Compiled target rejected");
        }
        auto badTarget = parse(R"({"schema":1,"sm":61})");
        require(hy::meta::integer(badTarget["sm"]) != HyFlash::sm, "Unsupported target accepted");
        Weights w;
        w.fixed = 10283;
        w.draft = 1219;
        w.experts = 73062;
        w.table = 120851;
        w.maxContext = 1048576;
        w.draftLimit = 7;
        auto plan = [&](const string &args) {
            auto doc =
                parse(R"({"schema":1,"sm":)" HY4_SM R"(,"context":4096,"gpu_mib":68000,"host_mib":64000,)" +
                      args + "}");
            Size g = 0, h = 0;
            return search<HyFlash>(Request(doc), w, g, h);
        };
        auto a = plan(R"("speculative":"dfly","concurrency":1)");
        require(!a.empty() && a[0].hybrid && a[0].width == 4 && a[0].peak() <= 68000, "bad single-device plan");
        auto has = [](const Plan &p, const char *key) {
            return std::find(p.args.begin(), p.args.end(), key) != p.args.end();
        };
        auto arg = [](const Plan &p, const char *key) {
            auto it = std::find(p.args.begin(), p.args.end(), key);
            require(it != p.args.end() && it + 1 != p.args.end(), string("missing ") + key);
            return it[1];
        };
        require(a[0].method == "dfly" && has(a[0], "--mla") && has(a[0], "--spread"),
                "missing hybrid decode options");
        auto api = plan(R"("profile":"api","speculative":"dfly","draft_tokens":7)");
        require(api.size() == 1 && api[0].batch == 1 && api[0].width == 7, "bad forced API draft");
        auto cold = plan(R"("resident":256,"speculative":"dfly")");
        auto coldPlain = plan(R"("resident":256,"concurrency":1,"speculative":"off")");
        require(!cold.empty() && !coldPlain.empty() && cold[0].chunk == 256 &&
                    cold[0].workspace == coldPlain[0].workspace && cold[0].kv == coldPlain[0].kv,
                "DFly duplicated cold MLA pages or ignored resident cap");
        auto plain = plan(R"("speculative":"off","concurrency":1)");
        require(!plain.empty() && plain[0].kv == a[0].kv && plain[0].draft == 0 && !has(plain[0], "--dfly"),
                "DFly duplicated target MLA cache");
        auto qDraft = plan(R"("kv":"fp8","concurrency":1,"speculative":"dfly")");
        auto qPlain = plan(R"("kv":"fp8","concurrency":1,"speculative":"off")");
        require(!qDraft.empty() && !qPlain.empty() && has(qDraft[0], "--mla") &&
                    qDraft[0].kv == qPlain[0].kv && qDraft[0].kv < a[0].kv,
                "FP8 MLA must share the compressed cache with DFly");
        auto qCold = plan(R"("kv":"fp8","resident":256,"concurrency":1,"speculative":"dfly")");
        require(!qCold.empty() && qCold[0].kv < cold[0].kv && qCold[0].host < cold[0].host,
                "FP8 MLA must account for both hot and cold rows");
        auto fp4 = plan(R"("kv":"fp4","concurrency":1,"speculative":"dfly")");
        require(!fp4.empty() && !has(fp4[0], "--mla"), "FP4 must use expanded KV");
        for (auto method : {"mtp", "dflash2", "dspark"}) {
            bool rejected = false;
            try {
                plan(string("\"speculative\":\"") + method + "\"");
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            require(rejected, "foreign draft method accepted");
        }
#ifdef HY4_IMAGES
        w.vision = 1024;
        auto vision = plan(R"("vision":"on")");
        require(!vision.empty() && vision[0].batch == 1 && !vision[0].width && !vision[0].prefix &&
                    vision[0].fixed == w.fixed + w.vision && has(vision[0], "--vision"),
                "Invalid vision plan");
#endif
        hy::checkpoint = hy::Checkpoint::NVFP4;
        auto quant = plan(R"("concurrency":1,"speculative":"off")");
        require(!quant.empty() && quant[0].chunk == 4096 && has(quant[0], "--spread"),
                "Short quantized prefill tile");
        auto capped = plan(R"("concurrency":1,"resident":512,"speculative":"off")");
        require(!capped.empty() && capped[0].chunk <= 512, "Resident cap ignored");
        auto dual = [&] {
            auto tp = plan(R"("cards":2,"parallel":"tp","speculative":"dfly")");
            require(!tp.empty() && tp.front().width == 4 && has(tp[0], "--tp") && has(tp[0], "--gpu"),
                    "Quantized TP draft rejected");
            auto large = w.experts;
            w.experts = 110000;
            auto mixed = plan(R"("cards":2,"parallel":"tp","speculative":"dfly")");
            w.experts = large;
            require(!mixed.empty() && mixed[0].hybrid && has(mixed[0], "--spread") &&
                        has(mixed[0], "--cache") && has(mixed[0], "--tp"),
                    "Missing mixed TP placement");
            auto &args = mixed[0].args;
            auto it = std::find(args.begin(), args.end(), "--cache");
            require(++it != args.end() && it->find(',') != std::string::npos, "Draft charged to both ranks");
        };
        dual();
        auto pp = plan(R"("cards":2,"parallel":"pp","speculative":"off")");
        require(!pp.empty() && has(pp[0], "--pp") && !has(pp[0], "--spread"), "NVFP4 PP regression");
        hy::checkpoint = hy::Checkpoint::GGUF;
        dual();
        bool ppRejected = false;
        try {
            plan(R"("cards":2,"parallel":"pp","speculative":"off")");
        } catch (const std::exception &) {
            ppRejected = true;
        }
        require(ppRejected, "GGUF accepted PP");
        auto draft = plan(R"("concurrency":1,"speculative":"dfly")");
        require(!draft.empty() && draft[0].width == 4 && draft[0].draft >= w.draft && has(draft[0], "--dfly"),
                "GGUF companion ignored");
        w.draftLimit = 0;
        bool missing = false;
        try {
            plan(R"("speculative":"dfly")");
        } catch (const std::exception &) {
            missing = true;
        }
        require(missing, "GGUF DFly accepted without a companion");
        auto gg = plan(R"("concurrency":1,"speculative":"off")");
        require(!gg.empty() && gg[0].chunk == 4096 && has(gg[0], "--spread"), "Unexpected GGUF chunk");
        auto ggLimited = plan(R"("concurrency":1,"resident":2048,"speculative":"off")");
        require(!ggLimited.empty() && ggLimited[0].chunk <= 2048, "GGUF resident cap ignored");
        w.draftLimit = 7;
        hy::checkpoint = hy::Checkpoint::Native;
        auto b = plan(R"("concurrency":4,"kv":"fp8","resident":512)");
        require(!b.empty() && b[0].batch == 4 && b[0].dtype == "fp8" && !b[0].width && b[0].chunk <= 512 &&
                    has(b[0], "--mla") && !has(b[0], "--spread"),
                "bad batch plan");
        auto c = plan(R"("cards":2,"parallel":"pp","offload":"deny")");
        require(!c.empty() && !c[0].hybrid && c[0].parallel == "pp", "bad PP plan");
        require(plan(R"("offload":"deny")").empty(), "GPU budget ignored");
        require(plan(R"("engram":"cpu")").empty(), "CPU budget ignored");
        {
            // Use the same metadata marker and candidate search as --config.
            parse(R"({"model.layers.1.mlp.experts.down_proj_packed":{"data_offsets":[0,4]}})");
            require(hy::checkpoint == hy::Checkpoint::Int4, "INT4 not recognized");
            auto native = w;
            native.fixed = 9393;
            auto pair = [&](const string &args, int budget = 20275, int host = 56500) {
                auto doc = parse(R"({"schema":1,"sm":)" HY4_SM R"(,"cards":2,"gpu_mib":)" +
                                 std::to_string(budget) + R"(,"host_mib":)" + std::to_string(host) + "," +
                                 args + "}");
                Size g = 0, h = 0;
                return search<HyFlash>(Request(doc), native, g, h);
            };
            auto best = pair(R"("context":66560,"resident":8192,"draft_tokens":7,"prefix_cache":"off")");
            require(!best.empty(), "No two-card hybrid plan");
            const auto &p = best.front();
            require(p.chunk == 8192 && p.width == 7 && p.hybrid && p.peak() <= 20275 && p.host <= 56500 &&
                        arg(p, "--tp") == "2" && arg(p, "--ep") == "2" && arg(p, "--exchange") == "auto" &&
                        !has(p, "--spread") && arg(p, "--engram") == "disk" && !has(p, "--history"),
                    "Wrong INT4 expert placement");
            auto cache = arg(p, "--cache");
            auto pos = cache.find(',');
            require(pos != string::npos && std::stod(cache) < std::stod(cache.substr(pos + 1)) &&
                        std::stod(cache.substr(pos + 1)) * 1024 < 20275,
                    "Expected asymmetric expert cache");
            auto defaults = pair(R"("profile":"auto")");
            require(!defaults.empty() && defaults[0].chunk == 8192 && defaults[0].prefix &&
                        has(defaults[0], "--history") && has(defaults[0], "--ep"),
                    "Default prefix reuse disabled or too expensive");
            auto live = pair(R"("profile":"auto","budget_locked":0)");
            auto constrained = pair(R"("profile":"auto","budget_locked":0)", 20275, 54000);
            auto smallHost = pair(R"("profile":"auto","budget_locked":0)", 20275, 52000);
            require(!live.empty() && !has(live[0], "--cache") && live[0].chunk == 8192 &&
                        live[0].prefix && has(live[0], "--ep") && !constrained.empty() &&
                        constrained[0].chunk == 8192 && !has(constrained[0], "--cache") &&
                        constrained[0].host <= 54000 && !smallHost.empty() && smallHost[0].chunk == 4096 &&
                        smallHost[0].host <= 52000,
                    "Automatic EP cache was frozen or host limit ignored");
            // The full score plane on non-tiled builds needs up to an
            // additional GiB at 128K. Both builds should fit 6144 here.
            auto hub = pair(R"("context":131072,"draft_tokens":7)", 20275, 57200);
            auto moreHost = pair(R"("context":131072,"draft_tokens":7)", 20275, 59000);
            auto lessGpu = pair(R"("context":131072,"draft_tokens":7)", 17000, 90000);
            require(!hub.empty() && hub[0].prefix && hub[0].width == 7 && hub[0].chunk == 6144 &&
                        !moreHost.empty() && moreHost[0].chunk == 8192 && !lessGpu.empty() &&
                        lessGpu[0].chunk < 6144 && lessGpu[0].peak() <= 17000,
                    "Two-card tile does not follow the available GPU and host budgets");
            auto mid = pair(R"("context":131072,"kv":"fp8")", 37000);
            require(!mid.empty() && mid[0].hybrid && has(mid[0], "--ep") && mid[0].dtype == "fp8",
                    "Dense or KV weights omitted from TP feasibility");
            auto forced = pair(R"("context":65536,"chunk":2048,"threads":12,"engram":"mmap","speculative":"off")");
            require(!forced.empty() && forced[0].chunk == 2048 && !forced[0].width &&
                        arg(forced[0], "--threads") == "12" && arg(forced[0], "--engram") == "mmap",
                    "Explicit launch settings discarded");
            auto small = pair(R"("context":32768,"resident":1024)");
            require(!small.empty() && small[0].chunk == 1024, "INT4 resident limit ignored");
            auto cpu = pair(R"("context":32768,"engram":"cpu")", 20275, 200000);
            require(!cpu.empty() && arg(cpu[0], "--engram") == "cpu" && cpu[0].host >= native.table,
                    "CPU Engram not charged to host");
            auto tight = pair(R"("context":66560,"draft_tokens":7)", 20275, 54000);
            require(!tight.empty() && tight[0].chunk < 8192 && tight[0].width == 7, "No smaller tile fallback");
            require(pair(R"("chunk":8192,"context":66560,"draft_tokens":7)", 20275, 54000).empty() &&
                        pair(R"("engram":"cpu")").empty() && pair(R"("offload":"deny")").empty(),
                    "Unsatisfiable budget accepted");
            auto full = pair(R"("context":8192)", 65536);
            require(!full.empty() && !full[0].hybrid && !has(full[0], "--ep"), "GPU TP changed");
            for (auto req : {R"("concurrency":2)", R"("parallel":"pp")", R"("kv":"fp4")"}) {
                auto other = pair(req, 22000, 100000);
                require(!other.empty() && !has(other[0], "--ep") && !has(other[0], "--exchange"),
                        "INT4 exchange escaped single-slot MLA");
            }
            hy::checkpoint = hy::Checkpoint::Native;
            auto bf16 = pair(R"("context":8192)", 22000, 100000);
            require(!bf16.empty() && !has(bf16[0], "--ep") && bf16[0].chunk == 512,
                    "Unexpected BF16 fast path");
        }
        auto large =
            parse(R"({"schema":1,"sm":)" HY4_SM
                  R"(,"context":16384,"chunk":16384,"gpu_mib":72000,"host_mib":240000,"speculative":"off"})");
        Size gpu = 0, host = 0;
        auto plans = search<HyFlash>(Request(large), w, gpu, host);
        require(!plans.empty() && plans[0].chunk == 16384 && plans[0].peak() <= 72000,
                "large chunk planning failed");
        auto compact = plan(R"("chunk":4096,"prefix_cache":"off","speculative":"off","concurrency":1)");
        auto history = plan(R"("chunk":4096,"prefix_cache":"on","speculative":"off","concurrency":1)");
        require(!compact.empty() && !history.empty() && compact[0].kv < history[0].kv &&
                    compact[0].experts > history[0].experts && compact[0].peak() <= 68000,
                "Compact window not accounted for in expert budget");
        bool refused = false;
        try {
            plan(R"("chunk":16385)");
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        require(refused, "Oversized chunk accepted");
        refused = false;
        try {
            plan(R"("concurrency":2,"draft_tokens":3)");
        } catch (const std::invalid_argument &) {
            refused = true;
        }
        require(refused, "Incompatible DFly request accepted");
        std::cout << "Launch v1 checks passed\n";
        return 0;
    } catch (std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
