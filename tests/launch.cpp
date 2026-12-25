#include "launch_policy.h"
using namespace fhlaunch;
int main() {
    try {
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
        require(a[0].method == "dfly" && has(a[0], "--mla") && has(a[0], "--spread"),
                "missing hybrid decode options");
        auto api = plan(R"("profile":"api","speculative":"dfly","draft_tokens":7)");
        require(api.size() == 1 && api[0].batch == 1 && api[0].width == 7, "bad forced API draft");
        auto cold = plan(R"("resident":256,"speculative":"dfly")");
        require(!cold.empty() && cold[0].chunk == 256 && cold[0].workspace > a[0].workspace,
                "draft cold pages or resident cap missing");
        auto plain = plan(R"("speculative":"off","concurrency":1)");
        require(!plain.empty() && plain[0].kv < a[0].kv && plain[0].draft == 0 && !has(plain[0], "--dfly"),
                "unexpected draft allocation");
        for (auto method : {"mtp", "dflash2", "dspark"}) {
            bool rejected = false;
            try {
                plan(string("\"speculative\":\"") + method + "\"");
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            require(rejected, "foreign draft method accepted");
        }
        auto b = plan(R"("concurrency":4,"kv":"fp8","resident":512)");
        require(!b.empty() && b[0].batch == 4 && b[0].dtype == "fp8" && !b[0].width && b[0].chunk <= 512 &&
                    !has(b[0], "--mla") && !has(b[0], "--spread"),
                "bad batch plan");
        auto c = plan(R"("cards":2,"parallel":"pp","offload":"deny")");
        require(!c.empty() && !c[0].hybrid && c[0].parallel == "pp", "bad PP plan");
        require(plan(R"("offload":"deny")").empty(), "GPU budget ignored");
        require(plan(R"("engram":"cpu")").empty(), "CPU budget ignored");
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
