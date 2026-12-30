#include "cli.h"
#include "pool.h"
#include "launch_policy.h"
#include <iostream>
#include <future>
#include <sstream>
#include <cuda_profiler_api.h>
#include "check.h"
namespace hy {
void serve(Engine &, Tokenizer &, const Options &, int, std::string_view);
}

namespace {
using namespace hy;
void help() {
    std::cout << R"(fasthy4flash MODEL [options]
  --describe-json | --inspect-json MODEL | --plan-json MODEL | MODEL --hub --dry-run
  --prompt TEXT | --raw TEXT | --suite FILE   JSONL prompt/messages/raw/ids
  With no prompt, suite or port, read JSONL requests from stdin.
  --image PATH | --vision (enable up to 8 inline images per chat request)
  --max-tokens N --repeat N --no-eos --think --system TEXT --warm FILE
  --temperature F --top-p F --top-k N --seed N
  --context N --chunk N --batch N --history --kv bf16|fp8|fp4 --kvmem N --threads N --load-threads N --pp N --tp N --ep N --dp N --cache GiB[,GiB...] --engram cpu|mmap|disk|cuda
  --layers N --spread --exchange auto|off|N --host-mb MiB --device-mb MiB
  --gpu | --disk [--ssd-cache GiB] --no-graph --no-fast-prefill --cuda-profile --tokenize --port N
  --prefill-imma | --no-prefill-imma (default on for native INT4 on SM75, chunks >= 256 rows)
  --mla-query-block N (1: exact, 32/64/128/256: approximate shared SM75 prefill index)
  --mla off|native|flashinfer (native: BF16 or FP8 latent, flashinfer: BF16)
  --dfly N (0..7) --draft-model FILE --confidence auto|F (0..1) --model-name ID
)";
}
int run(int argc, char **argv) {
    fhlaunch::Args launch;
    if (launch.prepare<fhlaunch::HyFlash>(argc, argv))
        return 0;
    Options opt;
    Request req;
    string dir, suite, warm, modelName = fhlaunch::HyFlash::name;
    bool tokenize = false, profile = false, task = false, rawPrompt = false;
    int repeat = 1, port = 0, hostMB = 512;
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];
        auto value = [&]() {
            require(i + 1 < argc, "Missing value for " + arg);
            return string(argv[++i]);
        };
        auto real = [&]() {
            auto s = value();
            size_t end = 0;
            double v = std::stod(s, &end);
            require(end == s.size() && std::isfinite(v), "Bad value for " + arg);
            return v;
        };
        auto number = [&]() {
            double v = real();
            require(v >= 0 && v <= 2147483647 && v == int(v), "Invalid integer for " + arg);
            return int(v);
        };
        if (arg == "--help" || arg == "-h") {
            help();
            return 0;
        } else if (arg == "--version") {
            std::cout << "fasthy4flash " HY4_VERSION "\n";
            return 0;
        } else if (arg == "--batch")
            opt.batch = number();
        else if (arg == "--history")
            opt.history = true;
        else if (arg == "--image") {
            req.image = value();
            opt.vision = true;
        } else if (arg == "--vision")
            opt.vision = true;
        else if (arg == "--prompt") {
            req.prompt = value();
            task = true;
        } else if (arg == "--raw") {
            if (i + 1 == argc || std::string_view(argv[i + 1]).substr(0, 2) == "--")
                rawPrompt = true;
            else {
                req.raw = value();
                task = true;
            }
        } else if (arg == "--system")
            req.system = value();
        else if (arg == "--suite")
            suite = value();
        else if (arg == "--warm")
            warm = value();
        else if (arg == "--max-tokens")
            req.maxTokens = number();
        else if (arg == "--context")
            opt.context = number();
        else if (arg == "--chunk")
            opt.chunk = number();
        else if (arg == "--kvmem")
            opt.kvmem = number();
        else if (arg == "--mla") {
            string mode = value();
            require(mode == "off" || mode == "native" || mode == "flashinfer", "Invalid MLA backend");
            opt.mla = mode == "off" ? Mla::Off : mode == "native" ? Mla::Native : Mla::FlashInfer;
        } else if (arg == "--kv") {
            string dtype = value();
            require(dtype == "fp4" || dtype == "fp8" || dtype == "bf16", "Invalid KV precision");
            opt.kvBits = dtype == "fp4" ? 4 : dtype == "fp8" ? 8 : 16;
        } else if (arg == "--tp")
            opt.tp = number();
        else if (arg == "--dp")
            opt.dp = number();
        else if (arg == "--ep")
            opt.ep = number();
        else if (arg == "--load-threads")
            opt.loadThreads = number();
        else if (arg == "--pp")
            opt.pp = number();
        else if (arg == "--cache") {
            auto spec = value();
            std::istringstream values(spec);
            string item;
            require(!spec.empty() && spec.back() != ',', "Empty budget");
            while (std::getline(values, item, ',')) {
                size_t end = 0;
                double v = std::stod(item, &end);
                require(end == item.size() && v >= 0 && v <= 2048, "Invalid expert GiB");
                opt.deviceCache.push_back(v);
            }
            if (opt.deviceCache.size() == 1) {
                opt.cache = opt.deviceCache.front();
                opt.deviceCache.clear();
            }
        } else if (arg == "--host-mb") {
            hostMB = number();
            require(hostMB >= 1 && hostMB <= 2097152, "Invalid --host-mb");
        } else if (arg == "--device-mb")
            opt.deviceMB = number();
        else if (arg == "--threads")
            opt.threads = number();
        else if (arg == "--layers")
            opt.layers = number();
        else if (arg == "--spread")
            opt.spread = true;
        else if (arg == "--exchange") {
            string v = value();
            opt.adaptiveExchange = v == "auto";
            if (opt.adaptiveExchange)
                opt.exchange = 2;
            else if (v == "off")
                opt.exchange = 0;
            else {
                size_t end = 0;
                opt.exchange = std::stoi(v, &end);
                require(end == v.size() && opt.exchange >= 0 && opt.exchange <= Experts,
                        "Invalid exchange limit");
            }
        } else if (arg == "--dfly")
            opt.dfly = number();
        else if (arg == "--draft-model")
            opt.draftModel = value();
        else if (arg == "--confidence") {
            if (i + 1 < argc && string(argv[i + 1]) == "auto") {
                ++i;
                opt.automatic = true;
            } else {
                opt.confidence = real();
                opt.automatic = false;
            }
        } else if (arg == "--model-name") {
            modelName = value();
            require(!modelName.empty() && modelName.size() <= 160 &&
                        modelName.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                                                    "0123456789_./-") == string::npos,
                    "Invalid model name");
        } else if (arg == "--port") {
            port = number();
            require(port > 0 && port < 65536, "Invalid port");
        } else if (arg == "--repeat")
            repeat = number();
        else if (arg == "--temperature")
            req.temperature = real();
        else if (arg == "--top-k")
            req.k = number();
        else if (arg == "--top-p")
            req.p = real();
        else if (arg == "--seed")
            req.seed = number();
        else if (arg == "--engram") {
            auto mode = value();
            if (mode == "cpu")
                opt.engram = Engram::Cpu;
            else if (mode == "mmap")
                opt.engram = Engram::Mmap;
            else if (mode == "disk")
                opt.engram = Engram::Disk;
            else if (mode == "cuda")
                opt.engram = Engram::Cuda;
            else
                throw std::invalid_argument("Expected cpu, mmap, disk or cuda");
        } else if (arg == "--gpu")
            opt.gpu = true;
        else if (arg == "--disk")
            opt.disk = true;
        else if (arg == "--ssd-cache") {
            opt.ssdCache = real();
            require(opt.ssdCache > 0 && opt.ssdCache <= 2048, "Invalid SSD cache size");
            opt.disk = true;
        } else if (arg == "--no-fast-prefill")
            opt.fastPrefill = false;
        else if (arg == "--prefill-imma" || arg == "--no-prefill-imma")
            opt.immaPrefill = arg == "--prefill-imma";
        else if (arg == "--mla-query-block")
            opt.mlaQueryBlock = number();
        else if (arg == "--no-graph")
            opt.graph = false;
        else if (arg == "--think")
            req.think = true;
        else if (arg == "--no-eos")
            req.ignoreEos = true;
        else if (arg == "--cuda-profile")
            profile = true;
        else if (arg == "--tokenize")
            tokenize = true;
        else if (!arg.empty() && arg[0] != '-' && dir.empty())
            dir = arg;
        else
            throw std::invalid_argument("Unknown argument " + arg);
    }
    require(!dir.empty() && repeat > 0, "Missing model path or invalid repeat");
    const bool plannedPair = !launch.storage.empty() && opt.ep == 2 && opt.adaptiveExchange;
    opt.compactSliding = !opt.history || plannedPair;
    opt.compactRewind = opt.history ? fhlaunch::HyFlash::historyReserve : fhlaunch::HyFlash::slidingReserve;
    if (plannedPair)
        std::cerr << "PLAN tp=" << opt.tp << " ep=" << opt.ep << " exchange=auto chunk=" << opt.chunk
                  << " history=" << opt.history << " rewind=" << std::min(opt.chunk, opt.compactRewind) << '\n';
    require(!opt.gpu || (!opt.disk && opt.cache < 0 && opt.deviceCache.empty()),
            "--gpu conflicts with --cache and --disk");
    if (rawPrompt) {
        require(!req.prompt.empty() && req.raw.empty(), "--raw requires a prompt");
        req.raw.swap(req.prompt);
    }
    require(req.raw.empty() || req.prompt.empty(), "Choose --raw or --prompt");
    require(!task || suite.empty(), "Choose a prompt or --suite");
    bool interactive = !task && !port && suite.empty() && req.image.empty();
    require(!interactive || repeat == 1, "Use --suite to repeat requests");
    auto read = [&](const string &file) {
        vector<Request> requests;
        std::ifstream in(file);
        require(bool(in), "Cannot open " + file);
        string line;
        while (std::getline(in, line))
            if (!line.empty())
                requests.push_back(parse(meta::parse(line), req));
        require(!requests.empty(), "Empty suite");
        return requests;
    };
    auto tests = suite.empty() ? vector<Request>{req} : read(suite);
    double start = now();
    Tokenizer tok(dir.c_str());
    if (tokenize) {
        auto show = [&](const Request &r) { std::cout << list(encode(r, tok, imagesFor(r))) << std::endl; };
        if (interactive) {
            string line;
            while (std::getline(std::cin, line))
                if (!line.empty())
                    show(parse(meta::parse(line), req));
        } else
            for (auto &r : tests)
                show(r);
        return 0;
    }
    require(!port || req.image.empty(), "Use --vision in server mode");
    Engine engine(dir, opt);
    double load = now() - start;
    int id = 120000;
    engine.append(&id, 1);
    engine.reset();
    std::cerr << "READY load=" << load << " warm=" << now() - start - load
              << " verify_graphs=" << engine.stats().graphs << std::endl;
    Scheduler scheduler(engine, opt.batch);
    if (!warm.empty())
        for (auto &r : read(warm)) {
            auto out = generate(scheduler, tok, opt, r);
            std::cerr << "WARM in=" << out.input << " out=" << out.ids.size() << " cached=" << out.cached
                      << " ttft=" << out.ttft << std::endl;
        }
    pool::seal(hostMB);
    struct ReportMemory {
        ~ReportMemory() {
            std::fprintf(stderr, "MEMORY host_slab_mib=%.2f peak_mib=%.2f\n", pool::committed() / 1048576.,
                         pool::peak() / 1048576.);
        }
    } reportMemory;
    std::cerr << "SEALED host_mib=" << hostMB << " graphs=" << engine.stats().graphs << " batch=" << opt.batch
              << " context=" << opt.context << std::endl;
    if (port) {
        serve(engine, tok, opt, port, modelName);
        return 0;
    }
    uint64_t sequence = 0;
    auto report = [&](const Request &r, const Output &o) {
        auto calls = o.toolCalls(r, ++sequence);
        size_t textOffset = 0;
        std::cout << "RESULT {\"name\":" << json(r.name) << ",\"in\":" << o.input << ",\"out\":" << o.ids.size()
                  << ",\"ttft\":" << o.ttft
                  << ",\"prefill_tps\":" << (o.input - o.cached) / std::max(1e-9, o.ttft)
                  << ",\"tps\":" << o.tps << ",\"verify_graphs\":" << engine.stats().graphs
                  << ",\"cached\":" << o.cached << ",\"exchanged\":" << engine.stats().exchanged
                  << ",\"expert_hits\":" << engine.stats().hits
                  << ",\"expert_lookups\":" << engine.stats().lookups << ",\"rounds\":" << o.rounds
                  << ",\"verify\":" << o.verify << ",\"draft\":" << o.draft << ",\"accepted\":" << o.accepted;
        if (opt.batch == 1) {
            double ms = 1000. / std::max(1, o.rounds);
            std::cout << ",\"round_ms\":" << ms * o.roundSeconds
                      << ",\"target_ms\":" << ms * (o.roundSeconds - o.draftSeconds)
                      << ",\"draft_ms\":" << ms * o.draftSeconds
                      << ",\"wall_round_ms\":" << (o.tps ? ms * (o.ids.size() - 1) / o.tps : 0);
            if (r.timings) {
                int offset = o.rounds - int(o.steps.size());
                std::cout << ",\"steps_offset\":" << offset << ",\"steps_ms\":[";
                for (int j = offset; j < o.rounds; ++j) {
                    auto xy = o.steps[j % Output::history];
                    std::cout << (j == offset ? "" : ",") << "[" << xy.first << "," << xy.second << "]";
                }
                std::cout << "]";
            }
        }
        std::cout << chat::toolField(calls) << probabilities(tok, o.scores, !r.raw.empty(), textOffset);
        std::cout << ",\"ids\":" << list(o.ids) << ",\"text\":" << json(o.text)
                  << ",\"reasoning\":" << json(o.thinking) << ",\"finish_reason\":" << o.finishReason(calls)
                  << "}" << std::endl;
    };
    if (interactive) {
        string line;
        while (std::getline(std::cin, line)) {
            if (line.empty())
                continue;
            try {
                auto r = parse(meta::parse(line), req);
                if (profile)
                    GPU(cudaProfilerStart());
                report(r, generate(scheduler, tok, opt, r));
                if (profile)
                    GPU(cudaProfilerStop());
            } catch (const std::exception &e) {
                if (profile)
                    cudaProfilerStop();
                std::cout << "ERROR {\"message\":" << json(e.what()) << "}" << std::endl;
            }
        }
        return 0;
    }
    for (int n = 0; n < repeat; n++)
        for (size_t i = 0; i < tests.size(); i += opt.batch) {
            int count = std::min<size_t>(opt.batch, tests.size() - i);
            if (profile)
                GPU(cudaProfilerStart());
            if (count == 1)
                report(tests[i], generate(scheduler, tok, opt, tests[i]));
            else {
                vector<std::future<Output>> futures;
                double t = now();
                auto before = engine.stats();
                for (int k = 0; k < count; ++k)
                    futures.emplace_back(std::async(
                        std::launch::async, [&, k] { return generate(scheduler, tok, opt, tests[i + k]); }));
                vector<Output> outputs;
                int generated = 0;
                for (auto &f : futures) {
                    outputs.push_back(f.get());
                    generated += outputs.back().ids.size();
                }
                double elapsed = now() - t;
                auto after = engine.stats();
                for (int k = 0; k < count; ++k)
                    report(tests[i + k], outputs[k]);
                std::cout << "BATCH size=" << count << " rows=" << after.batchRows - before.batchRows
                          << " steps=" << after.batches - before.batches << " tokens=" << generated
                          << " seconds=" << elapsed << " e2e_tps=" << generated / elapsed << std::endl;
            }
            if (profile)
                GPU(cudaProfilerStop());
        }
    return 0;
}
} // namespace
int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << "fasthy4flash: " << e.what() << "\n";
        return 1;
    }
}
