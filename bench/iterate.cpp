#include "iteration.h"
#include "check.h"
#include "metadata.h"
#include <charconv>
#include <chrono>
#include <dlfcn.h>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <unistd.h>

using namespace hy;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
namespace {
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Copy to a unique inode. A relink must never truncate an executable
// mapping, and dlopen must not find a previous version under the same name.
struct Backend {
    void *handle;
    explicit Backend(const fs::path &lib) {
        std::string tmp = (lib.parent_path() / ".hy_iter_XXXXXX").string();
        int fd = mkstemp(tmp.data());
        if (fd < 0)
            throw std::runtime_error("Need a writable engine build directory");
        close(fd);
        try {
            fs::copy_file(lib, tmp, fs::copy_options::overwrite_existing);
            handle = dlopen(tmp.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!handle)
                throw std::runtime_error(dlerror());
        } catch (...) {
            unlink(tmp.c_str());
            throw;
        }
        unlink(tmp.c_str());
    }
    ~Backend() { dlclose(handle); }
    Backend(const Backend &) = delete;
    Backend &operator=(const Backend &) = delete;
    int run(Store &weights, const Options &opts, const Work &work) const {
        auto entry = reinterpret_cast<Iterate>(dlsym(handle, "hy4_iteration"));
        if (!entry)
            throw std::runtime_error("Rebuild with HY4_DEVELOPMENT=ON");
        return entry(HY4_LAYOUT, &weights, &opts, &work);
    }
};
// An input is a reproducible synthetic length or one existing suite row.
// Keep the parsed IDs in the host process until the backend returns.
void parseWork(const std::string &line, int context, Work &work, std::vector<int> &ids, std::string &dump) {
    std::istringstream parts(line);
    std::string prompt, unexpected;
    if (!(parts >> prompt >> work.steps >> work.runs) || ((parts >> dump) && (parts >> unexpected)))
        throw std::invalid_argument("Expected LENGTH|@FILE DECODE_STEPS REPEATS [LOGITS_FILE] or quit");
    if (prompt.front() == '@') {
        auto row = meta::load(prompt.substr(1));
        auto tokens = meta::array(meta::field(row, "ids"));
        require(tokens.Size() > 0 && tokens.Size() <= unsigned(context), "Invalid prompt length");
        for (auto &v : tokens) {
            int token = meta::integer(v);
            require(token >= 0 && token < Vocab, "Invalid prompt token");
            ids.push_back(token);
        }
        work.ids = ids.data();
        work.length = int(ids.size());
    } else {
        const char *end = prompt.data() + prompt.size();
        auto parsed = std::from_chars(prompt.data(), end, work.length);
        require(parsed.ec == std::errc() && parsed.ptr == end, "Invalid prompt length");
    }
    require(work.length >= 1 && work.length <= context && work.steps >= 0 &&
                work.steps <= context - work.length && work.runs > 0,
            "Invalid request shape");
    if (!dump.empty())
        work.dump = dump.c_str();
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc < 3 || argc > 8)
            throw std::invalid_argument(
                "Usage: hy_iter MODEL CACHE_GIB [THREADS [CHUNK [CONTEXT [native|off|flashinfer [KVMEM]]]]]");
        Options o;
        o.engram = Engram::Mmap;
        o.compactSliding = true;
        o.compactRewind = 32;
        o.cache = std::stod(argv[2]);
        o.threads = argc > 3 ? std::stoi(argv[3]) : 128;
        o.chunk = argc > 4 ? std::stoi(argv[4]) : 4096;
        o.context = argc > 5 ? std::stoi(argv[5]) : 65536;
        std::string mode = argc > 6 ? argv[6] : "native";
        if (mode == "native")
            o.mla = Mla::Native;
        else if (mode == "flashinfer")
            o.mla = Mla::FlashInfer;
        else
            require(mode == "off", "Unknown MLA backend");
        if (argc > 7)
            o.kvmem = std::stoi(argv[7]);
        require(o.cache >= 0 && o.cache <= 2048 && o.threads > 0 && o.threads <= 512 && o.chunk > 0 &&
                    o.chunk <= 16384 && o.context >= o.chunk && o.context <= 1048576 &&
                    (!o.kvmem || (o.kvmem >= o.chunk && o.kvmem <= o.context)),
                "Invalid resident configuration");
        auto lib = fs::canonical("/proc/self/exe").parent_path() / "engine" / "libhy4_engine.so";
        require(fs::is_regular_file(lib), "Build the hy4_engine target first");
        auto start = Clock::now();
        GPU(cudaSetDevice(0));
        Store weights(argv[1], o, 0, Layers);
        const Stats initial = weights.stats;
        std::cout << "RESIDENT load_s=" << elapsed(start) << " layout=" << HY4_LAYOUT << "\n" << std::flush;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty())
                continue;
            if (line == "quit")
                break;
            Work work{};
            std::vector<int> ids;
            std::string dump;
            try {
                parseWork(line, o.context, work, ids, dump);
            } catch (const std::exception &e) {
                std::cerr << "ERROR " << e.what() << "\n";
                continue;
            }
            weights.stats = initial;
            start = Clock::now();
            {
                Backend backend(lib);
                if (backend.run(weights, o, work))
                    return 1;
                GPU(cudaDeviceSynchronize());
            }
            std::cout << "DONE seconds=" << elapsed(start) << "\n" << std::flush;
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}