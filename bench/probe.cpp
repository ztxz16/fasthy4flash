#include "probe.h"
using namespace hy;
int main(int argc, char **argv) {
    try {
        if (argc < 4 || argc > 11)
            throw std::invalid_argument("hy_probe MODEL PROMPT_LENGTH STEPS [THREADS [CACHE_GIB [CHUNK [GRAPH "
                                        "[REPEATS [LOGITS_FILE [MLA]]]]]]]");
        Options o;
        o.compactSliding = true;
        o.compactRewind = 32;
        o.engram = Engram::Mmap;
        int length = std::stoi(argv[2]), steps = std::stoi(argv[3]);
        if (argc > 4)
            o.threads = std::stoi(argv[4]);
        if (argc > 5)
            o.cache = std::stod(argv[5]);
        if (argc > 6)
            o.chunk = std::stoi(argv[6]);
        if (argc > 7)
            o.graph = std::stoi(argv[7]);
        if (argc > 10) {
            std::string mode(argv[10]);
            if (mode == "native")
                o.mla = Mla::Native;
            else if (mode == "flashinfer")
                o.mla = Mla::FlashInfer;
            else if (mode != "off")
                throw std::invalid_argument("Invalid MLA backend");
        }
        int runs = argc > 8 ? std::stoi(argv[8]) : 2;
        if (length <= 0 || length > 65536 || steps < 0 || steps > 32768 || runs <= 0)
            throw std::invalid_argument("Bad benchmark shape");
        o.context = std::max(4096, length + steps);
        auto start = Clock::now();
        Engine e(argv[1], o);
        benchmark(e, start, length, steps, runs, argc > 9 ? argv[9] : nullptr);
        return 0;
    } catch (std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
