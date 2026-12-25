#include "iteration.h"
#include "probe.h"

namespace hy {
struct Iteration {
    static void run(Store &store, const Options &options, const Work &work) {
        const auto start = Clock::now();
        Engine engine("", options, &store);
        benchmark(engine, start, work.length, work.steps, work.runs, work.dump, work.ids);
    }
};
} // namespace hy

// Only built in development mode. Never let an exception or object from
// the reloadable library outlive its CUDA kernels, callbacks and graphs.
extern "C" int hy4_iteration(const char *layout, hy::Store *store, const hy::Options *opts,
                             const hy::Work *work) {
    try {
        hy::require(std::string_view(layout) == HY4_LAYOUT, "Resident layout changed. Restart hy_iter.");
        hy::Iteration::run(*store, *opts, *work);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}