// Compare serial CLI --suite / --repeat runs. The first suite is the
// token reference. Do not average per-request rates for aggregate throughput.
#include "metadata.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace hy::meta;
using std::string;
using std::vector;
struct Case {
    string name;
    int input;
    vector<int> ids;
};
double median(vector<double> times) {
    std::sort(times.begin(), times.end());
    return .5 * (times[(times.size() - 1) / 2] + times[times.size() / 2]);
}
void analyze(const char *path, int size, vector<Case> &reference) {
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("Cannot open log");
    vector<double> rates, wall;
    string line;
    int requests = 0;
    long long drafts = 0, hits = 0, tokens = 0;
    double decode = 0, prefill = 0;
    while (std::getline(file, line)) {
        if (line.rfind("BATCH ", 0) == 0)
            throw std::runtime_error("Use BATCH e2e_tps for simultaneous requests");
        if (line.rfind("RESULT ", 0) != 0)
            continue;
        auto row = parse(std::string_view(line).substr(7));
        Case sample{string(text(field(row, "name"))), integer(field(row, "in")), {}};
        for (auto &id : array(field(row, "ids")))
            sample.ids.push_back(integer(id));
        int n = integer(field(row, "out"));
        if (n < 1 || n != int(sample.ids.size()))
            throw std::runtime_error("Invalid output length");
        int i = requests % size;
        if (int(reference.size()) < size)
            reference.push_back(sample);
        else if (reference[i].name != sample.name || reference[i].input != sample.input ||
                 reference[i].ids != sample.ids)
            throw std::runtime_error("Input size, case order or token mismatch for " + sample.name + " in " +
                                     path);
        auto number = [&](const char *key) {
            auto &value = field(row, key);
            if (!value.IsNumber() || value.GetDouble() < 0)
                throw std::runtime_error("Invalid timing");
            return value.GetDouble();
        };
        auto rate = number("tps");
        if (n > 1 && rate <= 0)
            throw std::runtime_error("Missing decode rate");
        if (n > 1)
            decode += (n - 1) / rate;
        prefill += number("ttft");
        tokens += n - 1;
        hits += integer(field(row, "accepted"));
        drafts += integer(field(row, "draft"));
        if (++requests % size == 0) {
            if (decode <= 0)
                throw std::runtime_error("No decode steps");
            rates.push_back(tokens / decode);
            wall.push_back((tokens + size) / (decode + prefill));
            tokens = 0;
            decode = prefill = 0;
        }
    }
    if (rates.empty() || requests % size)
        throw std::runtime_error("Incomplete suite");
    std::printf("%s runs=%zu requests=%d decode=%.2f e2e=%.2f accepted=%lld draft=%lld\n", path, rates.size(),
                requests, median(rates), median(wall), hits, drafts);
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc < 3)
            throw std::runtime_error("Usage: hy_summary CASES_PER_RUN LOG [LOG ...]");
        int size = std::stoi(argv[1]);
        if (size < 1)
            throw std::invalid_argument("Invalid number of cases");
        vector<Case> ref;
        for (int i = 2; i < argc; ++i)
            analyze(argv[i], size, ref);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
