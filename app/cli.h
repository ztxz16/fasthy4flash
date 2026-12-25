#pragma once
#include "fasthy4flash.h"
#include "metadata.h"
#include "scheduler.h"
#include "weights.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <random>
#include <sstream>
#include <chrono>
#include <rapidjson/writer.h>
#include <rapidjson/stringbuffer.h>
namespace hy {
using std::string;
using std::vector;
inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline string json(std::string_view s) {
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer, rapidjson::UTF8<>, rapidjson::UTF8<>, rapidjson::CrtAllocator,
                      rapidjson::kWriteValidateEncodingFlag>
        writer(buffer);
    // A length limit may stop in the middle of a multibyte UTF-8 token.
    for (int left = 0; left <= 3 && size_t(left) <= s.size(); ++left) {
        buffer.Clear();
        writer.Reset(buffer);
        if (writer.String(s.data() ? s.data() : "", s.size() - left))
            return {buffer.GetString(), buffer.GetSize()};
    }
    return "\"\"";
}
struct Request {
    string name = "chat", prompt, system, raw, image;
    vector<int> ids;
    vector<std::pair<string, string>> messages;
    int maxTokens = 64, k = 0, seed = 42;
    float temperature = 0, p = 1;
    bool ignoreEos = false, think = false, timings = false;
};
inline Request parse(const meta::Value &doc, Request r) {
    using namespace meta;
    require(doc.IsObject(), "Expected JSON object");
    if (doc.HasMember("timings")) {
        require(doc["timings"].IsBool(), "Expected boolean timings");
        r.timings = doc["timings"].GetBool();
    }
    if (doc.HasMember("name"))
        r.name = string(text(doc["name"]));
    if (doc.HasMember("max_tokens"))
        r.maxTokens = integer(doc["max_tokens"]);
    if (doc.HasMember("seed"))
        r.seed = integer(doc["seed"]);
    if (doc.HasMember("top_k"))
        r.k = integer(doc["top_k"]);
    for (auto name : {"temperature", "top_p", "frequency_penalty", "presence_penalty"}) {
        if (!doc.HasMember(name))
            continue;
        require(doc[name].IsNumber(), "Expected numeric sampling value");
        double v = doc[name].GetDouble();
        if (string(name) == "temperature")
            r.temperature = v;
        else if (string(name) == "top_p")
            r.p = v;
        else
            require(v == 0, "Unsupported penalty");
    }
    if (doc.HasMember("reasoning_effort")) {
        auto s = text(doc["reasoning_effort"]);
        require(s == "no_think" || s == "high", "Expected no_think or high");
        r.think = s == "high";
    }
    require(int(doc.HasMember("prompt")) + doc.HasMember("raw") + doc.HasMember("ids") +
                    doc.HasMember("messages") ==
                1,
            "Set one of prompt/raw/ids/messages");
    if (doc.HasMember("prompt"))
        r.prompt = string(text(doc["prompt"]));
    if (doc.HasMember("raw"))
        r.raw = string(text(doc["raw"]));
    if (doc.HasMember("ids"))
        for (auto &id : array(doc["ids"]))
            r.ids.push_back(integer(id));
    if (doc.HasMember("ids"))
        require(!r.ids.empty(), "Empty token list");
    if (doc.HasMember("messages")) {
        for (auto &m : array(doc["messages"])) {
            auto role = text(field(m, "role"));
            const auto &body = field(m, "content");
            string content;
            if (body.IsArray()) {
                for (auto &part : array(body)) {
                    auto type = text(field(part, "type"));
                    if (type == "text")
                        content += text(field(part, "text"));
                    else {
                        require(type == "image_url" && role == "user" && content.empty() && r.image.empty() &&
                                    r.messages.empty(),
                                "Expected one image before the first user text");
                        r.image = string(text(field(field(part, "image_url"), "url")));
                        require(r.image.rfind("data:image/", 0) == 0, "Expected inline image data");
                    }
                }
            } else
                content = string(text(body));
            if (role == "system" && r.messages.empty() && r.system.empty())
                r.system = content;
            else {
                require(role == (r.messages.size() % 2 ? "assistant" : "user"),
                        "Expected alternating user and assistant");
                r.messages.emplace_back(role, content);
            }
        }
        require(r.messages.size() % 2 == 1, "Expected final user message");
    }
    return r;
}
Image loadImage(const string &source);
inline vector<int> encode(const Request &r, Tokenizer &tok, const Image *image = nullptr,
                          int *first = nullptr) {
    if (!r.ids.empty())
        return r.ids;
    vector<int> ids;
    auto add = [&](const string &s, bool special = false) {
        if (s.empty())
            return;
        auto count = ids.size();
        ids.resize(count + s.size());
        int n = tok.encode(s, ids.data() + count, s.size(), special);
        require(n >= 0, "Tokenizer failed");
        ids.resize(count + n);
    };
    if (!r.raw.empty())
        add(r.raw, true);
    else {
        auto role = [&](const string &s) {
            ids.push_back(120000);
            add(s);
            ids.push_back(120001);
        };
        bool inserted = false;
        auto msg = [&](const string &type, const string &s) {
            role(type);
            if (image && !inserted && type == "user") {
                ids.push_back(120118);
                if (first)
                    *first = ids.size();
                ids.insert(ids.end(), image->tokens(), 120120);
                ids.push_back(120119);
                inserted = true;
            }
            if (type == "assistant") {
                ids.push_back(120029);
                ids.push_back(120030);
            }
            add(s);
            ids.push_back(120025);
        };
        role("system");
        add(r.system);
        ids.push_back(120039);
        add(r.think ? "reasoning_effort:high" : "reasoning_effort:no_think");
        ids.push_back(120025);
        if (r.messages.empty())
            msg("user", r.prompt);
        else
            for (auto &[type, s] : r.messages)
                msg(type, s);
        role("assistant");
        ids.push_back(120029);
        if (!r.think)
            ids.push_back(120030);
    }
    return ids;
}
struct Output {
    string text, thinking;
    vector<int> ids;
    int input = 0, cached = 0, rounds = 0, verify = 0, draft = 0, accepted = 0;
    double roundSeconds = 0, draftSeconds = 0;
    static constexpr int history = 4096;
    vector<std::pair<double, double>> steps;
    void record(double seconds, double draftTime, bool trace) {
        roundSeconds += seconds;
        draftSeconds += draftTime;
        if (trace) {
            auto values = std::make_pair((seconds - draftTime) * 1000, draftTime * 1000);
            if (int(steps.size()) < history)
                steps.push_back(values);
            else
                steps[rounds % history] = values;
        }
        ++rounds;
    }
    double ttft = 0, tps = 0;
    bool eos = false;
};
struct Sampler {
    std::mt19937 rng;
    vector<float> logits;
    vector<int> ranks;
    explicit Sampler(const Request &r)
        : rng(r.seed), logits(r.temperature > 0 ? Vocab : 0), ranks(logits.size()) {}
    int choose(const Request &r, int greedy) {
        if (!r.temperature)
            return greedy;
        std::iota(ranks.begin(), ranks.end(), 0);
        int size = r.k ? r.k : Vocab;
        if (r.k || r.p < 1)
            std::partial_sort(ranks.begin(), ranks.begin() + size, ranks.end(),
                              [&](int a, int b) { return logits[a] > logits[b]; });
        float top = logits[greedy];
        double sum = 0;
        for (int i = 0; i < size; ++i) {
            auto &v = logits[ranks[i]];
            v = std::exp((v - top) / r.temperature);
            sum += v;
        }
        if (r.p < 1) {
            double goal = sum * r.p;
            sum = 0;
            int k = 0;
            while (k < size && sum < goal)
                sum += logits[ranks[k++]];
            size = k;
        }
        double value = std::generate_canonical<double, 32>(rng) * sum;
        for (int i = 0; i < size; ++i)
            if ((value -= logits[ranks[i]]) <= 0)
                return ranks[i];
        return ranks[size - 1];
    }
};
// Short per-request calibration. Account for useful tokens, including the
// target correction. A low-yield stretch temporarily returns to single-step
// evaluation and rechecks later without carrying state across clients.
struct DraftPolicy {
    int warm = 4, skip = 0, samples = 0, tokens = 0;
    double base = 0, elapsed = 0;
    bool tryDraft() const { return warm == 0 && skip == 0; }
    void record(bool draft, int n, double seconds) {
        if (!draft) {
            if (warm) {
                base += seconds / 4;
                --warm;
            } else {
                base += .125 * (seconds - base);
                if (skip)
                    --skip;
            }
            return;
        }
        elapsed += seconds;
        tokens += n;
        if (++samples == 8) {
            if (elapsed > base * tokens * 1.02)
                skip = 16;
            samples = tokens = 0;
            elapsed = 0;
        }
    }
};
using Stream = std::function<void(std::string_view, bool)>;
inline Output generate(Scheduler &scheduler, Tokenizer &tok, const Options &opt, const Request &r,
                       const Stream &emit = {}) {
    Scheduler::Lease slot(scheduler);
    Image image;
    int firstToken = 0;
    if (!r.image.empty()) {
        require(opt.vision && r.raw.empty() && r.ids.empty(), "Use --vision and a chat prompt for images");
        image = loadImage(r.image);
    }
    auto ids =
        slot.exclusive([&](Engine &) { return encode(r, tok, image.width ? &image : nullptr, &firstToken); });
    require(!ids.empty() && r.maxTokens > 0 && ids.size() + r.maxTokens - 1 <= size_t(opt.context),
            "Context exceeded");
    require(r.temperature >= 0 && r.temperature <= 2 && r.k >= 0 && r.k <= Vocab && r.p > 0 && r.p <= 1,
            "Invalid sampling parameters");
    Output out;
    if (r.timings)
        out.steps.reserve(std::min(r.maxTokens, Output::history));
    out.input = ids.size();
    Sampler sample(r);
    auto *logits = sample.logits.empty() ? nullptr : sample.logits.data();
    double t = now();
    int id = sample.choose(r, slot.exclusive([&](Engine &engine) {
        if (opt.history)
            return engine.prefill(ids.data(), ids.size(), out.cached, logits);
        engine.reset();
        if (image.width)
            engine.setImage(image, firstToken);
        return engine.append(ids.data(), ids.size(), logits);
    }));
    double first = now();
    out.ttft = first - t;
    DraftPolicy policy;
    bool reasoning = r.think;
    int block[8], n = 0, pos = 0;
    for (int i = 0; i < r.maxTokens; ++i) {
        if (i) {
            if (pos == n) {
                int drafts = 0;
                bool autoMode = opt.automatic && opt.dfly && r.temperature == 0;
                bool useDraft = opt.dfly && r.temperature == 0 && r.maxTokens - i >= 2 &&
                                ids.size() + i - 1 + opt.dfly < size_t(opt.context) &&
                                (!autoMode || policy.tryDraft());
                double start = now(), draftTime = 0;
                if (useDraft)
                    n = slot.exclusive([&](Engine &engine) {
                        return engine.speculate(id, r.maxTokens - i, block, drafts, &draftTime);
                    });
                else {
                    block[0] = sample.choose(r, slot.decode(id, logits));
                    n = 1;
                }
                double elapsed = now() - start;
                if (autoMode)
                    policy.record(useDraft, n, elapsed);
                out.record(elapsed, draftTime, r.timings && opt.batch == 1);
                out.verify += drafts > 0;
                out.draft += drafts;
                pos = 0;
            }
            id = block[pos++];
            if (pos < n)
                ++out.accepted;
        }
        out.ids.push_back(id);
        if (id == 120025 && !r.ignoreEos) {
            out.eos = true;
            break;
        }
        if (id == 120030 || id == 120029) {
            reasoning = id == 120029;
            continue;
        }
        auto piece = tok.piece(id);
        (reasoning ? out.thinking : out.text).append(piece);
        if (emit)
            emit(piece, reasoning);
    }
    out.tps = (out.ids.size() - 1) / std::max(now() - first, 1e-9);
    return out;
}
inline string list(const vector<int> &ids) {
    string s = "[";
    for (int v : ids) {
        if (s.size() > 1)
            s += ",";
        s += std::to_string(v);
    }
    return s + "]";
}
} // namespace hy
