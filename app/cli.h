#pragma once
#include "fasthy4flash.h"
#include "metadata.h"
#include "scheduler.h"
#include "chat.h"
#include "weights.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <random>
#include <chrono>
#include <rapidjson/writer.h>
#include <rapidjson/stringbuffer.h>
namespace hy {
using std::string;
using std::vector;
namespace chat {
// Shared by prompt construction, logprobs and the output parser.
inline constexpr int EndTurn = 120025, ThinkBegin = 120029, ThinkEnd = 120030;
inline constexpr int CallBegin = 120033, CallsBegin = 120035, CallsEnd = 120036;
} // namespace chat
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
Image loadImage(const string &source);
inline vector<Image> imagesFor(const Request &r) {
    vector<Image> images;
    if (!r.image.empty())
        images.emplace_back(loadImage(r.image));
    size_t total = 0;
    for (auto &url : r.images) {
        images.emplace_back(loadImage(url));
        total += images.back().tokens();
        require(total <= 8192, "Image tokens exceed visual workspace");
    }
    return images;
}
inline vector<int> encode(const Request &r, Tokenizer &tok, const vector<Image> &images = {},
                          vector<int> *positions = nullptr) {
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
        size_t imageIndex = 0;
        auto insert = [&] {
            require(imageIndex < images.size(), "Missing inline image");
            ids.push_back(120118);
            if (positions)
                positions->push_back(int(ids.size()));
            ids.insert(ids.end(), images[imageIndex++].tokens(), 120120);
            ids.push_back(120119);
        };
        role("system");
        auto preamble = r.tools.prompt();
        if (!preamble.empty())
            add(preamble + (r.system.empty() ? "" : "\n\n"), true);
        add(r.system);
        ids.push_back(120039);
        add(r.think ? "reasoning_effort:high" : "reasoning_effort:no_think");
        ids.push_back(chat::EndTurn);
        if (r.messages.empty()) {
            role("user");
            if (!images.empty())
                insert();
            add(r.prompt);
            ids.push_back(chat::EndTurn);
        } else {
            size_t last = 0;
            for (size_t i = 0; i < r.messages.size(); ++i)
                if (r.messages[i].role == "user")
                    last = i;
            for (size_t i = 0; i < r.messages.size(); ++i) {
                auto &t = r.messages[i];
                role(t.role);
                if (t.role == "assistant") {
                    ids.push_back(chat::ThinkBegin);
                    if (r.think && (r.preserve || i > last))
                        add(t.reasoning);
                    ids.push_back(chat::ThinkEnd);
                }
                if (!r.image.empty() && t.role == "user" && !imageIndex)
                    insert();
                for (size_t j = 0; j < t.parts.size(); ++j) {
                    if (j)
                        insert();
                    add(t.parts[j], t.role == "tool");
                }
                add(t.calls, true);
                ids.push_back(chat::EndTurn);
            }
        }
        require(imageIndex == images.size(), "Unplaced chat image");
        role("assistant");
        ids.push_back(chat::ThinkBegin);
        if (!r.think)
            ids.push_back(chat::ThinkEnd);
        if (r.tools.required) {
            ids.push_back(chat::CallsBegin);
            if (!r.tools.forced.empty()) {
                ids.push_back(chat::CallBegin);
                add(r.tools.forced);
            }
        }
    }
    return ids;
}
struct Score {
    int id;
    float logp;
    vector<std::pair<int, float>> top;
};
inline string probabilities(const Tokenizer &tok, const vector<Score> &scores, bool plain, size_t &offset) {
    if (scores.empty())
        return {};
    auto number = [](float p) { return std::to_string(std::isfinite(p) ? p : -9999.f); };
    auto detail = [&](int id, float p) {
        auto piece = tok.piece(id);
        string bytes;
        for (unsigned char b : piece) {
            if (!bytes.empty())
                bytes += ",";
            bytes += std::to_string(b);
        }
        return "{\"token\":" + json(piece) + ",\"logprob\":" + number(p) + ",\"bytes\":[" + bytes + "]";
    };
    string tokens, logp, top, positions, content;
    for (auto &entry : scores) {
        if (!plain) {
            if (!content.empty())
                content += ",";
            content += detail(entry.id, entry.logp) + ",\"top_logprobs\":[";
            bool comma = false;
            for (auto [id, p] : entry.top) {
                if (comma)
                    content += ",";
                content += detail(id, p) + "}";
                comma = true;
            }
            content += "]}";
        } else {
            auto piece = tok.piece(entry.id);
            if (!tokens.empty()) {
                tokens += ",";
                logp += ",";
                top += ",";
                positions += ",";
            }
            positions += std::to_string(offset);
            for (unsigned char c : piece)
                offset += (c & 192) != 128;
            tokens += json(piece);
            logp += number(entry.logp);
            top += "{";
            bool comma = false;
            for (auto [id, p] : entry.top) {
                if (comma)
                    top += ",";
                top += json(tok.piece(id)) + ":" + number(p);
                comma = true;
            }
            top += "}";
        }
    }
    if (!plain)
        return ",\"logprobs\":{\"content\":[" + content + "]}";
    return ",\"logprobs\":{\"tokens\":[" + tokens + "],\"token_logprobs\":[" + logp + "],\"top_logprobs\":[" +
           top + "],\"text_offset\":[" + positions + "]}";
}
struct Output {
    vector<Score> scores;
    string text, thinking, toolText;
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
    vector<chat::Call> toolCalls(const Request &r, uint64_t sequence) const {
        if (toolText.empty() || !eos)
            return {};
        return chat::decode(toolText, r.tools, "call_" + std::to_string(sequence));
    }
    string finishReason(const vector<chat::Call> &calls) const {
        return json(!calls.empty() ? "tool_calls" : eos ? "stop" : "length");
    }
};
struct Sampler {
    std::mt19937 rng;
    vector<float> logits;
    vector<int> ranks;
    explicit Sampler(const Request &r)
        : rng(r.seed), logits(r.temperature > 0 || r.grammar || r.topLogs >= 0 ? Vocab : 0),
          ranks(logits.size()) {}
    int constrain(int greedy, const Tokenizer &tok, const chat::Grammar &g, const string &current) {
        string candidate = current;
        auto valid = [&](int i) {
            auto piece = tok.piece(i);
            if (piece.empty() || i >= 120000)
                return false;
            candidate.resize(current.size());
            candidate.append(piece);
            return g.test(candidate) != chat::Grammar::Bad;
        };
        if (valid(greedy))
            return greedy;
        std::iota(ranks.begin(), ranks.end(), 0);
        auto below = [&](int a, int b) { return logits[a] < logits[b]; };
        std::make_heap(ranks.begin(), ranks.end(), below);
        for (auto end = ranks.end(); end != ranks.begin(); --end) {
            if (valid(ranks.front()))
                return ranks.front();
            std::pop_heap(ranks.begin(), end, below);
        }
        throw std::runtime_error("No valid JSON token");
    }
    int choose(const Request &r, int greedy, Tokenizer &tok, Output &out) {
        if (r.grammar)
            return constrain(greedy, tok, *r.grammar, out.text);
        if (r.topLogs < 0)
            return sample(r, greedy);
        // Return log probabilities from the unmodified target distribution.
        double total = 0;
        for (float v : logits)
            total += std::exp(double(v) - logits[greedy]);
        double z = std::log(total) + logits[greedy];
        std::iota(ranks.begin(), ranks.end(), 0);
        std::partial_sort(ranks.begin(), ranks.begin() + r.topLogs, ranks.end(),
                          [&](int a, int b) { return logits[a] > logits[b]; });
        Score score{};
        for (int j = 0; j < r.topLogs; ++j)
            score.top.emplace_back(ranks[j], float(logits[ranks[j]] - z));
        // Sampling mutates logits, so preserve the selected logit when needed.
        if (r.temperature)
            original = logits;
        int id = sample(r, greedy);
        score.id = id;
        score.logp = float((r.temperature ? original : logits)[id] - z);
        if (id != chat::EndTurn && id != chat::ThinkBegin && id != chat::ThinkEnd)
            out.scores.push_back(std::move(score));
        return id;
    }
    vector<float> original;
    int sample(const Request &r, int greedy) {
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
using Stream = std::function<void(std::string_view, bool, const Score *)>;
inline Output generate(Scheduler &scheduler, Tokenizer &tok, const Options &opt, const Request &r,
                       const Stream &emit = {}) {
    Scheduler::Lease slot(scheduler);
    require((r.image.empty() && r.images.empty()) || (opt.vision && r.raw.empty() && r.ids.empty()),
            "Use --vision and a chat prompt for images");
    auto images = imagesFor(r);
    vector<int> positions;
    auto ids = slot.exclusive([&](Engine &) { return encode(r, tok, images, &positions); });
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
        for (size_t i = 0; i < images.size(); ++i)
            engine.setImage(images[i], positions[i]);
        return engine.append(ids.data(), ids.size(), logits);
    }),
                           tok, out);
    double first = now();
    out.ttft = first - t;
    DraftPolicy policy;
    bool reasoning = r.think;
    if (r.tools.required) {
        out.toolText = "<tool_calls:opensource>";
        if (!r.tools.forced.empty())
            out.toolText += "<tool_call:opensource>" + r.tools.forced;
    }
    size_t sent = 0;
    auto flushText = [&] {
        if (emit && sent < out.text.size())
            emit(std::string_view(out.text).substr(sent), false, nullptr);
        sent = out.text.size();
    };
    std::function<bool(int)> mayStop;
    if (opt.exchange && opt.dfly && (!r.ignoreEos || !r.tools.functions.empty() || !r.stop.empty())) {
        mayStop = [&](int token) {
            if ((!r.ignoreEos && token == chat::EndTurn) ||
                (!r.tools.functions.empty() && token == chat::CallsEnd))
                return true;
            // Stop strings can cross token boundaries. A token containing
            // their last byte is a conservative end for this verification.
            for (const auto &end : r.stop)
                if (end.empty() || tok.piece(token).find(end.back()) != std::string_view::npos)
                    return true;
            return false;
        };
    }
    int block[8], n = 0, pos = 0;
    for (int i = 0; i < r.maxTokens; ++i) {
        if (i) {
            if (pos == n) {
                int drafts = 0;
                bool autoMode = opt.automatic && opt.dfly && !logits;
                bool useDraft = opt.dfly && !logits && r.maxTokens - i >= 2 &&
                                ids.size() + i - 1 + opt.dfly < size_t(opt.context) &&
                                (!autoMode || policy.tryDraft());
                double start = now(), draftTime = 0;
                if (useDraft)
                    n = slot.exclusive([&](Engine &engine) {
                        return engine.speculate(id, r.maxTokens - i, block, drafts, &draftTime, mayStop);
                    });
                else {
                    block[0] = sample.choose(r, slot.decode(id, logits), tok, out);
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
        if (id == chat::EndTurn && !r.ignoreEos) {
            out.eos = true;
            break;
        }
        if (id == chat::ThinkEnd || id == chat::ThinkBegin) {
            reasoning = id == chat::ThinkBegin;
            continue;
        }
        auto piece = tok.piece(id);
        if (!reasoning && !r.tools.functions.empty() && (id == chat::CallsBegin || !out.toolText.empty())) {
            flushText();
            out.toolText.append(piece);
            if (id == chat::CallsEnd) {
                out.eos = true;
                break;
            }
        } else if (reasoning) {
            out.thinking.append(piece);
            if (emit)
                emit(piece, true, nullptr);
        } else {
            out.text.append(piece);
            size_t keep = 0, stop = string::npos;
            auto tail = std::string_view(out.text).substr(sent);
            for (auto &end : r.stop) {
                stop = std::min(stop, tail.find(end));
                for (size_t k = std::min(tail.size(), end.size() - 1); k > keep; --k)
                    if (tail.substr(tail.size() - k) == std::string_view(end).substr(0, k)) {
                        keep = k;
                        break;
                    }
            }
            if (stop != string::npos) {
                out.text.resize(sent + stop);
                out.eos = true;
                break;
            }
            if (emit && tail.size() > keep)
                emit(tail.substr(0, tail.size() - keep), false,
                     out.scores.empty() ? nullptr : &out.scores.back());
            sent = out.text.size() - keep;
            if (r.grammar && r.grammar->test(out.text) == chat::Grammar::Complete) {
                out.eos = true;
                break;
            }
        }
    }
    flushText();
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
