#pragma once
#include "structured.h"
#include <string_view>

namespace hy {
using std::string;
using std::vector;
struct Turn {
    string role, reasoning, calls;
    vector<string> parts{""}; // Each gap represents an inline image in message order.
};
struct Request {
    string name = "chat", prompt, system, raw, image;
    vector<int> ids;
    vector<string> images, stop;
    vector<Turn> messages;
    chat::Tools tools;
    std::shared_ptr<chat::Grammar> grammar;
    int topLogs = -1;
    int maxTokens = 64, k = 0, seed = 42;
    float temperature = 0, p = 1;
    bool ignoreEos = false, think = false, timings = false, preserve = false;
};
inline void readMessages(const meta::Value &doc, Request &r) {
    using namespace meta;
    vector<string> ids, results;
    auto flush = [&] {
        if (results.empty())
            return;
        require(results.size() == ids.size() &&
                    std::none_of(results.begin(), results.end(), [](auto &s) { return s.empty(); }),
                "Missing tool result");
        Turn turn;
        turn.role = "tool";
        for (auto &body : results)
            turn.parts[0] += body;
        r.messages.push_back(std::move(turn));
        ids.clear();
        results.clear();
    };
    bool user = false;
    for (auto &m : array(doc["messages"])) {
        Turn t;
        t.role = text(field(m, "role"));
        if (t.role == "developer")
            t.role = "system";
        if (t.role != "tool") {
            flush();
            require(ids.empty(), "Tool result expected");
        }
        const Value absent;
        const auto &body = t.role == "assistant" && m.HasMember("tool_calls") && !m.HasMember("content")
                               ? absent
                               : field(m, "content");
        if (body.IsArray()) {
            for (auto &part : array(body)) {
                if (part.IsString()) {
                    t.parts.back() += text(part);
                    continue;
                }
                auto type = text(field(part, "type"));
                if (type == "text")
                    t.parts.back() += text(field(part, "text"));
                else {
                    require(type == "image_url" && t.role == "user" && r.images.size() < 8 && r.image.empty(),
                            "Expected up to eight user images");
                    string url(text(field(field(part, "image_url"), "url")));
                    require(url.rfind("data:image/png;base64,", 0) == 0 ||
                                url.rfind("data:image/jpeg;base64,", 0) == 0,
                            "Expected inline PNG or JPEG");
                    r.images.push_back(std::move(url));
                    t.parts.push_back({});
                }
            }
        } else if (!body.IsNull())
            t.parts[0] = text(body);
        if (t.role == "tool") {
            require(!ids.empty(), "Unexpected tool result");
            if (results.empty())
                results.resize(ids.size());
            string id = chat::get(m, "tool_call_id");
            if (id.empty())
                id = chat::get(m, "id");
            size_t at = ids.size();
            for (size_t i = 0; i < ids.size(); ++i)
                if (results[i].empty() && (ids[i].empty() || id == ids[i] || (id.empty() && ids.size() == 1))) {
                    at = i;
                    break;
                }
            require(at < ids.size(), "Unknown or repeated tool_call_id");
            results[at] =
                "<tool_response:opensource>" + chat::literal(t.parts[0]) + "</tool_response:opensource>";
            continue;
        }
        if (t.role == "system" && r.messages.empty()) {
            if (!r.system.empty())
                r.system += "\n\n";
            r.system += t.parts[0];
            continue;
        }
        if (t.role == "user")
            user = true;
        else if (t.role == "assistant") {
            require(user, "Assistant history must follow a user message");
            t.reasoning = chat::get(m, "reasoning");
            if (t.reasoning.empty())
                t.reasoning = chat::get(m, "reasoning_content");
            if (m.HasMember("tool_calls") && !m["tool_calls"].IsNull())
                t.calls = chat::history(m["tool_calls"], ids);
            require(!body.IsNull() || !ids.empty(), "Expected assistant text or tool calls");
        } else
            require(t.role == "system", "Unsupported role");
        r.messages.push_back(std::move(t));
    }
    flush();
    require(user && ids.empty() && (r.messages.back().role == "user" || r.messages.back().role == "tool"),
            "Expected a final user message or tool results");
}
inline Request parse(const meta::Value &doc, Request r) {
    using namespace meta;
    require(doc.IsObject(), "Expected JSON object");
    r.timings = chat::boolean(doc, "timings", r.timings);
    if (doc.HasMember("name"))
        r.name = text(doc["name"]);
    bool max = doc.HasMember("max_tokens") && !doc["max_tokens"].IsNull();
    if (max)
        r.maxTokens = integer(doc["max_tokens"]);
    if (doc.HasMember("max_completion_tokens") && !doc["max_completion_tokens"].IsNull()) {
        int n = integer(doc["max_completion_tokens"]);
        require(!max || r.maxTokens == n, "Conflicting token limits");
        r.maxTokens = n;
    }
    if (doc.HasMember("seed") && !doc["seed"].IsNull())
        r.seed = integer(doc["seed"]);
    if (doc.HasMember("top_k")) {
        r.k = integer(doc["top_k"]);
        if (r.k == -1)
            r.k = 0;
    }
    for (auto name : {"temperature", "top_p", "frequency_penalty", "presence_penalty", "repetition_penalty"}) {
        if (!doc.HasMember(name) || doc[name].IsNull())
            continue;
        require(doc[name].IsNumber(), "Expected numeric sampling value");
        double v = doc[name].GetDouble();
        const std::string_view key(name);
        if (key == "temperature")
            r.temperature = v;
        else if (key == "top_p")
            r.p = v;
        else
            require(v == (key == "repetition_penalty" ? 1 : 0), "Unsupported penalty");
    }
    if (doc.HasMember("stop") && !doc["stop"].IsNull()) {
        auto addStop = [&](const Value &s) {
            auto v = text(s);
            require(!v.empty() && v.size() <= 1024 && r.stop.size() < 4,
                    "Expected up to four nonempty stop strings");
            r.stop.emplace_back(v);
        };
        if (doc["stop"].IsString())
            addStop(doc["stop"]);
        else
            for (auto &s : array(doc["stop"]))
                addStop(s);
    }
    r.tools.read(doc);
    r.preserve = !r.tools.functions.empty();
    int thought = -1;
    auto setThought = [&](bool on) {
        require(thought < 0 || thought == int(on), "Conflicting thinking options");
        thought = on;
        r.think = on;
    };
    auto thinking = [&](const Value &v) {
        require(v.IsObject(), "Expected chat_template_kwargs object");
        if (v.HasMember("enable_thinking"))
            setThought(chat::boolean(v, "enable_thinking"));
        if (v.HasMember("thinking")) {
            auto &mode = v["thinking"];
            if (mode.IsObject()) {
                auto kind = chat::get(mode, "type");
                require(kind == "disabled" || kind == "enabled", "Unknown thinking type");
                setThought(kind == "enabled");
            } else
                setThought(chat::boolean(v, "thinking"));
        }
        if (v.HasMember("reasoning_effort") && !v["reasoning_effort"].IsNull()) {
            auto s = text(v["reasoning_effort"]);
            require(s == "no_think" || s == "high" || s == "none", "Expected no_think or high");
            setThought(s == "high");
        }
        r.preserve = chat::boolean(v, "preserved_thinking", r.preserve);
    };
    thinking(doc);
    if (doc.HasMember("chat_template_kwargs"))
        thinking(doc["chat_template_kwargs"]);
    require(!r.think || !r.tools.required, "Forced calls require no_think");
    require(int(doc.HasMember("prompt")) + doc.HasMember("raw") + doc.HasMember("ids") +
                    doc.HasMember("messages") ==
                1,
            "Set one of prompt/raw/ids/messages");
    if (doc.HasMember("prompt"))
        r.prompt = text(doc["prompt"]);
    if (doc.HasMember("raw"))
        r.raw = text(doc["raw"]);
    if (doc.HasMember("ids")) {
        for (auto &id : array(doc["ids"]))
            r.ids.push_back(integer(id));
        require(!r.ids.empty(), "Empty token list");
    }
    if (doc.HasMember("messages"))
        readMessages(doc, r);
    if (doc.HasMember("response_format") && !doc["response_format"].IsNull()) {
        r.grammar = chat::Grammar::parse(doc["response_format"]);
        if (r.grammar) {
            require(!r.temperature && !r.think && r.tools.functions.empty() && r.stop.empty() &&
                        doc.HasMember("messages"),
                    "Structured output requires greedy chat without reasoning, tools or stop");
            r.system += "\nRespond only with a JSON object";
            if (r.grammar->type == "object")
                r.system +=
                    " matching this schema: " + chat::dump(doc["response_format"]["json_schema"]["schema"]);
            r.system += ".";
        }
    }
    if (doc.HasMember("logprobs") && !doc["logprobs"].IsNull()) {
        if (doc.HasMember("prompt"))
            r.topLogs = integer(doc["logprobs"]);
        else if (chat::boolean(doc, "logprobs"))
            r.topLogs = doc.HasMember("top_logprobs") ? integer(doc["top_logprobs"]) : 0;
        require(r.topLogs >= 0 || (doc["logprobs"].IsBool() && !doc["logprobs"].GetBool()), "Invalid logprobs");
    }
    if (doc.HasMember("top_logprobs"))
        require(r.topLogs >= 0 && doc.HasMember("messages"), "top_logprobs requires chat logprobs");
    if (r.topLogs >= 0)
        require(r.topLogs <= 20 && r.stop.empty() && !r.think && r.tools.functions.empty() && !r.grammar,
                "Use up to 20 logprobs for plain text without tools, reasoning, stop or grammar");
    return r;
}
} // namespace hy
