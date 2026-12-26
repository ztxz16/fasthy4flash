#pragma once
#include "weights.h"
#include "metadata.h"
#include <algorithm>
#include <cmath>
#include <set>
#include <rapidjson/stringbuffer.h>
#include <rapidjson/writer.h>

namespace hy::chat {
using std::string;
using std::vector;
using SV = std::string_view;
using meta::field;
using meta::text;
using meta::Value;
inline string dump(const Value &value) {
    rapidjson::StringBuffer b;
    rapidjson::Writer<rapidjson::StringBuffer> writer(b);
    require(value.Accept(writer), "Invalid JSON value");
    return string(b.GetString(), b.GetSize());
}
inline string quote(SV s) {
    rapidjson::Value v;
    v.SetString(rapidjson::StringRef(s.data() ? s.data() : "", s.size()));
    return dump(v);
}
inline string get(const Value &v, const char *k) {
    return v.IsObject() && v.HasMember(k) && !v[k].IsNull() ? string(text(v[k])) : "";
}
inline bool boolean(const Value &v, const char *k, bool fallback = false) {
    if (!v.HasMember(k) || v[k].IsNull())
        return fallback;
    require(v[k].IsBool(), string("Expected boolean ") + k);
    return v[k].GetBool();
}
inline void safe(SV s) {
    require(s.find(":opensource>") == s.npos && s.find('\0') == s.npos,
            "Reserved Hy control marker in tool payload");
}
inline string literal(SV s) {
    safe(s);
    return string(s);
}
inline string nameOf(const Value &v) {
    auto name = text(field(v, "name"));
    require(!name.empty() && name.size() <= 128 && name.find_first_of("<> \t\n\r") == name.npos,
            "Invalid function name");
    return literal(name);
}
struct Function {
    string name, schema;
    std::set<string> typed;
};
struct Call {
    string id, name, args;
    string wire(int index = -1) const {
        return "{" + (index < 0 ? string() : "\"index\":" + std::to_string(index) + ",") +
               "\"type\":\"function\",\"id\":" + quote(id) + ",\"function\":{\"name\":" + quote(name) +
               ",\"arguments\":" + quote(args) + "}}";
    }
};
inline string toolField(const vector<Call> &calls) {
    if (calls.empty())
        return {};
    string result = ",\"tool_calls\":[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i)
            result += ",";
        result += calls[i].wire();
    }
    return result + "]";
}
struct Tools {
    vector<Function> functions;
    bool parallel = true;
    bool required = false;
    string forced;
    const Function *find(SV name) const {
        for (auto &f : functions)
            if (name == f.name)
                return &f;
        return nullptr;
    }
    void read(const Value &doc) {
        parallel = boolean(doc, "parallel_tool_calls", true);
        if (doc.HasMember("tools") && !doc["tools"].IsNull()) {
            for (auto &entry : meta::array(doc["tools"])) {
                require(get(entry, "type") == "function", "Only function tools are supported");
                auto &f = field(entry, "function");
                Function fn;
                fn.name = nameOf(f);
                require(!find(fn.name), "Duplicate tool name");
                require(!boolean(f, "strict") && !boolean(f, "defer_loading"),
                        "Strict or deferred tool schemas are not supported");
                if (f.HasMember("parameters")) {
                    auto &p = f["parameters"];
                    require(p.IsObject(), "Expected function parameters object");
                    if (p.HasMember("properties")) {
                        require(p["properties"].IsObject(), "Invalid properties");
                        for (auto &v : p["properties"].GetObject()) {
                            if (!v.value.IsObject() || !v.value.HasMember("type"))
                                continue;
                            auto &t = v.value["type"];
                            if (t.IsString() && text(t) != "string")
                                fn.typed.insert(string(text(v.name)));
                        }
                    }
                }
                for (auto &kv : f.GetObject()) {
                    if (text(kv.name) == "strict" || text(kv.name) == "defer_loading")
                        continue;
                    fn.schema += fn.schema.empty() ? "{" : ", ";
                    fn.schema += dump(kv.name) + ": " + dump(kv.value);
                }
                fn.schema += "}";
                safe(fn.schema);
                functions.push_back(std::move(fn));
            }
        }
        if (doc.HasMember("tool_choice") && !doc["tool_choice"].IsNull()) {
            auto &choice = doc["tool_choice"];
            if (choice.IsObject()) {
                require(get(choice, "type") == "function", "Expected a function choice");
                forced = nameOf(field(choice, "function"));
                require(find(forced) != nullptr, "Unknown selected function");
                required = true;
            } else {
                auto mode = text(choice);
                if (mode == "none")
                    functions.clear();
                else if (mode == "required")
                    required = true;
                else
                    require(mode == "auto", "Unknown tool_choice");
            }
        }
        require(!required || !functions.empty(), "Missing required tool definitions");
    }
    string prompt() const {
        if (functions.empty())
            return {};
        string s = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are "
                   "provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (auto &f : functions)
            if (forced.empty() || forced == f.name)
                s += f.schema + "\n";
        s += "</tools>\n\nFor function call returns, you should first print <tool_calls:opensource>\nFor each "
             "function call, you should return object "
             "like:\n<tool_call:opensource>{function-name}<arg_key:opensource>{arg-key-1}</"
             "arg_key:opensource><arg_value:opensource>{arg-value-1}</"
             "arg_value:opensource><arg_key:opensource>{arg-key-2}</"
             "arg_key:opensource><arg_value:opensource>{arg-value-2}</arg_value:opensource>...</"
             "tool_call:opensource>\nAt the end of function call returns, you should print "
             "</tool_calls:opensource>";
        if (!parallel)
            s += "\nReturn at most one function call.";
        return s;
    }
};
inline string history(const Value &calls, vector<string> &order) {
    string out;
    for (auto &entry : meta::array(calls)) {
        auto &f = field(entry, "function");
        string id = get(entry, "id");
        require(id.empty() || std::find(order.begin(), order.end(), id) == order.end(),
                "Duplicate tool call ID");
        order.push_back(id);
        auto &a = field(f, "arguments");
        auto obj = meta::parse(a.IsString() ? string(text(a)) : dump(a));
        if (out.empty())
            out = "<tool_calls:opensource>";
        out += "<tool_call:opensource>" + nameOf(f);
        for (auto &kv : obj.GetObject()) {
            out +=
                "<arg_key:opensource>" + literal(text(kv.name)) + "</arg_key:opensource><arg_value:opensource>";
            out += kv.value.IsString() ? literal(text(kv.value)) : literal(dump(kv.value));
            out += "</arg_value:opensource>";
        }
        out += "</tool_call:opensource>";
    }
    return out.empty() ? out : out + "</tool_calls:opensource>";
}
inline bool consume(SV &s, SV key) {
    if (s.substr(0, key.size()) != key)
        return false;
    s.remove_prefix(key.size());
    return true;
}
inline SV take(SV &s, SV end) {
    size_t pos = s.find(end);
    require(pos != s.npos, "Truncated tool output");
    SV part = s.substr(0, pos);
    s.remove_prefix(pos + end.size());
    return part;
}
inline void space(SV &s) {
    while (!s.empty() && SV(" \t\r\n").find(s.front()) != SV::npos)
        s.remove_prefix(1);
}
inline vector<Call> decode(SV s, const Tools &tools, SV prefix) {
    vector<Call> out;
    require(consume(s, "<tool_calls:opensource>"), "Missing tool_calls");
    space(s);
    while (consume(s, "<tool_call:opensource>")) {
        size_t n = s.find('<');
        require(n != s.npos, "Missing tool name");
        string name(s.substr(0, n));
        s.remove_prefix(n);
        auto f = tools.find(name);
        require(f && (tools.forced.empty() || name == tools.forced), "Model returned an unknown function");
        std::set<string> seen;
        string args = "{";
        while (consume(s, "<arg_key:opensource>")) {
            string key(take(s, "</arg_key:opensource>"));
            require(seen.insert(key).second && consume(s, "<arg_value:opensource>"), "Invalid argument key");
            auto val = take(s, "</arg_value:opensource>");
            if (args.size() > 1)
                args += ",";
            args += quote(key) + ":";
            if (f->typed.count(key)) {
                auto tmp = meta::parse("{\"v\":" + string(val) + "}");
                require(tmp.MemberCount() == 1, "Malformed tool argument");
                args += dump(tmp["v"]);
            } else
                args += quote(val);
        }
        require(consume(s, "</tool_call:opensource>"), "Missing tool end marker");
        space(s);
        require(tools.parallel || out.empty(), "Unexpected parallel tool calls");
        out.push_back({string(prefix) + "_" + std::to_string(out.size()), name, args + "}"});
    }
    require(!out.empty() && consume(s, "</tool_calls:opensource>"), "Incomplete tool call");
    space(s);
    require(s.empty(), "Unexpected trailing tool output");
    return out;
}
} // namespace hy::chat
