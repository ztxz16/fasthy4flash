#pragma once
#include "tools.h"
#include <memory>
#include <cctype>

namespace hy::chat {
// A closed JSON grammar for constrained greedy decoding. Reject unknown
// validation keywords at request time instead of silently ignoring them.
struct Grammar {
    string type;
    vector<string> keys, choices;
    vector<bool> required;
    vector<Grammar> children;
    static Grammar from(const Value &v, int depth = 0) {
        require(depth < 24 && v.IsObject(), "Invalid or deeply nested JSON schema");
        Grammar g;
        g.type = get(v, "type");
        for (auto &entry : v.GetObject()) {
            auto key = text(entry.name);
            bool ok = key == "type" || key == "title" || key == "description" || key == "$schema" ||
                      (g.type == "object" &&
                       (key == "properties" || key == "required" || key == "additionalProperties")) ||
                      (g.type == "array" && key == "items") || (g.type == "string" && key == "enum");
            require(ok, "Unsupported JSON schema keyword: " + string(key));
        }
        if (g.type == "object") {
            require(!boolean(v, "additionalProperties"), "Schema objects must be closed");
            auto &p = field(v, "properties");
            require(p.IsObject() && p.MemberCount() <= 128, "Invalid properties");
            for (auto &m : p.GetObject()) {
                g.keys.push_back(quote(text(m.name)));
                g.required.push_back(false);
                g.children.emplace_back(from(m.value, depth + 1));
            }
            if (v.HasMember("required"))
                for (auto &n : meta::array(v["required"])) {
                    auto it = std::find(g.keys.begin(), g.keys.end(), quote(text(n)));
                    require(it != g.keys.end(), "Unknown required property");
                    g.required[it - g.keys.begin()] = true;
                }
        } else if (g.type == "array")
            g.children.emplace_back(from(field(v, "items"), depth + 1));
        else if (g.type == "string" && v.HasMember("enum")) {
            for (auto &e : meta::array(v["enum"]))
                g.choices.emplace_back(quote(text(e)));
            require(!g.choices.empty(), "Empty enum");
        } else
            require(g.type == "boolean" || g.type == "string" || g.type == "number" || g.type == "integer" ||
                        g.type == "null",
                    "Unsupported JSON type");
        return g;
    }
    static std::shared_ptr<Grammar> parse(const Value &fmt) {
        auto t = get(fmt, "type");
        if (t == "text")
            return {};
        auto g = std::make_shared<Grammar>();
        if (t == "json_object")
            g->type = "free";
        else {
            require(t == "json_schema", "Unsupported response_format");
            *g = from(field(field(fmt, "json_schema"), "schema"));
            require(g->type == "object", "Expected an object schema at the root");
        }
        return g;
    }
    enum State { Bad, Prefix, Complete };
    struct Reader {
        SV s;
        char peek() const {
            if (s.empty())
                throw Prefix;
            return s.front();
        }
        bool match(char c) {
            if (peek() != c)
                return false;
            s.remove_prefix(1);
            return true;
        }
        void expect(char c) {
            if (!match(c))
                throw Bad;
        }
        bool digit() {
            if (s.empty() || s.front() < '0' || s.front() > '9')
                return false;
            s.remove_prefix(1);
            return true;
        }
        void digits() {
            peek();
            if (!digit())
                throw Bad;
            while (digit()) {
            }
        }
        void skip() { space(s); }
        size_t choice(const vector<string> &opts, const vector<bool> &used = {}) {
            bool partial = false;
            for (size_t i = 0; i < opts.size(); ++i)
                if (used.empty() || !used[i]) {
                    if (consume(s, opts[i]))
                        return i;
                    if (SV(opts[i]).substr(0, s.size()) == s)
                        partial = true;
                }
            throw partial ? Prefix : Bad;
        }
        void stringValue() {
            expect('"');
            while (!match('"')) {
                unsigned char c = peek();
                s.remove_prefix(1);
                if (c < 32)
                    throw Bad;
                if (c == '\\') {
                    if (match('u')) {
                        for (int i = 0; i < 4; ++i) {
                            if (!std::isxdigit((unsigned char)peek()))
                                throw Bad;
                            s.remove_prefix(1);
                        }
                    } else {
                        if (SV("\"\\/bfnrt").find(peek()) == SV::npos)
                            throw Bad;
                        s.remove_prefix(1);
                    }
                } else if (c >= 128) {
                    int n = c >= 194 && c < 224 ? 1 : c >= 224 && c < 240 ? 2 : c >= 240 && c <= 244 ? 3 : 0;
                    if (!n)
                        throw Bad;
                    for (int i = 0; i < n; ++i) {
                        unsigned char b = peek();
                        if ((b & 192) != 128 || (!i && ((c == 224 && b < 160) || (c == 237 && b >= 160) ||
                                                        (c == 240 && b < 144) || (c == 244 && b >= 144))))
                            throw Bad;
                        s.remove_prefix(1);
                    }
                }
            }
        }
        void value(const Grammar *g, int depth) {
            if (depth > 32)
                throw Bad;
            skip();
            char c = peek();
            SV type = g ? SV(g->type) : SV();
            if (type == "free" || type == "object" || (!g && c == '{')) {
                expect('{');
                skip();
                bool closed = type == "object";
                vector<bool> used(closed ? g->keys.size() : 0, false);
                int missing = closed ? std::count(g->required.begin(), g->required.end(), true) : 0;
                if (!missing && match('}'))
                    return;
                for (size_t i = 0;; ++i) {
                    skip();
                    const Grammar *next = nullptr;
                    if (closed) {
                        auto k = choice(g->keys, used);
                        used[k] = true;
                        if (g->required[k])
                            --missing;
                        next = &g->children[k];
                    } else
                        stringValue();
                    skip();
                    expect(':');
                    value(next, depth + 1);
                    skip();
                    if (!missing && match('}'))
                        return;
                    if (closed && i + 1 >= used.size())
                        throw Bad;
                    expect(',');
                }
            } else if (type == "array" || (!g && c == '[')) {
                expect('[');
                skip();
                if (match(']'))
                    return;
                do {
                    value(g ? &g->children[0] : nullptr, depth + 1);
                    skip();
                } while (match(','));
                expect(']');
            } else if (type == "string" || (!g && c == '"')) {
                if (g && !g->choices.empty())
                    choice(g->choices);
                else
                    stringValue();
            } else if (type == "boolean" || (!g && (c == 't' || c == 'f')))
                choice({"true", "false"});
            else if (type == "null" || (!g && c == 'n'))
                choice({"null"});
            else {
                match('-');
                if (!match('0'))
                    digits();
                if (type != "integer") {
                    if (match('.'))
                        digits();
                    if (match('e') || match('E')) {
                        if (!match('-'))
                            match('+');
                        digits();
                    }
                }
            }
        }
    };
    State test(SV s) const {
        try {
            Reader reader{s};
            reader.value(this, 0);
            reader.skip();
            return reader.s.empty() ? Complete : Bad;
        } catch (State state) {
            return state;
        }
    }
};
} // namespace hy::chat
