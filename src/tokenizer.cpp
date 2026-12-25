#include "fasthy4flash.h"
#include "metadata.h"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
namespace hy {
using View = std::string_view;
namespace {
std::string fromByteLevel(View text) {
    static const auto table = [] {
        std::array<int, 512> map{};
        map.fill(-1);
        int extra = 256;
        for (int b = 0; b < 256; b++) {
            bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            map[visible ? b : extra++] = b;
        }
        return map;
    }();
    std::string result;
    for (size_t i = 0; i < text.size(); i++) {
        unsigned c = (unsigned char)text[i];
        if (c >= 128) {
            if ((c & 224) != 192 || ++i == text.size())
                throw std::runtime_error("Invalid ByteLevel sequence");
            c = ((c & 31) << 6) | (text[i] & 63);
        }
        if (c >= table.size() || table[c] < 0)
            throw std::runtime_error("Invalid ByteLevel character");
        result.push_back(char(table[c]));
    }
    return result;
}
uint64_t pairId(int a, int b) {
    return (uint64_t(a) << 32) | unsigned(b);
}
struct Merge {
    int rank, token;
};
struct Node {
    int token, prev, next;
};
struct Edge {
    int index, other, rank, token;
    bool operator<(const Edge &e) const { return rank == e.rank ? index > e.index : rank > e.rank; }
};
} // namespace
struct Tokenizer::Impl {
    std::array<std::string, Vocab> pieces;
    std::unordered_map<View, int> special;
    std::unordered_map<uint64_t, Merge> merges;
    int bytes[256]{};
    std::vector<Node> nodes;
    std::vector<Edge> heap;
    pcre2_code *regex[3]{};
    pcre2_match_data *data[3]{};
    ~Impl() {
        for (int i = 0; i < 3; ++i) {
            pcre2_match_data_free_8(data[i]);
            pcre2_code_free_8(regex[i]);
        }
    }
    void load(const char *dir) {
        using meta::field;
        std::unordered_map<View, int> vocab;
        vocab.reserve(120000);
        std::fill_n(bytes, 256, -1);
        auto add = [&](int id, View key) {
            if (key.empty() || unsigned(id) >= Vocab || !pieces[id].empty())
                throw std::runtime_error("Invalid vocabulary entry");
            if (id >= 120000) {
                pieces[id] = key;
                if (!special.emplace(pieces[id], id).second)
                    throw std::runtime_error("Duplicate special token");
            } else {
                if (!vocab.emplace(key, id).second)
                    throw std::runtime_error("Duplicate BPE token");
                auto &v = pieces[id];
                v = fromByteLevel(key);
                if (v.size() == 1)
                    bytes[(unsigned char)v[0]] = id;
            }
        };
        int rank = 0;
        std::string joined;
        auto merge = [&](View a, View b) {
            joined.assign(a).append(b);
            merges.emplace(pairId(vocab.at(a), vocab.at(b)), Merge{rank++, vocab.at(joined)});
        };
        {
            auto root = meta::load(std::filesystem::path(dir) / "tokenizer.json");
            auto &model = field(root, "model");
            auto &tokens = field(model, "vocab");
            if (meta::text(field(model, "type")) != "BPE" || !tokens.IsObject() ||
                tokens.MemberCount() != 120000)
                throw std::runtime_error("Expected HY 4.1 BPE vocabulary");
            for (const auto &entry : tokens.GetObject()) {
                int id = meta::integer(entry.value);
                if (unsigned(id) >= 120000)
                    throw std::runtime_error("Invalid vocabulary entry");
                add(id, meta::text(entry.name));
            }
            for (const auto &entry : meta::array(field(root, "added_tokens"))) {
                int id = meta::integer(field(entry, "id"));
                if (id < 120000)
                    throw std::runtime_error("Invalid special token");
                add(id, meta::text(field(entry, "content")));
            }
            auto pairs = meta::array(field(model, "merges"));
            merges.reserve(pairs.Size());
            for (const auto &entry : pairs) {
                auto pair = meta::array(entry);
                if (pair.Size() != 2)
                    throw std::runtime_error("Invalid BPE merge");
                merge(meta::text(pair[0]), meta::text(pair[1]));
            }
            auto split = meta::array(field(field(root, "pre_tokenizer"), "pretokenizers"));
            if (split.Size() != 4)
                throw std::runtime_error("Expected three isolated splits and ByteLevel");
            for (int i = 0; i < 3; ++i) {
                auto pattern = meta::text(field(field(split[i], "pattern"), "Regex"));
                size_t where = 0;
                int error = 0;
                regex[i] = pcre2_compile_8((PCRE2_SPTR)pattern.data(), pattern.size(), PCRE2_UTF | PCRE2_UCP,
                                           &error, &where, nullptr);
                if (!regex[i] || pattern.empty())
                    throw std::runtime_error("Invalid split expression");
                data[i] = pcre2_match_data_create_from_pattern_8(regex[i], nullptr);
                if (!data[i])
                    throw std::bad_alloc();
            }
        }
        for (int id : bytes)
            if (id < 0)
                throw std::runtime_error("Incomplete byte alphabet");
        nodes.resize(1 << 20);
        heap.reserve(nodes.size() * 3);
        int scratch[24];
        if (normal("x 123", scratch, 24) < 0)
            throw std::runtime_error("Tokenizer initialization failed");
    }
    int bpe(View v, int *out, int cap) {
        if (v.size() > nodes.size())
            return -1;
        int n = int(v.size());
        heap.clear();
        auto schedule = [&](int i) {
            if (i < 0)
                return;
            int j = nodes[i].next;
            if (j >= n)
                return;
            auto it = merges.find(pairId(nodes[i].token, nodes[j].token));
            if (it != merges.end()) {
                heap.push_back({i, j, it->second.rank, it->second.token});
                std::push_heap(heap.begin(), heap.end());
            }
        };
        for (int i = 0; i < n; i++)
            nodes[i] = {bytes[(unsigned char)v[i]], i - 1, i + 1};
        for (int i = 0; i < n - 1; i++)
            schedule(i);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end());
            auto e = heap.back();
            heap.pop_back();
            auto &a = nodes[e.index], &b = nodes[e.other];
            if (a.next != e.other || b.token < 0 || a.token < 0)
                continue;
            auto it = merges.find(pairId(a.token, b.token));
            if (it == merges.end() || it->second.rank != e.rank)
                continue;
            a.token = e.token;
            b.token = -1;
            a.next = b.next;
            if (b.next < n)
                nodes[b.next].prev = e.index;
            schedule(a.prev);
            schedule(e.index);
        }
        int count = 0;
        for (int i = 0; i < n; i = nodes[i].next) {
            if (count >= cap)
                return -1;
            out[count++] = nodes[i].token;
        }
        return count;
    }
    // Apply the checkpoint's three isolated splits in order, keeping unmatched spans.
    int normal(View s, int *out, int cap, int level = 0) {
        if (s.empty())
            return 0;
        if (level == 3)
            return bpe(s, out, cap);
        size_t offset = 0;
        int n = 0;
        while (offset < s.size()) {
            int rc = pcre2_match_8(regex[level], (PCRE2_SPTR)s.data(), s.size(), offset,
                                   offset ? PCRE2_NO_UTF_CHECK : 0, data[level], nullptr);
            if (rc < 0 && rc != PCRE2_ERROR_NOMATCH)
                return -1;
            auto range = pcre2_get_ovector_pointer_8(data[level]);
            auto begin = rc < 0 ? s.size() : range[0], end = rc < 0 ? s.size() : range[1];
            if (end <= offset)
                return -1;
            int a = normal(s.substr(offset, begin - offset), out + n, cap - n, level + 1);
            if (a < 0)
                return -1;
            n += a;
            int b = normal(s.substr(begin, end - begin), out + n, cap - n, level + 1);
            if (b < 0)
                return -1;
            n += b;
            offset = end;
        }
        return n;
    }
};
Tokenizer::Tokenizer(const char *model) : p(std::make_unique<Impl>()) {
    p->load(model);
}
Tokenizer::~Tokenizer() = default;
int Tokenizer::encode(View s, int *out, int cap, bool specials) const {
    if (cap <= 0 || !out)
        return -1;
    if (!specials)
        return p->normal(s, out, cap);
    int n = 0;
    size_t begin = 0;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] != '<')
            continue;
        size_t end = s.substr(i, 128).find('>');
        if (end == View::npos)
            continue;
        auto it = p->special.find(s.substr(i, end + 1));
        if (it == p->special.end())
            continue;
        int m = p->normal(s.substr(begin, i - begin), out + n, cap - n);
        if (m < 0 || n + m >= cap)
            return -1;
        n += m;
        out[n++] = it->second;
        i += end;
        begin = i + 1;
    }
    int m = p->normal(s.substr(begin), out + n, cap - n);
    return m < 0 ? -1 : n + m;
}
View Tokenizer::piece(int id) const {
    return unsigned(id) < Vocab ? View(p->pieces[id]) : View{};
}
} // namespace hy
