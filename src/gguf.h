#pragma once
#include "weights.h"
#include <algorithm>
#include <cstring>
#include <optional>
#include <set>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include "quant_blocks.h"

namespace hy::gg {
using Path = std::filesystem::path;
using std::string;
using std::vector;
struct View {
    string file;
    vector<uint64_t> dims;
    int type;
    size_t offset, bytes, count;
};
inline bool present(const Path &dir) {
    if (std::filesystem::exists(dir / "model.safetensors.index.json"))
        return false;
    for (auto &e : std::filesystem::directory_iterator(dir))
        if (e.path().extension() == ".gguf")
            return true;
    return false;
}
struct Header {
    std::ifstream in;
    size_t size;
    explicit Header(const Path &p) : in(p, std::ios::binary), size(std::filesystem::file_size(p)) {}
    template <class T> T number() {
        T value;
        require(bool(in.read(reinterpret_cast<char *>(&value), sizeof(value))), "Truncated GGUF header");
        return value;
    }
    string str() {
        uint64_t n = number<uint64_t>();
        require(n <= 1 << 20, "GGUF string too large");
        string s(n, '\0');
        require(bool(in.read(s.data(), n)), "Truncated GGUF string");
        return s;
    }
    void skip(uint32_t type, uint64_t n = 1) {
        static constexpr size_t sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        require(type < 13 && n <= 1 << 24, "Bad GGUF metadata type or count");
        if (type == 9) {
            require(n == 1, "Unexpected array");
            auto kind = number<uint32_t>();
            require(kind != 9, "Nested arrays not supported");
            skip(kind, number<uint64_t>());
        } else if (type == 8) {
            while (n--) {
                auto bytes = number<uint64_t>();
                require(bytes <= 1 << 24, "Oversized GGUF string");
                in.seekg(bytes, std::ios::cur);
            }
        } else
            in.seekg(sizes[type] * n, std::ios::cur);
        require(bool(in) && size_t(in.tellg()) <= size, "Truncated GGUF metadata");
    }
};
// The runtime has fixed attention providers, fusion and correction slots.
// Validate the companion itself even when config.json describes only the target.
struct DraftSchema {
    std::map<string, uint32_t> numbers = {{"schema_version", 2},
                                          {"block_count", 5},
                                          {"block_size", 8},
                                          {"max_draft_tokens", 7},
                                          {"embedding_length", Hidden},
                                          {"feed_forward_length", 9216},
                                          {"attention.head_count", 32},
                                          {"attention.head_count_kv", 1},
                                          {"attention.key_length", 576},
                                          {"attention.value_length", 512},
                                          {"attention.key_length_mla", 256},
                                          {"attention.value_length_mla", 256},
                                          {"attention.q_lora_rank", 1024},
                                          {"attention.kv_lora_rank", 512},
                                          {"rope.dimension_count", 64},
                                          {"logit_correction_rank", 128},
                                          {"logit_correction_num_slots", 7},
                                          {"target_index_top_k", 2048},
                                          {"logit_correction_length", Hidden}};
    std::map<string, bool> flags = {{"attention.causal", true},        {"sample_from_anchor", true},
                                    {"has_logit_correction", true},    {"has_confidence_head", true},
                                    {"confidence_head_with_lc", true}, {"has_hidden_correction", false}};
    std::map<string, string> strings = {
        {"dfly_version", "2.1"}, {"mtp_fusion", "fuse012"}, {"rope_layout", "norm_adjacent"}};
    std::set<string> providers = {"target_kv_layers", "target_index_layers"};
    std::set<string> seen;
    bool mask = false;
    void read(Header &h, const string &key, uint32_t t) {
        const string prefix = "hy_v4_next_dfly.";
        require(seen.insert(key).second, "Duplicate GGUF metadata " + key);
        auto k = key.compare(0, prefix.size(), prefix) == 0 ? key.substr(prefix.size()) : string();
        auto check = [&](bool ok) { require(ok, "Incompatible DFly2.1 field " + key); };
        if (auto it = numbers.find(k); it != numbers.end()) {
            check(t == 4 && h.number<uint32_t>() == it->second);
            numbers.erase(it);
        } else if (auto it = flags.find(k); it != flags.end()) {
            check(t == 7 && h.number<uint8_t>() == it->second);
            flags.erase(it);
        } else if (auto it = strings.find(k); it != strings.end()) {
            check(t == 8 && h.str() == it->second);
            strings.erase(it);
        } else if (providers.erase(k)) {
            check(t == 9 && h.number<uint32_t>() == 4 && h.number<uint64_t>() == 5);
            for (unsigned j = 0; j < 5; ++j)
                check(h.number<uint32_t>() == 25 + 4 * j);
        } else if (key == "tokenizer.ggml.mask_token_id") {
            check(t == 4 && h.number<uint32_t>() == 120009);
            mask = true;
        } else
            h.skip(t);
    }
    void finish() const {
        require(mask && numbers.empty() && strings.empty() && flags.empty() && providers.empty(),
                "Incomplete DFly2.1 metadata");
    }
};
struct Manifest {
    std::map<string, View> tensors;
    vector<int> lookup;
    vector<string> files;
    string scales;
    size_t fixed = 0, experts = 0, table = 0;
    const View &get(const string &key) const {
        auto it = tensors.find(key);
        require(it != tensors.end(), "Missing GGUF tensor " + key);
        return it->second;
    }
    // Identify companions by architecture, not by the name of a shard.
    vector<Path> companions;
    Path findDraft(const Path &dir) const {
        auto paths = companions;
        auto sub = dir / "dfly";
        if (std::filesystem::is_directory(sub))
            for (auto &e : std::filesystem::directory_iterator(sub))
                if (e.path().extension() == ".gguf")
                    paths.push_back(e.path());
        require(paths.size() <= 1, "Multiple DFly GGUF files, select one with --draft-model");
        return paths.empty() ? Path{} : paths.front();
    }
    enum class Kind { Target, DFly };
    explicit Manifest(const Path &path, Kind kind = Kind::Target) {
        const bool draft = kind == Kind::DFly;
        vector<string> candidates;
        auto dir = draft ? path.parent_path() : path;
        if (draft)
            candidates.push_back(path.filename().string());
        else {
            for (auto &e : std::filesystem::directory_iterator(dir)) {
                auto name = e.path().filename().string();
                if (e.path().extension() == ".gguf")
                    candidates.push_back(name);
                if (name.size() >= 19 && name.substr(name.size() - 19) == ".engram-scales.bf16") {
                    require(scales.empty(), "Ambiguous Engram scale table");
                    scales = name;
                }
            }
        }
        require(!candidates.empty() && candidates.size() <= 128, "Expected one GGUF model directory");
        std::sort(candidates.begin(), candidates.end());
        for (auto &file : candidates) {
            Header h(dir / file);
            require(h.number<uint32_t>() == 0x46554747 && h.number<uint32_t>() == 3, "Expected GGUF v3");
            auto nt = h.number<uint64_t>(), nk = h.number<uint64_t>();
            require(nt && nt < 20000 && nk < 10000, "Invalid GGUF counts");
            uint32_t align = 32;
            std::optional<DraftSchema> schema;
            if (draft)
                schema.emplace();
            bool architecture = false, sidecar = false;
            for (size_t i = 0; i < nk; ++i) {
                auto k = h.str();
                auto t = h.number<uint32_t>();
                if (k == "general.architecture") {
                    require(!architecture && t == 8, "Invalid GGUF architecture");
                    auto arch = h.str();
                    if (!draft && arch == "hy_v4_next_dfly") {
                        companions.push_back(dir / file);
                        sidecar = true;
                        break;
                    }
                    require(arch == (draft ? "hy_v4_next_dfly" : "hy_v4_flash"),
                            "Unexpected Hy4 GGUF architecture");
                    architecture = true;
                } else if (k == "general.alignment") {
                    require(t == 4, "Invalid alignment type");
                    align = h.number<uint32_t>();
                    require(align >= 8 && align <= 4096 && !(align & (align - 1)), "Invalid alignment");
                } else if (draft)
                    schema->read(h, k, t);
                else if (k == "hy_v4_flash.engram.token_map") {
                    require(lookup.empty() && t == 9 && h.number<uint32_t>() == 5 &&
                                h.number<uint64_t>() == Vocab,
                            "Invalid Engram map");
                    lookup.resize(Vocab);
                    require(bool(h.in.read(reinterpret_cast<char *>(lookup.data()), Vocab * 4)),
                            "Truncated token map");
                } else
                    h.skip(t);
            }
            if (sidecar)
                continue;
            files.push_back(file);
            if (draft) {
                require(architecture, "Missing DFly2.1 architecture");
                schema->finish();
            }
            vector<View *> order;
            for (size_t i = 0; i < nt; ++i) {
                auto key = h.str();
                auto nd = h.number<uint32_t>();
                require(nd >= 1 && nd <= 4, "Invalid GGUF tensor rank");
                View v{file, {}, 0, 0, 0, 1};
                for (unsigned j = 0; j < nd; ++j) {
                    auto n = h.number<uint64_t>();
                    require(n > 0 && n <= (1ull << 40) / v.count, "Invalid GGUF shape");
                    v.count *= n;
                    v.dims.push_back(n);
                }
                v.type = h.number<uint32_t>();
                v.offset = h.number<uint64_t>();
                auto block = layout(v.type);
                require(block.count && v.dims[0] % block.count == 0,
                        "Unsupported or partial GGUF block " + std::to_string(v.type) + " in " + key);
                v.bytes = v.count / block.count * block.bytes;
                if (draft) {
                    require(v.type == 0 || v.type == 8 || v.type == 1 || v.type == 30,
                            "Unsupported DFly GGUF tensor " + key);
                    // Dense projections and norms are resident in BF16, sinks in FP32.
                    fixed += v.count * (key.find(".attn_sinks.weight") != string::npos ? 4 : 2);
                } else if (key == "per_layer_token_embd.weight")
                    table += v.bytes;
                else if (key.find("_exps.weight") != key.npos)
                    experts += v.bytes;
                else
                    fixed += v.count * (v.type == 0 ? 4 : 2);
                auto entry = tensors.emplace(key, std::move(v));
                require(entry.second, "Duplicate GGUF tensor " + key);
                order.push_back(&entry.first->second);
            }
            size_t off = (size_t(h.in.tellg()) + align - 1) & ~size_t(align - 1);
            std::sort(order.begin(), order.end(), [](auto a, auto b) { return a->offset < b->offset; });
            size_t used = 0;
            for (auto v : order) {
                require(off <= h.size && v->offset >= used && v->offset % align == 0 &&
                            v->offset <= h.size - off && v->bytes <= h.size - off - v->offset,
                        "Invalid GGUF tensor range");
                used = v->offset + v->bytes;
                v->offset += off;
            }
        }
        if (draft) {
            require(tensors.size() == 96, "Expected 96 DFly2.1 tensors");
            return;
        }
        auto &e = get("per_layer_token_embd.weight");
        require(e.dims == vector<uint64_t>{96, 660006416} && lookup.size() == Vocab,
                "Expected Hy4.1 Flash Engram");
        if (!scales.empty()) {
            size_t n = std::filesystem::file_size(dir / scales);
            require(n == 2 * e.dims[1], "Engram row scales do not match");
            table += n;
        }
        for (int layer = 1; layer < Layers; ++layer) {
            auto key = "blk." + std::to_string(layer) + ".ffn_";
            for (auto kind : {"gate", "up", "down"}) {
                auto &v = get(key + kind + "_exps.weight");
                require(blockBytes(v.type) && v.dims == vector<uint64_t>{Width, Width, Experts},
                        "Unsupported GGUF experts");
            }
            require(get(key + "gate_exps.weight").type == get(key + "up_exps.weight").type,
                    "Mixed gate/up types");
        }
    }
};
} // namespace hy::gg
