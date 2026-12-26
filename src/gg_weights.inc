// Maps fused GGUF tensors to the same logical projections as a Hy checkpoint.
// The caller copies each projection before the next conversion uses scratch.
struct GGWeights {
    gg::Manifest manifest;
    std::unique_ptr<gg::Manifest> draft;
    std::map<string, Mapping> &files;
    struct Binding {
        string name;
        size_t slice = 0;
    };
    std::map<string, Binding> bindings;
    mutable std::vector<uint32_t> temp;
    mutable Tensor result;
    void bind(string key, string name, size_t part = 0) { bindings.emplace(key, Binding{name, part}); }
    void bindAttention(const string &p, const string &g) {
        string a = p + "self_attn.";
        bind(p + "input_layernorm.weight", g + "attn_norm.weight");
        bind(p + "post_attention_layernorm.weight", g + "ffn_norm.weight");
        bind(a + "post_proj_norm.weight", g + "post_attention_norm.weight");
        for (auto [k, v] : std::map<string, string>{{"q_a_proj", "attn_q_a"},
                                                    {"q_a_layernorm", "attn_q_a_norm"},
                                                    {"q_b_proj", "attn_q_b"},
                                                    {"kv_a_proj_with_mqa", "attn_kv_a_mqa"},
                                                    {"kv_a_layernorm", "attn_kv_a_norm"},
                                                    {"o_proj", "attn_output"},
                                                    {"linear_gate", "attn_gate"}})
            bind(a + k + ".weight", g + v + ".weight");
        bind(a + "kv_b_proj.weight", g + "attn_k_b.weight");
        bind(a + "learnable_sink_param", g + "attn_sinks.weight");
    }
    void loadDraft(const Path &file) {
        require(!file.empty(), "GGUF DFly2.1 needs --draft-model FILE or a companion in dfly/");
        draft = std::make_unique<gg::Manifest>(file, gg::Manifest::Kind::DFly);
        const string id = std::filesystem::absolute(file).string();
        require(files.try_emplace(id, file).second, "Duplicate DFly path");
        for (auto &[_, v] : draft->tensors)
            v.file = id;
        const string root = "model.dfly_layers.", fus = root + "mtp_fusion.", lc = root + "logit_correction.";
        for (int i = 0; i < 5; ++i) {
            string p = root + to_string(i) + ".", g = "blk." + to_string(i) + ".";
            bindAttention(p, g);
            for (auto name : {"gate", "up", "down"})
                bind(p + "mlp." + name + "_proj.weight", g + "ffn_" + name + ".weight");
        }
        for (auto name : {"enorm", "hnorm"})
            bind(fus + name + ".weight", "dfly_fusion_" + string(name) + ".weight");
        bind(fus + "eh_proj.weight", "dfly_fusion_eh.weight");
        for (auto name : {"gate", "gate1", "gate2"})
            bind(fus + name, "dfly_fusion_" + string(name) + ".weight");
        bind(root + "final_norm.weight", "output_norm.weight");
        bind(lc + "hidden_norm.weight", "dfly_logit_correction_hnorm.weight");
        bind(lc + "embed_norm.weight", "dfly_logit_correction_enorm.weight");
        for (auto name : {"gate", "up", "down", "out"})
            bind(lc + name + "_proj.weight", "dfly_logit_correction_" + string(name) + ".weight");
        bind(lc + "slot_scale", "dfly_logit_correction_slot_scale.weight");
        bind(root + "confidence_head.proj.weight", "dfly_confidence.weight");
        bind(root + "confidence_head.proj.bias", "dfly_confidence.bias");
    }
    explicit GGWeights(const Path &dir, std::map<string, Mapping> &mapped) : manifest(dir), files(mapped) {
        for (auto &name : manifest.files)
            files.try_emplace(name, dir / name);
        if (!manifest.scales.empty())
            files.try_emplace(manifest.scales, dir / manifest.scales);
        bind("model.embed_tokens.weight", "token_embd.weight");
        bind("lm_head.weight", "output.weight");
        bind("model.norm.weight", "output_norm.weight");
        for (auto suffix : {"fn", "scale", "base"})
            bind(string("model.hc_head.hc_head_") + suffix, string("output_hc_") + suffix + ".weight");
        for (int i = 0; i < Layers; ++i) {
            string p = "model.layers." + to_string(i) + ".", a = p + "self_attn.", m = p + "mlp.",
                   g = "blk." + to_string(i) + ".";
            for (auto suffix : {"fn", "scale", "base"}) {
                bind(p + "hc_attn_layer.hc_pre.hc_" + suffix, g + "hc_attn_" + suffix + ".weight");
                bind(p + "hc_mlp_layer.hc_pre.hc_" + suffix, g + "hc_ffn_" + suffix + ".weight");
            }
            bindAttention(p, g);
            bind(m + (i ? "combine_output_norm.weight" : "post_fc2_norm.weight"), g + "post_ffw_norm.weight");
            for (auto [k, v] :
                 std::map<string, string>{{"query_projection.weight", "indexer.attn_q_b"},
                                          {"token_key_projection.weight", "indexer.attn_k"},
                                          {"head_weight_projection.weight", "indexer.proj"},
                                          {"token_key_norm.weight", "indexer.k_norm"},
                                          {"intra_group_ape", "indexer_compressor_ape"},
                                          {"key_gate_projection.weight", "indexer_compressor_gate"},
                                          {"key_value_projection.weight", "indexer_compressor_value"},
                                          {"key_norm.weight", "indexer_compressor_norm"}})
                bind(a + "compressed_indexer." + k, g + v + ".weight");
            for (auto name : {"gate", "up", "down"})
                bind(m + (i ? "shared_experts." : "") + name + "_proj.weight",
                     g + "ffn_" + name + (i ? "_shexp.weight" : ".weight"));
            bind(m + "gate.weight", g + "ffn_gate_inp.weight");
            bind(m + "gate.e_score_correction_bias", g + "exp_probs_b.bias");
            bind(m + "routed_expert_down_proj.weight", g + "ffn_routed_down.weight");
            bind(m + "routed_expert_up_proj.weight", g + "ffn_routed_up.weight");
            if (!memoryLayer(i))
                continue;
            auto b = p + "engram_layer.";
            for (int h = 0; h < 16; ++h)
                bind(b + "lookup_per_head_norms." + to_string(h) + ".weight", g + "engram_lookup_norm.weight",
                     h);
            for (int h = 0; h < 5; ++h) {
                string n = b + (h == 4 ? "value_proj" : "key_projs." + to_string(h));
                bind(n + ".weight", g + "engram_kv.weight", h);
                bind(n + ".bias", g + "engram_kv_b.weight", h);
                if (h == 4)
                    break;
                bind(b + "unified_per_hc_scales." + to_string(h), g + "engram_hc_scale.weight", h);
                bind(b + "norm_key." + to_string(h) + ".weight", g + "engram_gate.weight", h);
                bind(b + "norm_query." + to_string(h) + ".weight", "ones");
            }
            bind(b + "unified_pre_gamma", g + "engram_pre_gamma.weight");
        }
    }
    const Byte *ptr(const gg::View &v) const { return files.at(v.file).data + v.offset; }
    // Contiguous Q8_0 projections use a single FP16 scale per 32 values.
    // Round directly into the reusable BF16 buffer without an FP32 tensor.
    static void unpackQ8(Byte *dest, const Byte *raw, size_t n) {
        for (size_t base = 0; base < n; base += 32, raw += 34) {
            float scale = gg::halfValue(raw);
            for (int j = 0; j < 32; ++j) {
                float v = scale * int8_t(raw[j + 2]);
                uint32_t bits;
                std::memcpy(&bits, &v, 4);
                B y = B((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
                std::memcpy(dest + 2 * (base + j), &y, 2);
            }
        }
    }
    static float denseValue(const Byte *p, int type, size_t i) {
        if (type == 8)
            return gg::weight(p + (i / 32) * 34, 8, i % 32);
        return gg::element(p, type, i);
    }
    const Tensor &get(const string &key, const string &type, const std::vector<int> &shape) const {
        auto it = bindings.find(key);
        require(it != bindings.end(), "Unsupported GGUF projection " + key);
        auto &binding = it->second;
        size_t n = 1;
        for (int d : shape)
            n *= d;
        require(type == "F32" || type == "BF16", "Unexpected GGUF conversion");
        size_t len = n * (type == "F32" ? 4 : 2);
        temp.resize((len + 3) / 4);
        auto dest = reinterpret_cast<Byte *>(temp.data());
        auto put = [&](size_t j, float f) {
            if (type == "F32")
                std::memcpy(dest + j * 4, &f, 4);
            else {
                uint32_t b;
                std::memcpy(&b, &f, 4);
                B x = B((b + 0x7fff + ((b >> 16) & 1)) >> 16);
                std::memcpy(dest + j * 2, &x, 2);
            }
        };
        auto check = [&](const gg::View &v, size_t need) {
            require(gg::blockBytes(v.type) && need <= v.count, "Invalid dense GGUF tensor " + key);
        };
        if (binding.name == "ones") {
            for (size_t j = 0; j < n; ++j)
                put(j, 1);
        } else {
            const bool isDraft = draft && key.rfind("model.dfly_layers.", 0) == 0;
            const auto &source = isDraft ? *draft : manifest;
            auto &v = source.get(binding.name);
            auto raw = ptr(v);
            auto at = key.find("kv_b_proj.weight");
            if (at != key.npos) {
                const auto &val =
                    source.get(binding.name.substr(0, binding.name.find("attn_k_b.")) + "attn_v_b.weight");
                if (isDraft)
                    require(v.dims == std::vector<uint64_t>{192, 512, 32} &&
                                val.dims == std::vector<uint64_t>{512, 256, 32},
                            "Invalid DFly KV layout");
                auto valRaw = ptr(val);
                size_t heads = n / (448 * 512);
                check(v, heads * 512 * 192);
                check(val, heads * 512 * 256);
                for (size_t h = 0; h < heads; ++h) {
                    auto base = h * 448 * 512;
                    for (int k = 0; k < 512; ++k)
                        for (int j = 0; j < 192; ++j)
                            put(base + j * 512 + k, denseValue(raw, v.type, (h * 512 + k) * 192 + j));
                    for (int j = 0; j < 256 * 512; ++j)
                        put(base + 192 * 512 + j, denseValue(valRaw, val.type, h * 256 * 512 + j));
                }
            } else {
                if (isDraft) {
                    std::vector<uint64_t> dims(shape.rbegin(), shape.rend());
                    if (dims.size() == 2 && dims[1] == 1)
                        dims.pop_back();
                    require(v.dims == dims, "Unexpected DFly tensor shape " + binding.name);
                }
                size_t start = n * binding.slice;
                check(v, start + n);
                if ((type == "F32" && v.type == 0) || (type == "BF16" && v.type == 30))
                    std::memcpy(dest, raw + start * gg::blockBytes(v.type), len);
                else if (type == "BF16" && v.type == 8 && start % 32 == 0 && n % 32 == 0)
                    unpackQ8(dest, raw + (start / 32) * 34, n);
                else
                    for (size_t j = 0; j < n; ++j)
                        put(j, denseValue(raw, v.type, start + j));
            }
        }
        result = Tensor{dest, type, shape, len};
        return result;
    }
    size_t stride(int i) const {
        string prefix = "blk." + to_string(i) + ".ffn_";
        return (2 * manifest.get(prefix + "gate_exps.weight").bytes +
                manifest.get(prefix + "down_exps.weight").bytes) /
               Experts;
    }
    size_t tableOffset = 0;
    template <class Copy, class Open> void memory(Memory &e, int rows, Engram mode, Copy copy, Open open) {
        size_t start = tableOffset;
        auto &v = manifest.get("per_layer_token_embd.weight");
        require(start + rows <= v.dims[1], "Bad GGUF Engram layout");
        bool mapped = mode == Engram::Mmap;
        e.tableType = v.type;
        e.rowBytes = int(v.bytes / v.dims[1]);
        require(e.rowBytes > 0 && size_t(e.rowBytes) <= 96 * sizeof(float), "Invalid GGUF Engram row size");
        Tensor table{
            ptr(v) + e.rowBytes * start, "GGUF", {rows, 96}, size_t(rows) * e.rowBytes, &files.at(v.file)};
        if (mode == Engram::Disk)
            open(table, e.fd, e.fileOffset);
        else
            e.encoded = copy(table, 0, mapped);
        if (!manifest.scales.empty()) {
            auto &scales = files.at(manifest.scales);
            Tensor t{scales.data + 2 * start, "BF16", {rows}, size_t(rows) * 2, &scales};
            if (mode == Engram::Disk)
                open(t, e.scaleFd, e.scaleOffset);
            else
                e.rowScale = reinterpret_cast<const B *>(copy(t, 0, mapped));
        }
        e.lookup = manifest.lookup.data();
        e.mode = mode;
        tableOffset += rows;
    }
};
