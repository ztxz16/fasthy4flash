# fasthy4flash

腾讯 Hy4.1 Flash 专用 C++17 / CUDA 推理引擎，当前为 0.1.0 开发版。支持 Linux x86-64 上的 NVIDIA GPU 与 CPU 混推。编译和推理均不需要 Python、PyTorch、Triton 或权重目录里的模型代码。Windows 目前只构建主机组件。

[算子与内存设计](DESIGN.md) · [接入 FastLLM Hub](#接入-fastllm-hub) · [验收与复测](bench/README.md) · [开发迭代](bench/ITERATION.md) · [支持范围](acceptance.json) · [代码来源](NOTICE)

支持官方 INT4 和 BF16 safetensors、RadixArk NVFP4 和 Hy4.1 Flash GGUF v3。官方检查点内置 DFly2.1，GGUF 可加载独立 DFly2.1 草稿文件。支持分层 KV 缓存、自动 NUMA 放置、单卡混推和多卡并行。默认贪心解码。建议先用 `--hub --dry-run` 估算显存和主存，再选择启动参数。

## 构建

已实测 SM120。需要 CMake 3.25+、C++17 编译器、CUDA Toolkit 12.8 或更高版本、PCRE2 的 8 位库和 RapidJSON。安装 libpng 和 libjpeg 开发包可开启图片解码。安装包中的 `bin/fasthy4flash` 和相对路径 `bin/engine/libhy4_engine.so` 一起使用。

本版为 `hy::Options` 增加了 `draftModel` 字段。直接使用 C++ 接口的程序需要用配套头文件重新编译，并与同一版本的引擎库一起部署。更新 GGUF 加载或量化布局后，请重启常驻权重的 `hy_iter` 进程。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 8
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/out"
```

日常调整 CUDA 内核时，可单独构建 `fasthy4flash`。启用 `-DHY4_DEVELOPMENT=ON` 后，还可用 `hy_iter` 保留单卡权重并加载新编译的引擎。用法和计时范围见[开发迭代](bench/ITERATION.md)。

主架构默认 SM120。单独编译其他架构可传 `-DHY4_SM=89`，这个值也会写入 Launch v1 的架构声明。一个二进制覆盖多代显卡可追加 `-DHY4_EXTRA_CUDA_ARCHITECTURES="80-real;86-real;89-real;90-real;100-real;121-real"`。SM80 及以上使用原生 BF16 Tensor Core。`--describe-json` 的 `supported_sms` 列出显式编译的目标。配套 Hub 可匹配其中任一架构。旧版 Hub 仅识别主架构。

SM70 和 SM75 提供实验性兼容后端。用 `-DHY4_SM=75` 编译 Turing 版本。Volta 需要单独选用 CUDA 12.8 或 12.9 并传入 `-DHY4_SM=70`，CUDA 13 已移除该目标的离线编译支持。多个目标包含 SM70 时也有此限制。请使用 `--mla native`。可选的 FlashInfer MLA 仍要求 SM80 及以上。请按实际显存设置 `--cache` 和 `--chunk`。SM75 已在 RTX 2080 Ti 上验证，SM70 尚待原生设备验收。

原生 MLA 使用项目自带的 CUDA 代码。SM75 的滑窗和稀疏 MLA 预填充使用分块计算和在线 softmax，无需额外安装注意力库。SM80 及以上可在配置 CMake 时传入 `-DHY4_FLASHINFER_DIR=/path/to/fastllm/third_party` 启用可选的 FlashInfer 对照后端。所需定制头文件的来源和版本见 [NOTICE](NOTICE)。

依赖 [fastllm-runtime](https://github.com/ztxz16/fastllm-runtime) 0.2.0。CMake 依次检查显式指定的 `FASTLLM_RUNTIME_DIR`、本项目的 `third_party/fastllm-runtime`、同级源码、已安装 SDK，然后下载 [固定提交](cmake/Runtime.cmake)。离线构建可传 `-DFASTLLM_RUNTIME_FETCH=OFF`。

### 混推 CPU 后端

x86-64 构建会分别编译工具链支持的专家算子。创建 CPU 线程池时，引擎按 AVX-512 BF16、AVX-512BW、AVX2 + FMA、通用实现的顺序选择可用后端。其他架构使用通用实现。混推启动日志中的 `HOST workers=... shards=... placement=... isa=avx2` 表示已启用 AVX2。可直接运行 `build/test_host_isa` 查看本机选择并检查各可用后端，此测试无需模型和 GPU。

AVX2 混推长提示时，显存充足可先试 `--chunk 4096`。官方 INT4 的快速预填充会按路由热度临时把部分 CPU 专家交给 GPU，保留原始权重和 BF16 激活。部分驻卡层从 512 行开始，整层专家都在主存时从 2048 行开始。设备复用已有工作区，主机按线程数和分块大小额外预留最多约 334 MiB 锁页缓冲，96 个工作线程时最多约 111 MiB。没有第二份常驻专家权重。磁盘专家、PP、DP、关闭快速预填充或无法映射主存时仅启用 CPU 侧优化。

跨机器部署可使用 `-DFASTLLM_PORTABLE=ON`，仍会保留专用 CPU 算子。请清除构建缓存中全局指定的 `-march=native`、`-march=x86-64-v3` 等指令集选项，以免通用代码也要求构建机的指令集。旧版二进制需重新构建。GPU 架构仍由 `HY4_SM` 和 `HY4_EXTRA_CUDA_ARCHITECTURES` 控制。

## 单卡起步

使用完整的 [Hy4.1-flash-INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4) 或 [Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) safetensors 目录。每个模型有 132 个分片。请保留配置、分片索引和 tokenizer。两套权重约为 215 GB 和 441 GB。启动时检查模型结构和张量形状。

```bash
export CUDA_VISIBLE_DEVICES=0
BIN=build/fasthy4flash
M=/models/Hy4.1-flash-INT4
"$BIN" --inspect-json "$M"
"$BIN" "$M" --hub --dry-run --context 4096
"$BIN" "$M" --engram mmap --threads 64 --prompt '17 乘 19 等于多少？' --max-tokens 32
```

不指定 `--cache` 时，先分配工作区、KV、稠密层和已开启的模块，再按剩余显存给专家分配空间。下例适合本项目测试用的 72 GB 显卡和双 NUMA 主机。不同机器建议先用规划器，再对本机线程数、吞吐和首 token 延迟做对照。

```bash
"$BIN" "$M" --cache 54 --threads 96 --engram mmap \
  --warm bench/chat.jsonl --suite bench/throughput.jsonl --repeat 3
"$BIN" "$M" --cache 55.1899603 --threads 96 --engram mmap \
  --dfly 4 --confidence 0.80 --warm bench/chat.jsonl --suite bench/throughput.jsonl --repeat 3
```

第二条命令给 INT4 检查点的 DFly2.1 增加了约 1.19 GiB 预算，两次主模型的专家放置相同。对比精度或推测加速时，应保持主模型放置、KV 精度、输入分块及预填充路径一致。若显存固定，可让两条命令使用同一个预算，此时会有更多主模型专家转到 CPU。

## 运行选项

| 参数 | 行为 |
| --- | --- |
| `--cache GiB[,GiB...]` | 每卡路由专家和草稿权重上限。可用小数。稠密层、视觉塔、Engram、KV、工作区和驱动占用另计。单卡 `--cache 0` 可将全部路由专家放在 CPU，需关闭草稿 |
| `--layers N` | 最后 N 个 MoE 层可混推，默认 41。更早的专家层必须全部放在 GPU。空间不足时退出 |
| `--spread` | 静态混推时把 GPU 专家名额均分到允许混推的层，支持单卡、TP 和 EP。默认关闭。启用后关闭跨分块流水。不能与动态交换、磁盘专家、纯 GPU 或 PP 组合。调整放置可能改变输出 |
| `--threads N` / `--load-threads N` | 主机专家线程数和加载线程上限，默认 64 和 48。每阶段读取线程数取两者较小值。Runtime 自动选择可用 NUMA 节点，普通主机使用本地布局 |
| `--exchange off\|auto\|N` | 默认关闭。支持官方 INT4、BF16、RadixArk NVFP4 和 GGUF 的 TP、EP。通常每累计至少 128 行按访问频次交换 GPU 和 CPU 专家，正整数指定每层上限。auto 通常每层至多交换 2 个，AVX2 混推官方 INT4 时可复用临时专家，符合条件的双卡可按 16 行更新。DFly 只计确认的行。需可写 CPU 权重，与 `--disk`、`--gpu` 和 `--spread` 互斥 |
| `--disk` | 仅官方 INT4、BF16 可映射冷专家，降低启动时的拷贝和驻留要求。随机缺页会影响性能 |
| `--ssd-cache GiB` | 单卡模式下隐含 `--disk`。按整份专家向下取整。长提示按层填入高频专家，短请求按最近访问顺序替换。主存有余量时尝试锁页，启动日志中 `pinned=1` 表示成功。预算不含文件页缓存、Engram、工作区和 KV，需为这些用途留出主存。关闭动态交换后可用 |
| `--host-mb N` / `--device-mb N` | 前者为预热后可执行程序 C++ 分配池的 MiB 上限，默认 512。后者是每卡 CUDA 计算工作区的 MiB 上限，默认 0 按实际形状预分配。权重、KV 和锁页区另计。启动时 `WORKSPACE` 显示实占和预留 |
| `--engram cpu\|mmap\|disk\|cuda` | 默认将约 118 GiB 表复制到主存。mmap 按需映射，disk 使用按行读取，cuda 将完整表放在所属层的显卡上。全表上卡需要足够总显存和合理的 PP 分布 |
| `--kv bf16\|fp8\|fp4` | 默认 BF16。关闭 MLA 时可用 FP8 或 FP4 压缩展开的 KV 内容。原生 MLA 下 FP8 只压缩全局层的 512 维潜向量，滑窗和位置键保持 BF16。量化可能改变输出 |
| `--mla off\|native\|flashinfer` | 默认 off。MLA 用于 12 个全局层，要求 DP=1，可搭配 KVMem。native 支持 BF16 和 FP8，flashinfer 只支持 BF16 且需在构建时启用。投影和舍入顺序变化可能改变生成结果 |
| `--kvmem N` | 全局注意力最近 N 个位置放在显卡，其余位置保留在锁页主存。默认 0 关闭。非零时至少覆盖一个 chunk，且不超过上下文长度 |
| `--context N` / `--chunk N` | 每个请求的上下文上限和预填充分块，默认 4096 和 512。chunk 上限 16384，实际不超过 context。长输入混推建议先对照 2048 和 4096。加大分块前核算主存和显存 |
| `--batch N` | 1 至 8 个独立会话，预填充依次入场，解码合批。每路独立分配 KV |
| `--history` | 尝试复用同一槽的最长公共文本前缀。超出滑窗回退范围时重算。冷热路径可能因分块不同而产生数值差异 |
| `--dfly N` | DFly2.1，0 关闭，1 至 7 设置候选数上限。限单请求，不支持 PP 或图片。静态专家放置和动态交换均支持贪心验证与采样验证。语法约束和返回 logprobs 使用普通解码 |
| `--draft-model FILE` | 为 GGUF 指定 DFly2.1 草稿文件，需同时传 `--dfly 1` 至 `--dfly 7` |
| `--confidence auto\|F` | 默认 0。固定值 0 至 1 按置信度截取连续候选。`auto` 结合逐位置置信度、历史接受情况和实测轮时动态选择验证长度。连续未接受时缩短草稿或暂时转为普通解码。可配合 `--dfly 7` 使用 |
| `--prefill-imma` / `--no-prefill-imma` | 全部参与设备为 SM75 且加载原生 INT4 时默认启用。对至少 256 行的预填充分块使用 INT8 投影、专家计算及适用的跨卡通信。量化可能改变路由和输出。用 `--no-prefill-imma` 单独关闭，保留其他快速路径 |
| `--mla-query-block N` | 默认 1，逐行选择历史。32、64、128、256 显式开启近似检索，数值越大，越多查询共享首行选出的历史。仅在 SM75 分段 MLA 的长文本预填充中使用，可能降低长文召回。 |
| `--no-fast-prefill` | 关闭 IMMA、跨分块流水、分组专家 MMA、大批路由投影和预填充专用注意力，供数值对照 |
| `--no-graph` / `--cuda-profile` | 禁用图回放，或为命令行请求标出 CUDA Profiler 采集范围 |

## 多卡

```bash
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --tp 2 --cache 24,26 --engram mmap --suite bench/chat.jsonl
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --gpu --tp 2 --engram mmap --mla native --dfly 0 --suite bench/chat.jsonl
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --tp 2 --cache 26,26 --spread --threads 96 --engram mmap --mla native --dfly 0 --suite bench/chat.jsonl
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --tp 2 --cache 26,26 --threads 96 --exchange auto \
  --engram mmap --context 8192 --chunk 4096 --mla native --suite bench/throughput.jsonl
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --pp 2 --gpu --engram mmap --suite bench/chat.jsonl
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --gpu --tp 2 --ep 2 --dp 2 --batch 4 --engram mmap --suite bench/throughput.jsonl
CUDA_VISIBLE_DEVICES=0,1,2,3 "$BIN" "$M" --gpu --tp 4 --engram mmap --mla native --dfly 0 --suite bench/chat.jsonl
CUDA_VISIBLE_DEVICES=0,1,2,3 "$BIN" "$M" --tp 4 --cache 15,15,15,15 --spread --threads 96 --engram mmap --mla native --dfly 0 --suite bench/chat.jsonl
CUDA_VISIBLE_DEVICES=0,1,2,3 "$BIN" "$M" --pp 4 --gpu --engram cuda --suite bench/chat.jsonl
```

- `--gpu` 要求全部路由专家上卡。与 `--cache`、`--disk` 互斥。Engram 另行选择。
- `--pp N` 顺序切层，设备间优先 P2P，无法直连时走锁页缓冲。PP 和 TP 互斥。
- `--tp N` 切分专家 W1 和 W2 的输出行，N 可为 1、2、3、4、6、8。工作卡优先直接访问主卡，无法直连的卡自动经锁页主存中转，需要支持 UVA 和映射主存。启动日志 `TP host_relay_mask=0xc` 代表逻辑卡 2、3 使用中转。`pinned_mib` 会随分块大小增长。
- 官方 INT4 在 `--tp 2` 或 `--tp 4` 且 EP 关闭时，还切分目标模型的 Q/KV 展开、注意力门控与输出投影、稠密及共享 FFN、路由专家输出投影和词表。需要主存中转时，静态放置的快速预填充会尽量将整层常驻专家按完整专家分配，避免跨卡传输 W1 激活。BF16 滑窗支持 1 至 8 个会话，双卡每卡负责 32 个头，四卡每卡负责 16 个头。每张卡按会话独立维护所负责头的 KV。长块预填充可利用局部双向 P2P 链路交换注意力结果。模型保留原始权重精度，矩阵分片和专家放置仍可能改变浮点累加顺序及贪心输出。
- `--cache` 限制每卡的路由专家和草稿权重。预算外还需预留稠密权重、KV 和工作区。显存紧张时可先减小 `--chunk`、`--context` 或各卡的 `--cache`，并核对启动日志里的 `RANK`、`WEIGHTS`、`HOST` 和 `WORKSPACE`。
- `--ep N` 选择按完整专家切分，N 等于 TP 且整除 512。`--dp N` 按请求分配注意力和 KV，需双向 P2P、GPU 专家、全组 EP、关闭 KVMem、N 整除 TP，且 batch 不小于 N。

双卡混推时，先给主卡留足稠密层、KV 和工作区空间，再用 `--cache` 按卡分配预算。比如官方 INT4 的路由专家共约 71.35 GiB，`--cache 26,26 --dfly 0` 时约 19.35 GiB 留在主存。直连 CLI 启用 DFly2.1 时可改用 `--cache 27.1899603,26 --dfly 4`，为主卡的草稿另加约 1.19 GiB，保持主模型专家分配不变。

四卡显存接近上限时，可以减少主卡的专家分片，把更多行放到工作卡。官方 INT4、双向 P2P、单会话下可从 `--tp 4 --cache 16.85,18.45,18.6,17.8 --spread --context 8192 --chunk 2048 --engram mmap --mla native --dfly 0` 开始试。观察 `WEIGHTS` 的 `host_experts_GiB` 确认剩余主存占用。不同显卡的驱动、图和工作区开销不同，显存不足时继续减小预算。

两对 NVLink、跨组需要主存中转的四卡机器，建议将主卡的直连伙伴排在 GPU 1。官方 INT4 使用静态专家放置和快速预填充时，若前两卡有足够空间，启动日志会显示 `TP shared FFN on rank 1, routed output on rank 0`。这样可以减少共享专家的跨组通信。指定每卡 `--cache` 时可适当减少 GPU 1 的预算，将空出的专家安排到 GPU 2 和 GPU 3。前两卡空间不足时自动沿用原来的 FFN 分片。

双卡双向 P2P、AVX2 主机、官方 INT4 及内存中的专家可试 `--tp 2 --ep 2 --exchange auto --chunk 8192 --engram disk --mla native`。主存专家可能在启动时锁页，增加加载时间和不可换出的内存。显存充足时，引擎会在启动时分配跨层复用的专家预取区。设置 `--device-mb` 后沿用固定工作区。

静态混推和动态交换都只常驻一份专家权重。提高驻卡总量可以减少主存用量。`--exchange auto` 已包含按层均分，交换会产生搬运开销，也可能因归约顺序变化而改变生成结果。希望固定放置时使用 `--spread`。可用 `--engram disk` 减少进程中映射的 Engram 文件页，仍会使用系统文件缓存，冷读性能取决于存储设备。该选项与 `--disk` 映射冷专家相互独立。

## 其他权重格式

- [RadixArk NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4) 使用完整的 ModelOpt 分片和 `hf_quant_config.json`。路由专家保留 E2M1 权重、每 16 个值一个 E4M3 缩放和 FP32 全局系数，使用 BF16 激活。支持单卡、TP、EP 和 PP。内置 DFly2.1 可用于单卡或 TP、EP 单槽解码。
- GGUF v3 仅支持 Hy4.1 Flash 布局。已验证 AngelSlim Q4_K_M 和 Maya-L IQ4_XS。每个目录只放一套完整的 `.gguf` 分片和官方 `config.json`、`tokenizer.json`。Maya-L 还需配套的 `.engram-scales.bf16`。可以使用软链接。支持单卡、TP、EP 和文本输入。Engram 可以用 `mmap`、`cpu` 或 `disk`，Maya-L 按行读盘时同时读取对应的 BF16 缩放。暂不支持 PP。
- GGUF 推测解码已验证独立的 `Hy4.1-flash-DFly2.1-Q8_0.gguf`。将一个草稿文件放在目标目录或其 `dfly/` 子目录即可供 Hub 或命令行识别。命令行还可用 `--draft-model` 指定外部路径。只在启用推测解码时加载。不要混入其他模型的草稿。
- GGUF 的 gate 和 up 必须同类型，down 可以不同。Engram 每行 96 个元素，需要由完整块组成。支持下表中的 33 种存储类型。内部重排格式和其他模型的分片布局不在支持范围内。
- SM80 及以上的 GPU 用 BF16 Tensor Core 执行 ModelOpt NVFP4 和 31 种 GGUF 类型的分组专家投影。GGUF 的 F32 和 F16 权重由 FP32 分块内核处理。单卡、TP 或 EP 混推时，较长的预填充可按原格式临时调入高频 CPU 专家。
- 单卡或双卡 TP、单槽且每卡规划显存预算至少 64 GiB 时，Hub 对 NVFP4 和 GGUF 的自动分块上限均为 4096，混推时启用 `--spread`。这两种格式在其他情况下的自动分块上限为 512。显式传 `--chunk` 可覆盖。上下文和 KVMem 驻留上限仍生效。可在直连时用 `--no-fast-prefill` 回退到逐路专家计算。并行归约的舍入次序不同，生成 ID 可能变化。

双卡上可用下列原生 CLI 命令。设置 `M` 为对应模型目录。第一条按输出行切分，按热度动态交换专家。第二条让不同 GPU 持有不同的完整专家，静态混推，按行读取 Engram。两条都为主卡的 DFly2.1 预留约 1.59 GiB。GGUF 的独立草稿未放在模型目录或其 `dfly/` 中时，另加 `--draft-model "$DRAFT"`。

```bash
dual=(--tp 2 --threads 96 --context 8192 --chunk 4096 --mla native
      --dfly 4 --confidence 0.60 --suite bench/throughput.jsonl)
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" "${dual[@]}" --cache 27.58718862,26 --exchange auto --engram mmap
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" "${dual[@]}" --ep 2 --cache 31.58718862,38 --spread --engram disk
```

关闭草稿时使用 `--dfly 0`，移除 `--draft-model`，并将两例的主卡预算分别改为 26 和 30，保持主模型专家放置不变。NVFP4 和 GGUF 均须让未上卡的专家驻留主存，不支持 `--disk` 和 `--ssd-cache`。若显存充足，可以把预算和放置选项一起换成 `--gpu`。

以单卡 GGUF 和外部草稿文件为例，先把 `M` 和 `DRAFT` 分别设置为目标模型目录和草稿文件路径。将草稿放入目标目录后可省略 `--draft-model "$DRAFT"`。本例使用贪心验证，阈值可按负载调整。

```bash
"$BIN" "$M" --context 8192 --chunk 4096 --threads 96 --spread --engram mmap --mla native \
  --dfly 4 --confidence 0.60 --draft-model "$DRAFT" --suite bench/throughput.jsonl
```

草稿与主模型共享词表输出权重。上述 Q8_0 草稿加载后占用约 1.58719 GiB，计入 `--cache`。启用 MLA 时，DFly 直接读取主模型五个全局层的潜向量和位置键，无需额外的历史 KV。关闭 MLA 时，草稿每个位置另存五个 512 维 BF16 潜向量，共 5 KiB，16,384 个位置占 80 MiB。启用 KVMem 时，潜向量随主模型的冷热边界划分。所有模式下草稿都使用自身的投影权重，计算顺序变化可能改变候选和接受率。验证输出时应让两次运行的主模型专家放置相同。

长上下文可用 `--mla native --kv fp8`。每层每个位置的潜向量含 512 字节 E4M3 数据和 32 字节 BF16 缩放。加上 BF16 位置键和池化索引，12 个全局层每个位置合计约 8.625 KiB。以单槽 `--context 524288 --kvmem 344064` 为例，这部分约占 3.22 GiB 显存和 1.10 GiB 锁页主存。还需另计滑窗、未池化索引、权重和工作区。

| GGUF 类型族 | 支持的张量类型 |
| --- | --- |
| 浮点 | F32、F16、BF16、F8_E4M3、MXFP4、NVFP4 |
| 基础分块 | Q1_0、Q2_0、Q4_0、Q4_1、Q5_0、Q5_1、Q6_0、Q8_0、Q8_1 |
| K | Q2_K、Q3_K、Q4_K、Q5_K、Q6_K、Q8_K |
| IQ | IQ1_S、IQ1_M、IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ3_S、IQ4_NL、IQ4_XS |
| 三值 | TQ1_0、TQ2_0、PTQ1_0 |

单卡混推 RadixArk NVFP4、AngelSlim Q4_K_M 或 Maya-L IQ4_XS 时，直连 CLI 建议显式使用 `--spread --chunk 4096 --mla native`。长文可尝试 `--chunk 8192` 或 `--chunk 16384`，先确认显存和主存预算。设置 `--kvmem` 时热区需要容纳完整分块。


## 输入与服务

`--prompt` 走聊天模板，`--system` 设系统消息，`--think` 使用高推理强度。`--raw` 接收原始续写文本，`--tokenize` 只打印 ID。JSONL 的每行使用 `prompt`、`messages`、`raw` 或 `ids` 之一。示例见 [chat.jsonl](bench/chat.jsonl)。采样参数有 `--temperature`、`--top-k`、`--top-p` 和 `--seed`。默认贪心。EOS 终止可用 `--no-eos` 关闭。

未提供任务或服务端口时从 stdin 逐行读取 JSONL。每个请求输出一行 `RESULT`，包含 token、文本和计时。`rounds` 是预填充之后目标模型实际执行的轮数，`verify` 只计带候选的轮次。接受率按所有请求的 `accepted` 总数除以 `draft` 总数。专家缓存的命中、查找和交换计数为进程累计值。

单槽 CLI 可在 JSONL 附加 `"timings":true`。结果的 `steps_ms` 记录最近 4096 轮的 [目标侧毫秒，草稿侧毫秒]，`steps_offset` 是首项轮号。草稿时间包括候选生成、回传和筛选。目标侧包含目标前向、接受处理以及主机调度。二者按主机时钟计时，CUDA 内核耗时请用 Nsight Systems 复核。

```bash
"$BIN" "$M" --engram mmap --image example.png --prompt '请描述图片并读出可见文字。'
"$BIN" "$M" --cache 48 --engram mmap --batch 4 --context 2048 --history --port 8080
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"fasthy4flash","messages":[{"role":"user","content":"你好"}],"max_tokens":32,"stream":true}'
```

服务只监听回环地址，供可信本地调用。支持 `/health`、`/v1/models`、`/v1/capabilities`、`/metrics`、`/v1/chat/completions` 和文本 `/v1/completions`。支持 JSON 与 SSE。用 `--model-name ID` 指定服务模型名，默认 `fasthy4flash`。推理槽满返回 HTTP 503。

### 聊天与工具

支持 OpenAI 风格的 `tools`、`tool_choice`（`auto`、`none`、`required` 或指定函数）和 `parallel_tool_calls`。工具由客户端执行。把助手的 `tool_calls` 和每个 `tool_call_id` 对应的 `tool` 结果放回消息历史。多条结果按调用顺序还原。流式请求在函数参数完整后发送对应的 `delta.tool_calls`，以 `finish_reason=tool_calls` 结束。强制调用需关闭思考。暂不支持 `strict:true` 函数参数校验或延迟加载工具。

- 支持 `max_completion_tokens`、`stop`（最多 4 个非空字符串）、`reasoning_effort`（`high`、`none`、`no_think`）、`enable_thinking`、`thinking` 和 `chat_template_kwargs`。冲突参数返回 400。
- 贪心聊天可用 `response_format` 的 `json_object` 或 `json_schema`。后者以封闭对象为根，支持嵌套对象、数组、必填字段、字符串枚举、数字、整数、布尔和 null。仅支持此子集，不能同时用思考、工具或 stop。命中长度上限时仍须检查 JSON 是否完整。
- 纯文本可用 `logprobs`。聊天使用布尔值和 `top_logprobs`，续写使用整数，最多 20 个候选。与工具、思考、stop 或结构化输出互斥。
- Hub 负责 `/v1/responses` 和 `/v1/messages` 的协议转换。直连引擎使用聊天或续写接口。

### 多图输入

图片服务需加 `--vision`。用户消息可交错放置 `text` 和 `image_url` 内容块，每次请求最多 8 张、合计 8192 个图像 token，同时受上下文及请求体上限约束。仅接收内联 PNG/JPEG data URL。视觉模式限 batch 1，关闭历史复用及草稿。暂不支持视频、外部 URL 或 EXL3。

## 长输入混推

下面以官方 INT4、单卡混推且关闭 DFly 为例。以 16K 代码输入为主可先试 `--chunk 2048`，以 64K 为主可先试 `--chunk 4096`。省略 `--cache` 由引擎按可用显存规划。不同显卡、专家预算和 CPU 配置需要重新对照。原生 MLA 和默认注意力的浮点运算顺序不同，切换时需要重新对照生成结果。

```bash
"$BIN" "$M" --threads 128 --engram mmap --cache 48 \
  --context 65536 --chunk 4096 --mla native --port 8080
```

## 接入 FastLLM Hub

支持 Launch v1、Engine API v1 和 Metrics v1。引擎在本机加载模型，Hub 负责版本选择、模型管理、预算规划、进程启动和网关。需要含 `fasthy4flash` 注册项的 Hub 构建。两个环境变量都使用绝对路径。

```bash
export FASTLLM_HUB_FASTHY4FLASH="$PWD/out/bin/fasthy4flash"
export FASTLLM_HUB_FASTHY4FLASH_DIR="$M"
# 官方 INT4 双卡，优先选择有双向 P2P 的一对
fastllm-hub serve hy4.1-flash --devices 0,1
# 其他启动示例
fastllm-hub serve hy4.1-flash --context 8K --devices 0 --dry-run --json
fastllm-hub serve hy4.1-flash --context 8K --devices 0 --speculative dfly --draft-tokens 4
# 图片服务单独启动
fastllm-hub serve hy4.1-flash --context 8K --devices 0 --vision on --concurrency 1 --prefix-cache off --speculative off
```

Hub 别名为 `hy4.1-flash`，引擎 ID 为 `fasthy4flash`。本地目录也可选择上文列出的 NVFP4 和 GGUF。也可以省略目录变量并用 `fastllm-hub pull hy4.1-flash` 下载目录中固定版本的 [INT4 权重](https://modelscope.cn/models/Tencent-Hunyuan/Hy4.1-flash-INT4)。请先确认磁盘容量和模型许可。

启动规划默认使用 BF16 KV 和原生 MLA，指定 FP8 KV 时也使用原生 MLA，显存不足时允许专家混推。DFly2.1 需要单槽解码，支持单卡或双卡 TP。多槽模式可传 `--concurrency 2 --speculative off`。

官方 INT4 双卡单槽文本混推使用原生 MLA 时，保留默认并行设置即可自动启用 TP2、EP2 和动态专家交换。主卡存放稠密权重、草稿和 KV，副卡可多放专家。选择 Engram 自动模式会按行读盘，显式选择 `mmap` 或 `cpu` 仍按指定方式加载。冷专家继续存放在主存中。

自动分块从最多 8192 行开始，根据每卡预算、主存、上下文和 KV 驻留量逐级缩小。指定 `--chunk` 后不再自动降档。开启前缀缓存时，此方案保留最多 512 行回退空间。请求需要回退更多行时会重新预填充。

双卡专家混推未指定 `--gpu-memory` 时，启动计划中的专家缓存为估算值。加载稠密权重、草稿、KV 和工作区后，引擎按各卡的实际剩余显存分配专家，先为后续分配和运行保留每卡 1 GiB，支持预取的配置另计预取区。指定 `--gpu-memory` 时按预算规划专家缓存。启动后查看 `PLAN`、`RANK`、`WEIGHTS` 和 `PREFETCH` 核对分块、专家分配、Engram 模式和可预取的层数。可用以下命令在启动前检查能力和内存估算。

```bash
"$BIN" --hub-help
"$BIN" --describe-json
"$BIN" --inspect-json "$M"
echo '{"schema":1,"sm":120,"gpu_mib":68000,"host_mib":200000,"context":8192,"cards":1}' \
  | "$BIN" --plan-json "$M"
```

## 验证

```bash
ctest --test-dir build --output-on-failure
cmake -DBIN="$PWD/$BIN" -DMODEL="$M" -DCACHE=44 -DTHREADS=96 \
  -DMLA=native -DSPREAD=ON -P bench/verify.cmake
```

第二条命令支持官方 INT4 和带 DFly2.1 草稿的 GGUF，报告小样本严格匹配数，并要求相同主模型放置下启用和关闭 DFly2.1 时输出 ID 一致。更多用例见[验收与复测](bench/README.md)。运行日志包含输入和模型输出，分享前请清理隐私信息。
