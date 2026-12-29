# 验收与复测

在源码根目录执行。以下命令使用官方 Hy4.1 Flash INT4 检查点、单卡和 BF16 KV。设置 `M` 为模型目录，按机器容量调整专家预算。所有速度比较都要固定输入、硬件、分块、KV 精度、注意力后端、专家放置和采样方式。

```bash
export CUDA_VISIBLE_DEVICES=0
BIN="$PWD/build/fasthy4flash"
M=/models/Hy4.1-flash-INT4
ctest --test-dir build --output-on-failure
cmake -DBIN="$BIN" -DMODEL="$M" -DCACHE=44 -DTHREADS=96 \
  -DMLA=native -DSPREAD=ON -P bench/verify.cmake
```

`verify.cmake` 读取 [answers.jsonl](answers.jsonl)，逐题比较普通贪心与 DFly2.1 的全部输出 ID，并单独统计和标准答案完全一致的请求数。脚本为官方 INT4 的 DFly 权重额外预留约 1.19 GiB，为 NVFP4 的内置草稿或 GGUF 的独立 DFly2.1 额外预留约 1.59 GiB，使两次运行的主模型专家放置保持一致。省略 `-DSPREAD=ON` 可以测试默认放置。GGUF 可将独立草稿放在模型目录或 `dfly/` 中，也可给 CMake 传 `-DDRAFT_MODEL=/path/to/Hy4.1-flash-DFly2.1-Q8_0.gguf`。

[agent.jsonl](agent.jsonl) 包含三个单路用例。检查第一条是否生成 `get_weather` 调用，第二条是否返回每个 token 的两个候选及对数概率，第三条的 JSON 是否满足指定的 schema。命令只生成工具调用参数，不执行外部工具。

```bash
"$BIN" "$M" --engram mmap --cache 44 --threads 96 --mla native --dfly 0 --suite bench/agent.jsonl
```

## 双卡和四卡混推与交换

无需加载权重即可检查 TP 通信。构建 `relay_test` 后，选择可直连、不可直连和混合拓扑的卡组各运行一次。测试连续和带步长的输入，检查多次 CUDA Graph 回放输出及相邻区域是否正确。以下示例假设 0、1 和 2、3 分别直连，两组之间没有 P2P。

```bash
cmake --build build --target relay_test
CUDA_VISIBLE_DEVICES=0,1 build/relay_test
CUDA_VISIBLE_DEVICES=0,2 build/relay_test
CUDA_VISIBLE_DEVICES=0,1,2,3 build/relay_test
CUDA_VISIBLE_DEVICES=0,2,1,3 build/relay_test
```

启用 `BUILD_TESTING` 并构建 `exchange_test` 后，下面第一条命令使用第 2 号层，分别检查单卡、TP 条带与 EP 整专家。可用官方 INT4、BF16、RadixArk NVFP4 或受支持的 GGUF 检查点。在两卡采用不同预算，连续触发四轮交换。每轮核对 GPU 和 CPU 各槽的权重字节、量化缩放和分片覆盖范围。该测试依赖两张卡和检查点，单独运行。

```bash
CUDA_VISIBLE_DEVICES=0,1 build/exchange_test "$M"
CUDA_VISIBLE_DEVICES=0,1,2,3 build/exchange_test "$M" --tp4
CUDA_VISIBLE_DEVICES=0,1 cmake -DBIN="$BIN" -DMODEL="$M" -DCACHE=26 -DTHREADS=96 \
  -DMLA=native -DTP_EXCHANGE=ON -P bench/verify.cmake
CUDA_VISIBLE_DEVICES=0,1,2,3 cmake -DBIN="$BIN" -DMODEL="$M" -DCACHE=15 -DTHREADS=96 \
  -DMLA=native -DTP=4 -DSPREAD=ON -P bench/verify.cmake
```

`exchange_test --tp4` 额外检查主卡不持有路由专家分片、三张工作卡分片宽度不同的情况。

`TP` 可指定 1、2 或 4。各卡的路由专家预算均为 `CACHE` GiB，草稿预算仅加在主卡上。两次运行从相同放置开始，逐请求比较 `ids`。`TP_EXCHANGE=ON` 默认使用双卡，也可显式传 `-DTP=4`。此时启用 `--exchange auto`，额外核对 `expert_hits`、`expert_lookups` 和 `exchanged`，不可同时启用 `SPREAD`。可使用官方 INT4、RadixArk NVFP4 或 GGUF 加独立草稿。对 GGUF 可传 `-DDRAFT_MODEL="$DRAFT"`。评估内存时分别记录加载峰值、服务期间常驻集和系统文件缓存。

## 单路解码

以下预算针对 72 GB 显卡。运行 [四类短提示](throughput.jsonl) 时忽略 EOS 以固定输出长度。也可以替换为自备 JSONL，其中每行提供 `name`、`ids` 和 `max_tokens`。第一轮单独记录，其余轮次报告中位数及范围。

```bash
common=(--engram mmap --threads 96 --spread --context 8192 --chunk 4096
        --mla native --confidence 0.60 --suite bench/throughput.jsonl --repeat 6 --no-eos)
"$BIN" "$M" "${common[@]}" --cache 57 --dfly 0
"$BIN" "$M" "${common[@]}" --cache 58.18996027 --dfly 4
```

检查 `WEIGHTS` 中的主模型专家占用和 `RESULT` 中的 `cached`。预填充以未缓存输入长度除以首 token 用时。持续解码以输出长度减一除以首 token 之后的耗时，包含草稿、验证和回退。多条请求的综合速度以总有效 token 数除以总解码时间。改变 CPU 和 GPU 的专家分配可能改变生成序列，接受率仅在当前提示和配置内解释。

## 长输入和分层 KV

```bash
cmake -DBIN="$BIN" -DMODEL="$M" -DOUTPUT="$PWD/out/chunks" \
  -DMLA=native -DTHREADS=128 -DEXPERT_GIB=50 -DCONTEXT=65536 \
  '-DINPUTS=1024;4096;8192;16384' '-DCHUNKS=2048;4096' -DREPEATS=5 -P bench/chunks.cmake
cmake -DBIN="$BIN" -DMODEL="$M" -DMLA=native -DOUTPUT="$PWD/out/long" -P bench/long.cmake
build/pipeline_test "$M" 52 96 512 compact
```

`long.cmake` 对比完整 GPU KV 和 512 行热区，分别开启和关闭 DFly2.1，要求四条路径输出一致。流水测试按分块检查两个槽位的预填充、首步解码和回退。原生 MLA 和默认注意力的浮点运算顺序不同，请按后端分别建立对照。

## Runtime 与 Hub

用 [acceptance.json](../acceptance.json) 中声明的测试、指标和算子验收构建。以下命令要求 Runtime 0.2.0 源码、SM120 真机和 Nsight Systems。

```bash
RT=../fastllm-runtime
cmake -S "$RT" -B build-runtime -G Ninja -DCMAKE_BUILD_TYPE=Release -DFLRT_TEST_SM=120
cmake --build build-runtime --parallel 8
cmake -DBUILD="$PWD/build" -DRUNTIME_BUILD="$PWD/build-runtime" -DSM=120 \
  -DLEVEL=release -DTRACE=ON -DMODEL="$M" -P "$RT/acceptance/run.cmake"
```

Hub 的 `tests/engine-v1.mjs` 用于独占的原生服务，检查流式响应、缓存用量、过载和取消。Hub 的 `tests/launch-v1.mjs` 使用空闲的独立 Hub 实例，验证预览、设备选择、实际启动和双路请求。启动与环境变量见 [README](../README.md#接入-fastllm-hub)。调整 CUDA 内核时另见[开发迭代](ITERATION.md)。
