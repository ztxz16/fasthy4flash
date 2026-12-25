# 内核开发与迭代计时

快速测试使用单卡、单请求和固定的专家分区。先在本机架构上编译，最终验收另外构建正式版。开发工具和正式推理共用同一套 C++/CUDA 实现，不需要 Python 或 PyTorch。

## 第一级，算子检查

```bash
cmake -S . -B dev -G Ninja -DCMAKE_BUILD_TYPE=Release -DHY4_DEVELOPMENT=ON -DHY4_SM=120
cmake --build dev --target grouped_test hy_iter --parallel 8
dev/grouped_test attention
```

按改动选择 `attention`、`mla`、`index`、`experts` 或 `projection`。不带参数会跑完五组。修改代码后先重新编译对应目标。只想测整模型时可直接编译 `hy_iter` 或 `fasthy4flash`，无需等待测试目标。

| 关注点 | 主要源码 |
| --- | --- |
| 滑窗和分块预填充 | `prefill.cuh`、`prefill.cu` |
| 原生 MLA | `mla_mma.cuh`、`mla_mma.cu` |
| 稀疏索引打分、候选筛选 | `indexer.cuh`、`selection.cu` |
| 专家分组、W1 和 W2 | `routes.cu`、`grouped.cuh` |
| FP8 预填充、小批验证 | `projection.cuh`、`projection.cu`、`matmul.cu` |

## 第二级，权重常驻

在 Linux 上运行。第一个终端指定模型和专家显存预算。下面以 48 GiB 专家预算为例。显存较小或增加工作区时请相应调低预算。

```bash
export CUDA_VISIBLE_DEVICES=0
M=/models/Hy4.1-flash-INT4
dev/hy_iter "$M" 48 128 4096 65536 native
```

位置参数依次为模型目录、专家 GiB、CPU 线程数、分块、上下文、MLA 后端和可选的 KVMem 行数。后五项默认值依次为 128、4096、65536、`native`、0。后端还可用 `off`，编入 FlashInfer 时也可用 `flashinfer`。固定采用 Engram mmap、BF16 KV 和紧凑滑窗。等待 `RESIDENT` 后，在同一终端输入一行。

```text
4096 0 1
```

三个数分别是输入长度、首个预测之后的解码步数和重复次数。0 步只测预填充和首个预测。输入长度也可以替换为 `@case.json`，该文件包含单个带整数数组 `ids` 的 JSON 对象。每次只读一条，直接复用完整用例中的 token ID。第四列可指定二进制 logits 输出文件。路径不能含空白字符。

改动内核后在第二个终端的同一源码目录里执行下面的命令，等待链接成功。

```bash
cmake --build dev --target hy_iter --parallel 8
```

在第一个终端再次输入同一行。每条命令都从构建目录加载新引擎，借用进程内唯一的权重分区，重建工作区和 CUDA Graph，并单独预热一个 token。重复测试前重置序列。打印 `DONE` 时本轮引擎已销毁，库已卸载。每次重新链接应在两条命令之间完成。权重布局、加载逻辑、工具本身、编译配置或启动参数变化时，用 `quit` 退出并重新启动。检测到布局签名不匹配会拒绝执行。

要检查输出，可在同一进程修改代码前后分别运行下面两行，每次都等到 `DONE`。

```text
8193 12 1 before.bin
8193 12 1 after.bin
```

在另一个终端用 `cmp before.bin after.bin` 逐字节比较。示例每个文件含 13 组完整 FP32 词表分数。只做性能测试时省略文件名，避免按步导出影响计时。合成输入与 `hy_probe` 采用相同的固定序列。工具只从本地可信的构建目录加载代码，不随正式版安装。

## 第三级，独立进程验收

使用独立的构建目录，默认关闭开发入口。运行全套 CTest 后再测目标工作负载。多卡、DFly、动态换入、并发和服务接口均用正式程序验收。

```bash
cmake -S . -B release -G Ninja -DCMAKE_BUILD_TYPE=Release -DHY4_SM=120
cmake --build release --parallel 8
ctest --test-dir release --output-on-failure
release/fasthy4flash "$M" --engram mmap --cache 48 --threads 128 \
  --chunk 4096 --context 65536 --mla native --suite bench/throughput.jsonl
```

测进程首次结果时省略 `--warm`。它会额外跑完整的预热集。稳态吞吐测试再加 `--warm bench/throughput.jsonl --repeat 3`。确认输出中的 `cached` 为 0，并把首次加载、预热和稳态耗时分开记录。
