# MAGI-2 低显存实验

基于 Tela 7e02bfb。原生 MAGI-2 加载器与 MoE 已接入 QTIP-2。此目录提供独立构建的验证工具。当前工作区采用 Git 稀疏检出，只取本轮开发依赖。需要构建完整 Tela 时先在仓库根目录运行 `git sparse-checkout disable`，该操作需要联网。

## 第一阶段性能验证

[Windows WorkBuddy 执行清单](WORKBUDDY.md) 包含 DMD2 四步和六步对照、缓存测试、低显存回归、Nsight Systems 及磁盘跟踪。使用 `phase1.py` 生成同种子测试。QTIP 解包改用四字节合并写入，压缩槽位在解包完成后可供异步上传复用。未修改默认步数或缓存策略，实机速度和画质待测。

### 实机实测摘要（Windows，sm_86，8 GB 显存 / 32 GB 内存）

- 正确性：`magi2_qtip`、`plan_make` 通过；`--qtip-only` 输出 `PASS QTIP MoE INT8 TC (cos=0.999950)`；`qtip_cuda` 通过；两个 `compute-sanitizer --tool memcheck` 均为 0 错误。
- 与上一版 `a295e6f` 对照：同种子同参数下 1 步与 6 步输出均逐像素一致（PSNR 99 dB，MAE 0），未发现槽位提前释放造成的错帧或不稳定。
- 6 步（`euler`、`shift 7/3`、DMD2 LoRA 1.0、`--vram-budget 6gb --ram-budget 10gb`，896×512×26 帧）：DiT 990.8 s、VAE 13.7 s、峰值显存 5.33 GiB、流式 614/617 块（vram:3, tier1:10, tier2:604）。旧版同配置 1059.7 s，差异在热噪声范围内。
- 4 步同配置 DiT 747.5 s；画面可用，但细节和锐度低于 6 步，按官方建议不宜作为默认，保留 6 步。
- 步级缓存：6 步下 `tea`、`taylor` 均 0 命中（音频 `rel_l1` 约 0.239，高于 0.22 阈值；6 步窗口本身也过短），开启后 DiT 1120.1 s / 1087.8 s 反而更慢；默认仍为 `off`。
- 显存与 I/O：单步读取约 137.3 GB，等于模型文件大小，每步完整流式一遍；`--ram-budget 24gb` 仅多钉 28 块（tier1:38）且未加速；`--ram-budget 4gb`（tier1:2）仍可完成单步渲染。
- 瓶颈：持续渲染时 GPU 因 89–90 ℃ 触发 SW thermal slowdown，SM 时钟由 1590 MHz 降到 210 MHz；冷态单步 DiT 66.1 s，热平衡后 165–187 s。属整机散热限制，与代码改动无关。Nsight Systems 在无管理员权限时因 DxgKrnl ETW 无法启动，本次未取得 CUPTI 跟踪。

## 支持范围

使用现有的 MAGI-2 推理入口。加载器根据每个专家矩阵的 `.comfy_quant` 自动识别 `qtip_tcq_2bit`，无需额外开关。仅支持 512 和 2048 两种行宽、64 列一组、ConvRot 256、L/S/V/R 为 10/64/2/2、全局 F32[1024,2] 码本。每一层的 W_gate_up 和 W_down 必须都用 QTIP，稠密层可以保留 W4A8。混合专家层、QTIP 1.5 和 EntroPack 未接入。

磁盘、主存和显存中的权重块保留压缩数据。当前专家头的两个矩阵解包后按行重新量化为 INT8，行缩放保存在独立的临时空间。后续复用已有 ConvRot 与 INT8 MoE 运算。原始权重文件不变。非有限的码本乘积会将对应行标记为 NaN 缩放，加载阶段未扫描全部张量内容。

## Mac 本地验证

在本目录运行以下命令。

```sh
cmake -S . -B /tmp/magi2-host -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/magi2-host
ctest --test-dir /tmp/magi2-host --output-on-failure
/tmp/magi2-host/budget --qtip
./check_sample.sh /tmp/magi2-host/qtip_test
```

最后一条需要联网，读取固定版本的 [QTIP 权重](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/blob/779c34e843616c5d485be68ba2c516f01a937bb0/magi2_qtip_2bit.safetensors) 的八段数据，共 34,112 字节。脚本使用 HTTP Range，检查返回范围，结束后删除临时样本。离线测试不依赖此文件。

样本来自 block.layers.2.mlp.moe_mlp 的第一个专家，包含 W_gate_up 的 64×512 和 W_down 的 16×2048 个值。参考解码按行重置 10 位状态，低半字节在前，每 64 个值共享一个 E4M3FN 缩放系数。并行实现从相邻字节计算码本索引，和顺序实现逐值比对。RMS 基准仅适用于上述样本。参照[社区解码布局](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/main/backend/int8_experts.py)。样本 INT8 重量化相对 L2 误差分别为 0.722% 和 0.806%，仅代表这些权重。

可用 `/tmp/magi2-host/qtip_loader /path/to/magi2_qtip_2bit.safetensors` 读取本地文件做元数据检查。返回 0 表示识别为 QTIP，3 表示识别为其他格式，1 表示加载或验证失败。

若已下载上述固定版本，可运行 `/tmp/magi2-host/qtip_test /path/to/magi2_qtip_2bit.safetensors`。测试会通过 Tela 加载配置，按生产加载器的分头规则定位两个矩阵，从文件读取相同的八段数据并检查解码结果。其他版本请只用 qtip_loader 检查格式，权重不同会导致 RMS 比对失败。

## 显存与内存预算

`budget` 直接调用上游 plan_vram 和 plan_tiers。默认模拟 36 层 × 16 头，每块 432 MiB，共 576 块；固定开销 2048 MiB、基础工作区 3584 MiB、上传缓冲 128 MiB、66769 行。每 token 工作区来自原生 482B 配置。块大小为压力测试参数，不代表 QTIP 文件布局。未包含完整模型其他权重、编码、VAE、驱动和桌面实际占用。

可自定义参数，依次为可用显存、可锁页主存、固定开销、基础工作区、上传缓冲、行数及单块大小。除行数外单位均为 MiB。退出码 2 表示该场景放不下，1 表示参数或不变量检查失败。

```sh
/tmp/magi2-host/budget 7168 20480 2048 3584 128 66769 432
/tmp/magi2-host/budget 11264 49152 2048 3584 128 66769 432
```

8 和 12 GiB 各预留 1 GiB。输出中 min 是合成场景的流式最低预算，peak 是规划峰值，ring 是流式缓冲，chunk 是 MoE 分块行数，gpu、host、disk 只统计合成权重的分配量。disk 不代表实测读取量。测试还覆盖纯流式预算刚好够用、少一个字节、全部常驻及权重总量守恒。

加上 `--qtip` 后，单头压缩权重占 208.516 MiB，INT8 展开和行缩放共占 772.5 MiB。保留默认固定开销、基础工作区与上传缓冲后，流式预算下限向上取整为 7008 MiB。可用 7168 MiB 时每块 3072 行，11264 MiB 时每块 4096 行。此结果不能确定整机最低显存。

## NVIDIA 机器验证

在装有 CMake、Ninja、CUDA 12.8 或更新版本和兼容 C++20 编译器的 Linux 或 Windows 开发终端运行。以下命令只构建解码对照测试，不下载权重。

```sh
cmake -S . -B build-gpu -G Ninja -DMAGI2_CHECK_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_BUILD_TYPE=Release
cmake --build build-gpu --target qtip_cuda
ctest --test-dir build-gpu -R "^qtip_cuda$" --output-on-failure
compute-sanitizer --tool memcheck --error-exitcode 1 ./build-gpu/qtip_cuda
```

独立 CUDA 测试调用生产解码内核，对照 CPU 顺序解码，检查两种行宽、零行和异常缩放。统一内存仅用于测试。

在完整仓库根目录执行以下命令，运行原生加载与 MoE 集成测试。采用 Ninja 单配置构建。Windows 下可执行文件加 .exe。

```sh
cmake -S native -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTELA_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-native --target test_magi2_qtip test_magi2_dit_weights_and_quantize_test
ctest --test-dir build-native -R '^magi2_qtip$' --output-on-failure
./build-native/test_magi2_dit_weights_and_quantize_test --qtip-only
compute-sanitizer --tool memcheck --error-exitcode 1 ./build-native/test_magi2_dit_weights_and_quantize_test --qtip-only
```

原生测试生成小型混合精度文件，绑定第二个专家头并计算路由、上下投影和 SwiGLU7。支持融合的 GPU 还会比较融合路径。FP64 对照使用 GPU 解包后的权重，需与上述独立解码测试配合。退出码 77 表示缺少可用设备。

## 本机验证边界

Mac arm64 已验证 CPU 测试、真实样本及基于真实文件头和抽样量化描述生成的稀疏测试文件。稀疏文件中仅填入量化描述与上述样本，其余权重未下载。普通构建及 ASan/UBSan 构建均通过 6 项测试（含 Python 脚本测试）和文件样本比对。用 LLVM 22 和 CUDA 12.8 头文件交叉编译了 sm_86、sm_89、sm_120 的解码和 MoE PTX，再用 NVIDIA ptxas 12.8.93 汇编为六个 cubin。C++ 调用端通过语法检查。尚未用 NVCC 链接、在 NVIDIA 设备执行、测量显存峰值或完整生成音视频。
