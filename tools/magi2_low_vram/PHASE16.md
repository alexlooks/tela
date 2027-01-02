# MAGI-2 DMD2 Phase 1.6 · WorkBuddy 实机验证

分支 `dev/magi2-dmd2-phase1-6`，从 Phase 1.5 的 `14a1acd` 直接派生。保留 Windows 正在测试的目录和输出。以下均在独立目录运行。无需训练或转换权重。目标是在 8–12 GB 卡上比较能否跑完、峰值显存、速度和逐步结果。

## 1. 构建与 CUDA 验证

使用已验证的 VS x64、CUDA、Ninja 和 Python 3.9+ 环境。沿用原来的额外编译参数。每步检查退出码，77 表示设备测试未执行。有异常先保留命令与日志，停止该组测试。

```powershell
git clone --single-branch -b dev/magi2-dmd2-phase1-6 https://github.com/alexlooks/tela.git Tela-p16
Set-Location Tela-p16
git rev-parse HEAD
nvidia-smi
$tools = "tools/magi2_low_vram"
cmake -S native -B build16 -G Ninja -DCMAKE_BUILD_TYPE=Release -DTELA_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build16 --target tela-cli test_magi2_qtip test_plan_make test_magi2_dit_weights_and_quantize_test
ctest --test-dir build16 -R '^(magi2_qtip|plan_make)$' --no-tests=error --output-on-failure
cmake -S $tools -B check16 -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAGI2_CHECK_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build check16
ctest --test-dir check16 --output-on-failure
.\build16\test_magi2_dit_weights_and_quantize_test.exe --qtip-only
foreach ($tool in @("memcheck","initcheck")) {
  compute-sanitizer --tool $tool --error-exitcode 1 .\check16\qtip_cuda.exe
  if ($LASTEXITCODE) { throw "QTIP device test failed" }
  compute-sanitizer --tool $tool --error-exitcode 1 .\build16\test_magi2_dit_weights_and_quantize_test.exe --qtip-only
  if ($LASTEXITCODE) { throw "QTIP MoE test failed" }
}
```

独立 CUDA 测试覆盖 512/2048 列、跨组路由、空组、尾块、选择性掩码切换、步长缓存和 CUDA Graph 重放。L0 测试用四专家小模型对比分组与原有整头路径的 BF16 输出，设备支持时也跑融合激活版本。先通过这些测试，再运行视频。

## 2. 固定输入基准

按 [Phase 1.5 测试说明](PHASE15.md) 从已成功出片的命令准备 PowerShell 字符串数组 `$base`。以 render 开头，使用原 QTIP 2-bit checkpoint、单窗口、Euler、CFG 1、视频和音频 shift 7/3。去掉步数、种子、输出、LoRA、路由、分块、Spark、缓存和续跑参数。禁用 SLG 和 Hessian 捕获。把示例路径和种子替换为实机原值，确认首条命令打印的变量都已展开。

```powershell
$exe = (Resolve-Path ".\build16\tela.exe").Path
$lora = "D:\Tela\models\loras\magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"
$run = @("--tela", $exe, "--dmd2", $lora, "--seed", "42")
$bench = "$tools/phase1.py"
python $bench @run --out preview16 --dry-run --cases 6-dense 6-block64 6-select64 "--" @base
python $bench @run --out smoke16 --cases 6-dense 6-block64 6-select64 "--" @base
python $bench @run --out speed16 --repeat 3 --cases 6-dense 6-block256 6-block128 6-block64 6-block32 6-blockauto 6-select64 "--" @base
```

- 若基线 OOM，先单独运行 6-block32 并保留原始失败记录。再缩短视频做可跑通的同输入对照。每次使用新输出目录，避免覆盖。另跑一次原 Phase 1.5 基线，核对默认路径。
- 在打印的两条命令中分别追加独立的 `--resume-dir`，比较同一步的 video_xt、audio_xt。先测两次 dense 的自然漂移。记录首个分歧、最大绝对误差、相对 L2、输出帧及音画差异。对比时不要把断点保存计入性能数据。
- 核对 results.jsonl 中 block、chunk、rows、max_token_chunks 和显存分层。至少覆盖一次 rows > chunk 的任务和一次单块任务。记录卡型、物理显存、驱动、CUDA、软件预算、峰值显存、DiT 及端到端中位时间、冷启动时间。需要 Nsight 时另加 --trace，保留原始报告，不把跟踪耗时计入排名。
- 单独跑 `6-select64` 对比 `6-block64` 检查选择解包。用原 W4 模型跑默认路径回归，再确认显式指定分块会拒绝非 QTIP 权重。

## 3. 参数与开销

`--qtip-block off` 为默认值，保留整头解包与提前释放上传槽位的行为。分块要求每头 256 个 QTIP 专家。auto 在规划前按可用预算选择实验档位。预算已考虑显存上限及当时可用空间，可能低于显卡标称容量。自动选择不保证最快，也不会在 OOM 后自动重试。

| 参数 | auto 可用预算 | 每头 INT8 权重缓冲 |
|---|---|---:|
| off | 不适用 | 768 MiB |
| 32 | ≤ 8 GiB | 64 MiB |
| 64 | > 8 至 10 GiB | 128 MiB |
| 128 | > 10 至 12 GiB | 256 MiB |
| 256 | > 12 GiB | 512 MiB |

两次投影按顺序共用同一块缓冲。表内不含激活、路由、压缩上传槽位和行缩放。节省的空间可能被显存规划器用于增加常驻权重或放大 token 块，实际峰值不一定下降。

每个 token 块先路由，按专家组划分计算任务，保留原始 token 和输出位置。同一投影的激活只量化一次。多 token 块时首块解包同时保存每行 FP32 步长，后续块复用，额外占每头 4.5 MiB。该缓存仅在同一头内有效。分块模式会按 token 块重新解码权重，且压缩权重需保留到该头计算完毕。多次解包及延迟释放可能抵消收益。没有同机实测之前保留默认值。

## 4. 用已有路由日志评估传输

可直接读取 Phase 1.5 的 6-routes-1.log。没有日志时使用新分支采集。示例 12 GB/s 和 5 微秒仅为敏感度分析输入，请再代入本机测得的连续复制带宽和每次复制固定成本。

```powershell
python $bench @run --out routes16 --cases 6-routes "--" @base
$log = "routes16/6-routes-1.log"
python "$tools/transfer_plan.py" $log --gbps 12 --launch-us 5 --slots 0
python "$tools/transfer_plan.py" $log --gbps 12 --launch-us 5 --slots 1 --ranges plan16.jsonl
```

规划器按 36 层、16 头和 6 步回放。每个专家包含两个投影各自的编码、行缩放和相对缩放，共 854016 字节。区间按每个张量头切片起点计算，左闭右开。间隔传输成本小于一次复制开销时合并。每头另计两张 LUT，碎片太多时回退到一次整头复制。slots 是每层每头保留的专家数量，1 槽总计约 469 MiB，优先保留本步仍命中的专家。

输出的 full_bytes、planned_bytes 和 model_planned_s 是全流式传输假设下的模拟值，未计入常驻层、掩码回读、主机拼装、磁盘、同步或计算重叠。运行时仍整头上传。请回传路由摘要、实测 H2D 和 Nsight 时间线，决定是否继续接入稀疏上传。
