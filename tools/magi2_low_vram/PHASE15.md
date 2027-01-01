# MAGI-2 DMD2 Phase 1.5 · Windows WorkBuddy 实测

分支为 `alexlooks/tela` 的 `dev/magi2-dmd2-phase1-5`，基于第一阶段 `ae0b1a54`。不依赖 pi-Flow/DWD 分支，无需训练。实验开关默认关闭。保留原工作区、成片和模型，使用新目录。以下命令在 PowerShell 运行，任一命令异常先保留日志并停止该组测试。

## 1. 独立构建

在已配置 MSVC、Ninja、CUDA 的开发环境运行。若采用 HTTPS，可替换仓库地址。记录提交、GPU、驱动、CUDA、RAM、显存、磁盘和预算。

```powershell
git clone --branch dev/magi2-dmd2-phase1-5 --single-branch https://github.com/alexlooks/tela.git Tela-p15
Set-Location Tela-p15
git rev-parse HEAD
$tools = "tools/magi2_low_vram"
cmake -S native -B build15 -G Ninja -DCMAKE_BUILD_TYPE=Release -DTELA_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build15 --target tela-cli test_magi2_qtip test_plan_make test_magi2_dit_weights_and_quantize_test
ctest --test-dir build15 -R '^(magi2_qtip|plan_make)$' --no-tests=error --output-on-failure
cmake -S $tools -B check15 -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAGI2_CHECK_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build check15
ctest --test-dir check15 --output-on-failure
compute-sanitizer --tool memcheck --error-exitcode 1 .\check15\qtip_cuda.exe
compute-sanitizer --tool initcheck --error-exitcode 1 .\check15\qtip_cuda.exe
compute-sanitizer --tool memcheck --error-exitcode 1 .\build15\test_magi2_dit_weights_and_quantize_test.exe --qtip-only
```

独立 CUDA 测试覆盖 512/2048 列、跨块重复路由、两头隔离、命中行逐字节对比、未命中哨兵以及融合 DP4A 点积。融合原型只做单向量 GEMV，尚未替换 MoE 批量 GEMM。退出码 77 表示跳过设备测试。Python 3.9+ 可跑基准，两个文件转换工具还需 NumPy 1.22+。用 `python -B "$tools/test_phase15.py" -v` 检查有无跳过。

## 2. 同机对照

按 [第一阶段说明](WORKBUDDY.md) 从成功命令准备 `$base` 字符串数组，包含 render 和 QTIP checkpoint。用单窗口、Euler、CFG 1、视频/音频 shift 7/3，禁用 SLG、额外 LoRA 和跨步复用。移除原命令里的步数、种子、LoRA、输出、step-cache、Spark、路由及续跑参数。保留日志和性能输出。首次用短视频，之后复测原片。每组用新目录。

```powershell
$exe = (Resolve-Path ".\build15\tela.exe").Path
$lora = "D:\Tela\models\loras\magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"
$run = @("--tela", $exe, "--dmd2", $lora, "--seed", "42")
$bench = "$tools/phase1.py"
python $bench @run --out smoke15 --dry-run --cases 6-dense 6-select 6-routes "--" @base
python $bench @run --out smoke15 --cases 6-dense 6-select 6-routes "--" @base
python "$tools/routes.py" smoke15/6-routes-1.log --slots 0 256 1024 4096 8192 > routes15.json
python $bench @run --out speed15 --repeat 3 --cases 6-dense 6-select 6-spark50 6-spark30 6-spark20 6-spark10 "--" @base
```

- 先比较 6-dense 与 6-select 的逐步 latent 和解码帧。可在两条打印出的命令上分别追加独立的 `--resume-dir`，比较各步 video_xt、audio_xt，避免把容器时间戳当差异。若非确定性，先重复 dense 测基线漂移。异常时保留首个差异步，用 compute-sanitizer initcheck 复现选择解包整片。检查 CUDA Graph 回放和低显存双槽换入。
- `--moe-profile on` 每次前向有额外下载和同步，排除在计时之外。解析器要求 6 步各 36 层，层号 2–37。coverage 为各头实际使用的不同专家数占比，reuse 为本步活跃专家中上步也活跃的占比，首步除外。LRU 以层、头、专家为键，头内先查再按编号插入，容量按专家个数计算。仅模拟命中率，未按 token 加权。当前 `--qtip-selective on` 只跳过未用行解包，仍整头上传并分配完整 INT8 缓冲。
- Spark 档位为 topk 0.5/0.3 配 warmup 0.33，0.2/0.1 配 0.17。看 magi2_spark 和 results.jsonl，未激活的档位不排名。另跑 --trace 组用 Nsight 核对实际 kernel 和 H2D。记录各档 DiT 中位数、端到端时间、峰值显存、分层、动作、细节、闪烁、音画同步。8 GB 与 12 GB 分开报，注明物理显存和软件预算。

## 3. 两个独立实验

**静态合并**。仅支持单文件 QTIP 基座的 W4A8 ConvRot256 稠密层与 DMD2 v3 强度 1。先把原模型绝对路径赋给 `$checkpoint`。预检只验证结构与预计输出长度。仅在有约 140 GB 额外空间且磁盘允许单个大文件时执行完整写出。

```powershell
python "$tools/fold_dmd2.py" $checkpoint $lora folded15.safetensors --dry-run
python "$tools/fold_dmd2.py" $checkpoint $lora folded15.safetensors
.\check15\qtip_loader.exe folded15.safetensors
```

使用原六步 dense 命令，更换 checkpoint 并删除 --lora，核对 magi2_loras=0。逐层把 B×A 加入旋转域并重新量化为逐行 INT8，未改动的张量按原始字节复制。可能有量化误差和更高上传开销。对比原始运行时分支的质量与耗时。中断后确认进程已退出再处理残留 .partial 文件。

**动态分辨率**。仅测试无参考的单窗口文生视频，固定 6 步 Euler、完整默认时间表、相同模型、DMD2、提示词、帧数、音频和种子。移除原有尺寸参数。每段使用独立输出。示例先用 540p 正方形预设跑两步，接着以 720p 正方形预设跑余下四步。

1. 在六步 dense 命令上追加 `--resolution 540p --aspect-ratio 1:1 --resume-dir low15 --stop-after-step 2`。确认得到 720×720 的第 2 步文件。
2. 运行 `python "$tools/resize_step.py" low15/step_02.safetensors up15.safetensors 960 960 --seed 42002`。
3. 从原六步 dense 命令追加 `--resolution 720p --aspect-ratio 1:1 --resume up15.safetensors`，不带 stop 参数。另跑同尺寸直接六步和同尺寸断点续跑对照。两段耗时、转换、读写与重载都计入总耗时。

脚本只放大视频 latent，保留音频和调度元数据。双线性插值后按独立噪声假设补偿方差，可能引入闪烁。不要使用自定义 knots、局部降噪或历史采样器。回传日志、原命令、对照帧和异常，未实测前不更改默认值。
