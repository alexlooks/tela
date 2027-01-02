# MAGI-2 DMD2 Phase 1.7 · Windows WorkBuddy 速度验证

基于 Phase 1.6 的 `f9cfcff`，含 WB 的嵌入式 Python 和构建修复。独立目录，沿用已成功的便携 CUDA、VS x64、Ninja 和 Python 环境，保留所有旧目录和成片。逐条检查退出码，异常时先留日志。目标是同质量下缩短生成整片的时间。没有修改默认推理参数。

## 先做小模型对照

```powershell
git clone --single-branch -b dev/magi2-dmd2-phase1-7 https://github.com/alexlooks/tela.git Tela-p17
Set-Location Tela-p17
git rev-parse HEAD
$tools = "tools/magi2_low_vram"
cmake -S native -B build17 -G Ninja -DCMAKE_BUILD_TYPE=Release -DTELA_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build17 --target tela-cli test_magi2_qtip test_plan_make test_magi2_dit_weights_and_quantize_test
ctest --test-dir build17 -R '^(magi2_qtip|plan_make)$' --no-tests=error --output-on-failure
cmake -S $tools -B check17 -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAGI2_CHECK_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build check17
ctest --test-dir check17 --output-on-failure
$test = ".\build17\test_magi2_dit_weights_and_quantize_test.exe"
& $test --qtip-only
& $test --qtip-bench
compute-sanitizer --tool memcheck --error-exitcode 1 $test --qtip-only
compute-sanitizer --tool initcheck --error-exitcode 1 $test --qtip-only
compute-sanitizer --tool racecheck --error-exitcode 1 $test --qtip-only
```

86 对应这台 RTX 3070 Ti Laptop。其他机器按实际架构设置。独立测试请构建全部目标，核对 budget、budget_qtip、core_tier_plan 是否执行。77 表示跳过。没有出现 `PASS direct QTIP MMA parity` 时不要认定直接解码已通过。保留 NVCC 的寄存器、spill 和共享内存报告。

微基准使用四专家小模型，每块 32、256、768 个 token，重复同一批路由 1 或 4 块。CUDA Event 计入每头一次权重准备及上、下投影，三条路径轮换，9 组各 5 次取中位数。直接解码与融合激活输出必须逐位相等。此测试不含 H2D、路由、combine、磁盘和视频编码。重点先看 256 token × 4 块，平均每个专家每块 128 个路由对，接近整片 4096 × 8 / 256。真实尾块更小，路由分布也不同。

| case | 实验参数 | 行为 |
|---|---|---|
| 6-dense | 默认 | 之前的六步基线 |
| 6-fused | `--qtip-fused on` | 保留整头 INT8 权重，启用融合激活，允许在小 L2 卡上实测 |
| 6-direct | `--qtip-direct on` | 每头先计算行步长与缩放，再把 2-bit 编码直接解到 Tensor Core 共享内存块 |
| 6-prefetchauto | `--qtip-prefetch auto` | 用设定带宽、槽大小和规划器的每片计算时间估算额外预取槽 |
| 6-prefetch0 至 6-prefetch3 | `--qtip-prefetch 0` 至 `3` | 在最低槽数上增配，预算不足时减少，0 仍有基本流水线 |

两个融合开关互斥，均要求 SM80+、标准 QTIP、单窗口、分块关闭。直接解码省去每头 768 MiB 的 INT8 权重暂存，另需约 9 MiB 行统计。重复解码和更长的压缩槽占用可能使它变慢。默认保留原预取策略，auto 使用本机 WB 测得的 11.5 GB/s，手动渲染可用 `--qtip-gbps` 覆盖。未接入稀疏上传。Phase 1.6 的离线估计仅省 0.09 秒，暂不增加逐层同步。

## 再测整片

从 Phase 1.6 成功命令复用 PowerShell 的 `$base` 字符串数组，含 render 和模型、编码器、VAE、原提示词、540p 16:9、26 帧、Euler、shift 7/3、原 CFG、6gb 显存与 10gb 内存预算。移除原步数、种子、输出、LoRA、Spark、缓存、分块、路由和续跑选项。使用原 checkpoint 与 LoRA 的绝对路径。

```powershell
$exe = (Resolve-Path ".\build17\tela.exe").Path
$lora = "D:\Tela\models\loras\magi2_dmd2_v3_4-6step_WIP_g0042.safetensors"
$run = @("--tela", $exe, "--dmd2", $lora, "--seed", "42", "--monitor-gpu", "0")
$bench = "$tools/phase1.py"
python $bench @run --out preview17 --dry-run --cases 6-dense 6-fused 6-direct "--" @base
python $bench @run --out pair17 --cases 6-dense 6-fused "--" @base
```

1. 先确认打印命令与原任务一致。若微基准显示 direct 更有希望，将第二条命令中的 6-fused 换成 6-direct。微基准明显落后的路径可以先不跑长片。若希望对比预取，用 6-dense 和 6-prefetchauto 单独成组，查看实际 qtip_slots、分层和 H2D。
2. 每组使用新目录。对比 26 帧解码像素、动作和音频。融合激活可能改变舍入，与原始 dense 的画质和数值需要另验。若有偏差追加两条带独立 --resume-dir 的诊断任务，定位首个分歧步。断点与 Nsight 任务不用于速度排名。
3. --monitor-gpu 使用 nvidia-smi 每秒记录温度、SM 时钟、GPU 利用率、软件与硬件热降频，保留 CSV。检测到热降频、状态不可用、监控提前退出或采样不足时不纳入自动排名。若机器再次持续降频，先停止长片扫描，保留微基准和已完成记录。不要关闭温控。核对实际 GPU 编号。
4. 对值得复测的路径用 --repeat 3，脚本交替顺序。回传提交号、微基准输出、逐帧对照、results.jsonl、CSV 和异常日志。主要比较 median_wall_seconds，同时查看 DiT、峰值显存和时钟，避免跨不同热状态推断加速倍数。
