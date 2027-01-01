# Windows 实机交接 · MAGI-2 第一阶段

在 Windows NVIDIA 机器上验证 `alexlooks/tela` 的 `dev/magi2-low-vram` 分支。请先找到本机已成功出片的 6 步命令、原视频、运行日志与模型路径。保留现有工作区、模型和成片。使用独立构建目录和新输出目录。无需训练。未取得同机数据前不要更改默认采样参数。

## 1. 构建和正确性

在 Visual Studio x64 开发环境中，沿用原来成功的 CUDA、编译参数、依赖和 GPU 架构配置。记录 git rev-parse HEAD、GPU、显存、驱动、CUDA、CPU、RAM、模型所在盘和可用空间。确认本机分支包含第一阶段代码。若 Windows 有未提交改动，请用单独的 worktree 做验证。仓库根目录的 PowerShell 示例使用 Ninja。

```powershell
cmake -S native -B build-phase1 -G Ninja -DCMAKE_BUILD_TYPE=Release -DTELA_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-phase1 --target tela-cli test_magi2_qtip test_plan_make test_magi2_dit_weights_and_quantize_test
ctest --test-dir build-phase1 -R '^(magi2_qtip|plan_make)$' --no-tests=error --output-on-failure
.\build-phase1\test_magi2_dit_weights_and_quantize_test.exe --qtip-only
cmake -S tools/magi2_low_vram -B build-phase1-tests -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAGI2_CHECK_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-phase1-tests --target qtip_cuda
.\build-phase1-tests\qtip_cuda.exe
compute-sanitizer --tool memcheck --error-exitcode 1 .\build-phase1-tests\qtip_cuda.exe
compute-sanitizer --tool memcheck --error-exitcode 1 .\build-phase1\test_magi2_dit_weights_and_quantize_test.exe --qtip-only
```

每条命令检查退出码。77 表示未执行设备测试。先通过解包对照、异常输入、对齐检查和 MoE 数值测试，再做整片测试。新代码在同一计算流排完两次解包后记录槽位释放事件，下一批上传须等待该事件。L0 对照会清空压缩输入指针，完整的双槽循环复用还需要实机验证。

## 2. 固定输入对照

使用 Python 3.9 或更新版本。在 PowerShell 把原成功命令从 render 开始逐项放进字符串数组 `$base`，包含 render，去掉可执行文件、步数、LoRA、种子、输出路径和缓存相关参数。保留所有原模型、文本编码器、VAE、提示词、参考图、分辨率、帧数、音频、采样器、CFG、shift 及显存限制。固定为原来的正整数种子。不要把整条命令当成单个参数传入。显式 knots、续跑和部分去噪任务不能直接用于此对照。先用原 checkpoint 复现，若原模型是 W4，再用 QTIP 单独跑一组。

```powershell
$bench = "tools/magi2_low_vram/phase1.py"
$exe = (Resolve-Path ".\build-phase1\tela.exe").Path
$lora = (Resolve-Path ".\models\loras\magi2_dmd2_v3_4-6step_WIP_g0042.safetensors").Path
$seed = 42
# 从已成功的命令填入实际参数，路径以 Windows 本机为准
$base = @("render", "--checkpoint", $checkpoint, "--text-encoder", $encoder, "--prompt", $prompt) + $otherOriginalArgs
$run = @("--tela", $exe, "--dmd2", $lora, "--seed", "$seed")
python $bench @run --out phase1-smoke --dry-run "--" @base
python $bench @run --out phase1-smoke --cases 6-off 4-off "--" @base
python $bench @run --out phase1-cache --cases 6-tea 6-taylor "--" @base
python $bench @run --out phase1-repeat --repeat 3 "--" @base
```

每次实跑必须指定新目录。先确认 dry-run 的命令与上次出片参数一致。脚本固定单个 LoRA 强度 1.0，保留 MAGI-2 运行时 branch。省略 cases 将执行上面四种配置。可额外单测 `--cases 4-reuse`，这是块级复用，需看日志确认实际复用块数。

- 四步下 Tea/Taylor 不允许跳步。显式开启时保留有限值检查，免去历史张量和变化量计算。六步下可测试 Tea/Taylor。多阶段采样器可能禁用它们，分窗也可能限制缓存。若未启用，在同一单阶段采样器下重跑整组基线。
- 每次运行单独启动进程，交替正反顺序。先暖机，记录冷启动和热文件缓存差异。比较至少三次的中位数。保留日志、视频与 results.jsonl。没有确认启用时 cache_hits 为 null。分窗时命中数按各窗口累计。
- 确认 magi2_qtip=1 才能据此评估 QTIP。magi2_loras=1 只表示配置了一个文件。核对实际 LoRA 路径和加载日志。检查视频可完整解码、时长、帧数和音轨，逐帧对比同种子画面细节、主体、运动、闪烁、音画同步。至少再测一个种子。四步质量下降明显时保留六步。
- 额外用同一个 6 步输入与上一版 a295e6f 的独立构建比对，旧版直接运行原命令并保存日志。脚本依赖新增性能字段。对比同配置重复渲染的解码像素或潜变量，排查槽位提前释放引起的错帧或不稳定。用低显存配置强制流式传输并确认 tiers，覆盖双槽紧张场景。若出现错误，先记录最小复现和时间线。

## 3. 分析瓶颈

安装 Nsight Systems，确保构建能找到 nvtx3/nvToolsExt.h。检查系统盘及输出盘有足够的跟踪空间。先只跑一次较短的原比例视频。

```powershell
python $bench @run --out phase1-trace --trace --cases 6-off "--" @base
```

- dit_s 包含采样等待，vae_s 是解码阶段，包含相关准备和音频。wall_s 包括进程启动和编码。peak_vram 来自 Tela，同时用 nvidia-smi 采样记录整卡占用。
- h2d_bytes 和 h2d_sum_s 统计整个进程的 CUDA 主机到设备拷贝。qtip_unpack_sum_s 为匹配到的解包内核累计时长。tela.io.direct_sum_s、cached、mapped 对应直接读取、缓存读取、映射内存搬运的线程池累计时长。缺失字段代表没有采到对应事件。它们可与 GPU 计算互相重叠，不能相加当作总耗时，缓存读取也不等同于物理磁盘读取。
- 同步用 Windows 性能记录器采集 Disk I/O 和 File I/O，在 WPA 中按进程和模型文件筛选，核对实际磁盘读取字节和等待。查看 Nsight 时间线上 HtoD 是否覆盖前一个头的 GEMM、是否存在空洞。开启跟踪的运行单独归档。
- 交付对照表，列出每组实际步数、缓存命中、DiT、VAE、端到端、峰值显存、画质判断和失败原因。分别报告 8 GB、12 GB 实测或标为未测。不要提交模型、个人路径、提示词、成片和跟踪文件到公开仓库。
