# MAGI-2 第二阶段实验分支

本分支基于第一阶段 ae0b1a5。当前提供少步推理时间表和一个实验性的像素输出头。两个入口均需显式启用，不修改普通 MAGI-2、DMD2 或 H3 默认行为。没有附带训练权重。请先完成第一阶段 Windows 对照，再用独立 worktree 和构建目录验证本分支。

## 少步推理

`--sampler piflow --steps 2` 或 `--sampler piflow --steps 4` 使用末段长度为其余各段一半的原始时间网格。分别为视频和音频应用现有 shift，然后使用 Tela 公共的 Flow Euler 更新。四步原始网格为 1、5/7、3/7、1/7、0。参考 [LakonLab pi-H3 推理设置](https://github.com/Lakonik/LakonLab/blob/main/docs/piH3.md) 和 [Flow Euler 调度器](https://github.com/Lakonik/LakonLab/blob/main/lakonlab/models/diffusions/schedulers/flow_euler_ode.py)。

预测能力来自训练后的 MAGI-2 速度场。此实现只支持能通过现有 MAGI-2 LoRA 表达的学生模型，未移植 H3 专用的权重替换或训练过程。需要一个专用于该步数的全强度 LoRA，且 safetensors 文件元数据包含 `tela_magi2_piflow=v1-2` 或 `tela_magi2_piflow=v1-4`。不接受动态强度、层掩码或额外 LoRA。标记是本分支的格式约定，不能证明权重经过训练。请勿给 DMD2 或 H3 文件改标记。shift 必须与训练配置一致。没有 DWD 头时继续使用原视频 VAE。

## 直接输出 RGB

`--magi2-dwd <head.safetensors>` 使用独立文件。可以配合 Euler 或上述少步模式。最后一步取条件分支最终视频隐藏行，只保留主视频 token。先执行 RMSNorm（epsilon 为 1e-6）与无偏置线性投影，保留每行 64 个 F32 特征。CUDA 按帧预测 RGB，并跳过视频 VAE。音频保持原解码流程。输出的原始 latent 仍保留，单独调用普通 latent 解码无法重建此像素头输出。

这是本分支定义的低秩线性像素头原型。它没有 H3 的时间嵌入调制或像素细化网络。需要按下面的布局训练并评估块边界、时序和细节。在 482B 配置下，每个投影输入有 24576 个元素。当前 MAGI-2 模型和 H3 权重不能互换。

| 文件项 | 格式 |
|---|---|
| 文件元数据 tela_magi2_dwd | v1-N，N 等于完整步数 |
| magi2_dwd.proj.weight | F32 [64, mhc_dim] |
| magi2_dwd.rgb.weight | F32 [4, 64, 768] |
| magi2_dwd.rgb.bias | F32 [4, 768] |

每个 16×16 块的末维按行、列、RGB 排列。首 token 仅输出 phase 0，其后每个时间位置按 phase 0 至 3 输出四帧。像素裁剪至 [-1, 1] 后映射到 8 位，尾部按原规则复制最后一帧。临时显存包括上述权重、每个主视频 token 256 字节、单帧 RGB 缓冲和异常标志，计入单窗口显存规划。整个视频仍需主存容纳。性能字段 magi2_dwd_ms 包括逐帧回传，隐藏层投影计入 DiT。

两个入口首版都要求 CFG 1、完整单窗口、无 SLG、无缓存、无自定义 knots、无续跑或提前停止。DWD 还要求启用解码，移除 turbo-vae，禁止锁帧、首尾帧、canvas 和 dub。条件不满足时应明确报错。

## Windows 独立验证

在已完成第一阶段验证后执行。保留第一阶段二进制和结果。从自己的 fork 拉取 dev/magi2-piflow-dwd，在独立工作区使用与第一阶段相同的构建依赖。下列命令使用单配置 Ninja。执行后逐条检查退出码。

```powershell
cmake -S native -B build-phase2 -G Ninja -DCMAKE_BUILD_TYPE=Release -DTELA_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-phase2 --target tela-cli test_magi2_distilled test_magi2_host_spec test_magi2_qtip
ctest --test-dir build-phase2 -R '^(magi2_distilled|magi2_host_spec|magi2_qtip)$' --no-tests=error --output-on-failure
cmake -S tools/magi2_low_vram -B build-phase2-tests -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAGI2_CHECK_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-phase2-tests --target dwd_cuda
.\build-phase2-tests\dwd_cuda.exe
compute-sanitizer --tool memcheck --error-exitcode 1 .\build-phase2-tests\dwd_cuda.exe
.\build-phase2\test_magi2_distilled.exe --write-test-head .\grid6.safetensors
```

1. 原样复跑 6 步 DMD2，保留 Turbo VAE。和第一阶段使用同一输入对照，确认没有回归。
2. 合成网格测试使用 482B 模型、短文本生成视频、6 步 Euler、CFG 1、缓存关闭、原 DMD2 LoRA。移除 `--turbo-vae`，加上 `--magi2-dwd .\grid6.safetensors`，使用新输出路径。检查 magi2_dwd_ms、帧数、分辨率、音轨和 16×16 重复渐变。测试头仅使用偏置生成固定网格，用于检查接线和视频输出。独立 CUDA 测试另行验证非零特征、越界帧和 NaN。
3. 负例测试将现有 DMD2 直接传给 `--sampler piflow --steps 4`，预期拒绝缺少专用标记的权重。传给 DWD 错误步数、H3 文件或同时指定 Turbo VAE 也应失败。
4. 取得按本分支约定训练的权重后，分别比较专用少步 LoRA 加 VAE、相同 LoRA 加 DWD。记录实际峰值显存、像素头耗时、端到端耗时、画质和音画同步。不要将合成网格或时间表测试作为少步生成质量证据。
