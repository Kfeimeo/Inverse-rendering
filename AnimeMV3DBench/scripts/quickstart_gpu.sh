#!/usr/bin/env bash
# 在带 NVIDIA GPU 的 Linux / WSL2 机器上一键完成：安装环境 → 下载权重 → 检查 → 运行 benchmark。
#
# 用法：
#   bash scripts/quickstart_gpu.sh                                  # 默认角色 data/inputs/character_001，全部方法
#   bash scripts/quickstart_gpu.sh data/inputs/my_character         # 指定角色目录
#   METHODS="visual_hull trellis lgm" bash scripts/quickstart_gpu.sh   # 只装 / 只跑部分方法
#
# 说明：
#   - 建议先安装 Miniconda / Mamba：这样每个环境会自动装入与其 PyTorch 匹配的 CUDA Toolkit（见 environments/*.yaml 的 conda 一节）。
#   - 某个方法安装或下载失败不会中断其它方法；失败原因看 logs/setup_<env>.log。
#   - 全部方法的环境 + 权重约需 80–120 GB 磁盘；Pixal3D-MV 的权重有 22 GB，按需取舍。
set -u
cd "$(dirname "$0")/.."

INPUT="${1:-data/inputs/character_001}"
METHODS="${METHODS:-visual_hull trellis instantmesh lgm hunyuan3d_2mv pixal3d_mv normal_remesh generative_refine}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[警告] 没有找到 nvidia-smi：依赖 CUDA 的方法将无法安装 / 运行（只有 visual_hull 和 CPU 后备路径可用）。"
fi

python3 scripts/setup.py --method main || { echo "主环境安装失败，见 logs/setup_main.log"; exit 1; }

for m in $METHODS; do
  [ "$m" = "visual_hull" ] && continue
  echo "================ 安装 $m ================"
  python3 scripts/setup.py --method "$m" || echo "[失败] $m 的环境安装失败（继续其它方法）"
  envs/main/bin/python scripts/download_weights.py --method "$m" || echo "[失败] $m 的权重下载失败（继续其它方法）"
done

envs/main/bin/python scripts/check_environment.py

LIST="$(echo $METHODS | tr ' ' ',')"
envs/main/bin/python scripts/run_benchmark.py --input "$INPUT" --methods "$LIST"
echo
echo "结果: outputs/$(basename "$INPUT")/<方法>/    报告: outputs/_reports/$(basename "$INPUT")/report.html"
echo "Notebook: envs/main/bin/python -m jupyter lab notebooks/benchmark.ipynb"
