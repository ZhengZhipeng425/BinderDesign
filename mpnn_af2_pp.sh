#!/bin/bash
export PATH=/home/zzheng/mambaforge/bin:/home/zzheng/mambaforge/condabin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

source /home/zzheng/mambaforge/etc/profile.d/conda.sh

set -e

# ============================================================================
# 🔧 基础环境
# ============================================================================

BASE_PATH="/home/zzheng/work"
SILENT_PATH="${BASE_PATH}/silent_tools"
MPNN_PATH="${BASE_PATH}/dl_binder_design/mpnn_fr"
AF2_DIR="${BASE_PATH}/dl_binder_design/af2_initial_guess"

# ⭐ 你只需要改这个
WHOLE_PIPELINE_DIR="$1"
RFDIFFUSION_OUTPUT_DIR="${WHOLE_PIPELINE_DIR}/RF_results"

OUTPUT_DIR="${WHOLE_PIPELINE_DIR}"
mkdir -p "${OUTPUT_DIR}"

echo "Using RFdiffusion results from:"
echo "${RFDIFFUSION_OUTPUT_DIR}"


# ============================================================================
# 🧬 Module 1: ProteinMPNN
# ============================================================================

echo "============================================================================"
echo "Module 1: ProteinMPNN"
echo "============================================================================"

conda activate proteinmpnn_binder_design

# 👉 把 RFdiffusion 的 pdb 转成 silent
"${SILENT_PATH}/silentfrompdbs" \
    "${RFDIFFUSION_OUTPUT_DIR}"/*.pdb \
    > "${OUTPUT_DIR}/rf.silent"

# 👉 跑 MPNN
python "${MPNN_PATH}/dl_interface_design.py" \
    -silent "${OUTPUT_DIR}/rf.silent"

# 👉 重命名
mv out.silent "${OUTPUT_DIR}/mpnn_results.silent"

conda deactivate

# ============================================================================
# 🧬 Module 2: AlphaFold2
# ============================================================================

echo "============================================================================"
echo "Module 2: AlphaFold2"
echo "============================================================================"

conda activate dl_binder_design

# CUDA（保留你原来的设置）
export PATH=/usr/local/cuda-11.4/bin:$PATH
export CUDA_HOME=/usr/local/cuda-11.4
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"

# 👉 跑 AF2
python "${AF2_DIR}/predict.py" \
    -silent "${OUTPUT_DIR}/mpnn_results.silent"

# 👉 整理输出
mv out.silent "${OUTPUT_DIR}/af2_predictions.silent"

bash "${SILENT_PATH}/silentextract" \
    "${OUTPUT_DIR}/af2_predictions.silent"

mkdir -p "${OUTPUT_DIR}/af2_pdb"
mv *.pdb "${OUTPUT_DIR}/af2_pdb"

mv out.sc "${OUTPUT_DIR}/af2_predictions.sc" || true
mv check.point "${OUTPUT_DIR}/" || true

conda deactivate

# ============================================================================
# ✅ Done
# ============================================================================

echo "============================================================================"
echo "Pipeline Completed"
echo "Results in: ${OUTPUT_DIR}"
echo "============================================================================"