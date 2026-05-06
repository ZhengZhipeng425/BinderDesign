#!/bin/bash
export PATH=/home/zzheng/mambaforge/bin:/home/zzheng/mambaforge/condabin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

source /home/zzheng/mambaforge/etc/profile.d/conda.sh

set -e

BASE_PATH="/home/zzheng/work"
LolC_BINDER_DIR="${BASE_PATH}/New_LolC_binder"

RFDIFFUSION_PATH="${BASE_PATH}/RFdiffusion"
RFDIFFUSION_OUTPUT_DIR="${LolC_BINDER_DIR}/RF_results"

LOLC_PDB="${BASE_PATH}/LolComplex_7ARM.pdb"

NUM_GPUS=4
DESIGNS=600
PER_GPU=$((DESIGNS / (NUM_GPUS - 1)))

mkdir -p "${RFDIFFUSION_OUTPUT_DIR}"

echo "🚀 Parallel RFdiffusion started..."

# ================================
# RFdiffusion 并行
# ================================
for ((i=1; i<NUM_GPUS; i++)); do
(
    GPU=$i

    export CUDA_VISIBLE_DEVICES=$GPU
#
    # echo "👉 GPU $GPU running designs $START to $((START+PER_GPU))"
#

    source /home/zzheng/mambaforge/etc/profile.d/conda.sh
    conda activate SE3nv

    unset CUDA_HOME
    unset XLA_FLAGS
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib

    python "${RFDIFFUSION_PATH}/scripts/run_inference.py" \
        inference.output_prefix="${RFDIFFUSION_OUTPUT_DIR}/RF_${GPU}" \
        inference.input_pdb="${LOLC_PDB}" \
        'contigmap.contigs=[C2-212/C217-397/0 70-100]' \
        'ppi.hotspot_res=[C175,C173,C178,C163,C182]' \
        inference.num_designs=${PER_GPU} \
        denoiser.noise_scale_ca=0.5 \
        denoiser.noise_scale_frame=0.5

    conda deactivate
) &
done

wait

echo "✅ RFdiffusion finished"

# ================================
# 合并 PDB
# ================================
echo "📦 Collecting PDBs..."

mkdir -p "${RFDIFFUSION_OUTPUT_DIR}/all"
find "${RFDIFFUSION_OUTPUT_DIR}" -name "*.pdb" -exec cp {} "${RFDIFFUSION_OUTPUT_DIR}/all/" \;

# ================================
# ProteinMPNN（多GPU并行版本）
# ================================
echo "🧬 Running ProteinMPNN (Multi-GPU)..."

source /home/zzheng/mambaforge/etc/profile.d/conda.sh

conda activate proteinmpnn_binder_design

# =========================================================
# Step 1: PDB → silent
# =========================================================
"${BASE_PATH}/silent_tools/silentfrompdbs" \
    "${RFDIFFUSION_OUTPUT_DIR}/all/"*.pdb \
    > "${LolC_BINDER_DIR}/RF_results.silent"

# =========================================================
# Step 2: split silent for multi-GPU
# =========================================================
SPLIT_DIR="${LolC_BINDER_DIR}/mpnn_split"
mkdir -p $SPLIT_DIR

# ⚠️ 每个文件大约50个结构（你可以调）
split -l 50 "${LolC_BINDER_DIR}/RF_results.silent" ${SPLIT_DIR}/mpnn_

echo "📦 Silent split done"

# =========================================================
# Step 3: multi-GPU MPNN
# =========================================================
NUM_GPUS=3
i=0

for f in ${SPLIT_DIR}/mpnn_*; do
(
    GPU=$((i % NUM_GPUS + 1))
    export CUDA_VISIBLE_DEVICES=$GPU

    echo "👉 MPNN file $f on GPU $GPU"

    conda run -n proteinmpnn_binder_design \
    python "${BASE_PATH}/dl_binder_design/mpnn_fr/dl_interface_design.py" \
        -silent "$f"

    # rename output to avoid overwrite
    mv out.silent "${f}_out.silent"

) &

((i++))
done

wait

# =========================================================
# Step 4: merge results
# =========================================================
cat ${SPLIT_DIR}/*_out.silent > "${LolC_BINDER_DIR}/mpnn_results.silent"

echo "🎉 ProteinMPNN done"

conda deactivate

# ================================
# AF2 并行（关键优化点）
# ================================
echo "🧠 Running AF2 in parallel..."

split -l 200 "${LolC_BINDER_DIR}/mpnn_results.silent" split_

i=1
for f in split_*; do
(
    export CUDA_VISIBLE_DEVICES=$((i % NUM_GPUS))

    source /home/zzheng/mambaforge/etc/profile.d/conda.sh
    conda activate dl_binder_design

    export CUDA_HOME=/usr/local/cuda-11.4
    export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"

    python "${BASE_PATH}/dl_binder_design/af2_initial_guess/predict.py" \
        -silent "$f"

    mv out.silent "${LolC_BINDER_DIR}/af2_${i}.silent"

    conda deactivate
) &

((i++))
done

wait

echo "🎉 Pipeline Finished"
