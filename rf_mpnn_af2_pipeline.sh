#!/bin/bash

export PATH=/home/zzheng/mambaforge/bin:/home/zzheng/mambaforge/condabin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

source /home/zzheng/mambaforge/etc/profile.d/conda.sh

# export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
# export PATH=/home/zzheng/mambaforge/bin:/home/zzheng/mambaforge/condabin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
# source /home/zzheng/mambaforge/etc/profile.d/conda.sh



# ============================================================================
# RFdiffusion + ProteinMPNN + AF2 Pipeline
# ============================================================================

set -e

# ============================================================================
# Module 1: Define Base Paths and Runtime Paths
# ============================================================================

BASE_PATH="/home/zzheng/work/BinderDesign"

LolC_BINDER_DIR="${BASE_PATH}/LolC_binder_30to60aa"


RFDIFFUSION_PATH="${BASE_PATH}/RFdiffusion"
RFDIFFUSION_OUTPUT_DIR="${LolC_BINDER_DIR}/RF_results"

LOLC_PDB="${BASE_PATH}/LolComplex_7ARM.pdb"

SILENT_PATH="${BASE_PATH}/silent_tools"

MPNN_PATH="${BASE_PATH}/dl_binder_design/mpnn_fr"
AF2_DIR="${BASE_PATH}/dl_binder_design/af2_initial_guess"


# Create directories if they don't exist
mkdir -p "${LolC_BINDER_DIR}" "${RFDIFFUSION_OUTPUT_DIR}" 

echo "============================================================================"
echo "Pipeline Started"
echo "Base Path: ${BASE_PATH}"
echo "============================================================================"

# ============================================================================
# Module 2: RFdiffusion
# ============================================================================

# Initialize conda for this shell session
eval "$(conda shell.bash hook)"



conda activate SE3nv

# 3️⃣ 🔥 清理所有你之前加的 CUDA 污染
unset CUDA_HOME
unset XLA_FLAGS

# ❗关键：不要乱拼 LD_LIBRARY_PATH
# 只保留 conda 的
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
export CUDA_VISIBLE_DEVICES=0,1,2,3


python "${RFDIFFUSION_PATH}/scripts/run_inference.py" \
    inference.output_prefix="${RFDIFFUSION_OUTPUT_DIR}/RF_results" \
    inference.input_pdb="${LOLC_PDB}" \
    'contigmap.contigs=[C2-212/C217-397/0 30-60]' \
    'ppi.hotspot_res=[C175,C173,C178,C163,C182]' \
    inference.num_designs=5 \
    denoiser.noise_scale_ca=0.5 \
    denoiser.noise_scale_frame=0.5

conda deactivate

# ============================================================================
# Module 3: ProteinMPNN
# ============================================================================

echo ""
echo "============================================================================"
echo "Module 3: ProteinMPNN"
echo "============================================================================"

conda activate proteinmpnn_binder_design

export CUDA_VISIBLE_DEVICES=0,1,2,3

# Do silent processing of RFdiffusion output to prepare for ProteinMPNN

# Expand all .pdb files in RFdiffusion output directory
# NOTE: no space between directory and *.pdb
"${SILENT_PATH}/silentfrompdbs" "${RFDIFFUSION_OUTPUT_DIR}"/*.pdb \
    > "${LolC_BINDER_DIR}/RF_results.silent"


# TODO: Add your ProteinMPNN commands here, using the processed silent file as input

python "${MPNN_PATH}/dl_interface_design.py" -silent "${LolC_BINDER_DIR}/RF_results.silent"

# Rename the silent file to indicate it's the MPNN output for clarity in the AF2 step
mv "out.silent" "${LolC_BINDER_DIR}/mpnn_results.silent"


conda deactivate

# ============================================================================
# Module 4: AlphaFold2 Structure Prediction
# ============================================================================

echo ""
echo "============================================================================"
echo "Module 4: AlphaFold2 Structure Prediction"
echo "============================================================================"

conda activate dl_binder_design

export CUDA_VISIBLE_DEVICES=0,1,2,3

export PATH=/home/zzheng/mambaforge/envs/dl_binder_design/bin:$PATH

# CUDA
export PATH=/usr/local/cuda-11.4/bin:$PATH
export CUDA_HOME=/usr/local/cuda-11.4
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"

which python
python --version
which ptxas
ptxas --version
# TODO: Add your AlphaFold2 commands here

python "${AF2_DIR}/predict.py" -silent "${LolC_BINDER_DIR}/mpnn_results.silent"

# Rename the output out.silent to indicate it's the AF2 prediction for clarity
mv "out.silent" "${LolC_BINDER_DIR}/af2_predictions.silent"

# extract the predicted PDBs from the AF2 silent file
bash "${SILENT_PATH}/silentextract" "${LolC_BINDER_DIR}/af2_predictions.silent"

mkdir -p "${LolC_BINDER_DIR}/af2_predictions_pdb"
mv "${BASE_PATH}"/*.pdb "${LolC_BINDER_DIR}/af2_predictions_pdb"
mv out.sc "${LolC_BINDER_DIR}/af2_predictions.sc"
mv "check.point" "${LolC_BINDER_DIR}"



conda deactivate

# ============================================================================
# Pipeline Complete
# ============================================================================

echo ""
echo "============================================================================"
echo "Pipeline Completed"
echo "============================================================================"
