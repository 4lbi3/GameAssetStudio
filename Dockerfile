FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ARG COMFYUI_COMMIT=cdbb7ff516edcaca402a13e6ce9f28dbed743c0b
ARG COMFYUI_GGUF_COMMIT=6ea2651e7df66d7585f6ffee804b20e92fb38b8a

WORKDIR /workspace

RUN git init /workspace/ComfyUI \
    && git -C /workspace/ComfyUI remote add origin https://github.com/comfyanonymous/ComfyUI.git \
    && git -C /workspace/ComfyUI fetch --depth 1 origin "${COMFYUI_COMMIT}" \
    && git -C /workspace/ComfyUI checkout FETCH_HEAD

WORKDIR /workspace/ComfyUI

# Install PyTorch built against CUDA 13.0 for RTX 5070 Ti (Blackwell sm_120) support
RUN pip3 install --no-cache-dir \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu130

RUN pip3 install --no-cache-dir -r /workspace/ComfyUI/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu130

# Install ComfyUI-GGUF custom node for GGUF quantized models (Qwen-Image-2512 & Qwen-Image-Edit-2511)
RUN git init /workspace/ComfyUI/custom_nodes/ComfyUI-GGUF \
    && git -C /workspace/ComfyUI/custom_nodes/ComfyUI-GGUF remote add origin https://github.com/city96/ComfyUI-GGUF.git \
    && git -C /workspace/ComfyUI/custom_nodes/ComfyUI-GGUF fetch --depth 1 origin "${COMFYUI_GGUF_COMMIT}" \
    && git -C /workspace/ComfyUI/custom_nodes/ComfyUI-GGUF checkout FETCH_HEAD \
    && pip3 install --no-cache-dir -r /workspace/ComfyUI/custom_nodes/ComfyUI-GGUF/requirements.txt \
       gguf sentencepiece protobuf

# Install GPU ONNX Runtime for MIT BiRefNet cutouts and aiohttp for the Studio UI/API server
RUN pip3 install --no-cache-dir onnxruntime-gpu aiohttp

# Optional SageAttention 2.x CUDA 13 build for selective Wan 2.2 acceleration across
# Ampere (sm_86, RTX 30-series), Ada (sm_89, RTX 40-series), and Blackwell (sm_120, RTX 50-series).
# Global sage-attention CLI flag remains disabled on CMD so Qwen-Image keeps native PyTorch bf16 SDPA;
# StudioPatchSageAttention applies SageAttention 2.x selectively to Wan 2.2 UNETs when v2+ is present.
ARG INSTALL_SAGEATTN2=1
ARG SAGEATTN_REF=v2.2.0
ARG SAGEATTN_CUDA_ARCH="8.6;8.9;12.0"
RUN if [ "${INSTALL_SAGEATTN2}" = "1" ]; then \
        pip3 install --no-cache-dir ninja nvidia-cuda-nvcc==13.0.88 nvidia-nvvm==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-cuda-cccl==13.0.85 && \
        CUDA_HOME=/usr/local/lib/python3.12/site-packages/nvidia/cu13 && \
        NVCC_BIN=$(find /usr/local/lib/python3.12/site-packages/nvidia -name nvcc -type f | head -n 1) && \
        NV_TARGET=$(find /usr/local/lib/python3.12/site-packages/nvidia -path '*/nv/target' -type f | head -n 1) && \
        test -n "${NVCC_BIN}" && test -n "${NV_TARGET}" && \
        CCCL_INC=$(dirname "$(dirname "${NV_TARGET}")") && \
        mkdir -p "${CUDA_HOME}/bin" && \
        if [ "${NVCC_BIN}" != "${CUDA_HOME}/bin/nvcc" ]; then ln -sf "${NVCC_BIN}" "${CUDA_HOME}/bin/nvcc"; fi && \
        if [ ! -e "${CUDA_HOME}/lib64" ] && [ -d "${CUDA_HOME}/lib" ]; then ln -sfn "${CUDA_HOME}/lib" "${CUDA_HOME}/lib64"; fi && \
        CUDART_SO=$(find "${CUDA_HOME}/lib" -maxdepth 1 -name 'libcudart.so.*' | head -n 1) && \
        test -n "${CUDART_SO}" && \
        if [ ! -e "${CUDA_HOME}/lib/libcudart.so" ]; then ln -sf "$(basename "${CUDART_SO}")" "${CUDA_HOME}/lib/libcudart.so"; fi && \
        echo "${CUDA_HOME}/lib" > /etc/ld.so.conf.d/nvidia-cu13.conf && ldconfig && \
        export CUDA_HOME="${CUDA_HOME}" && \
        export PATH="${CUDA_HOME}/bin:${PATH}" && \
        export LD_LIBRARY_PATH="${CUDA_HOME}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" && \
        export CPATH="${CCCL_INC}:${CUDA_HOME}/include${CPATH:+:${CPATH}}" && \
        git clone --depth 1 --branch "${SAGEATTN_REF}" https://github.com/thu-ml/SageAttention.git /tmp/SageAttention && \
        cd /tmp/SageAttention && \
        sed -i 's/c++17/c++20/g' setup.py && \
        TORCH_CUDA_ARCH_LIST="${SAGEATTN_CUDA_ARCH}" \
        CXXFLAGS="-std=c++20 -O3 -I${CCCL_INC}" \
        CFLAGS="-std=c++20 -O3 -I${CCCL_INC}" \
        NVCC_APPEND_FLAGS="--threads 4 -include cassert -I${CCCL_INC}" \
        MAX_JOBS=4 \
        pip3 install --no-build-isolation --no-cache-dir . && \
        cd /workspace/ComfyUI && \
        rm -rf /tmp/SageAttention && \
        python3 -c "import importlib.metadata, sageattention; print('Built SageAttention:', getattr(sageattention, '__version__', importlib.metadata.version('sageattention')))" && \
        pip3 uninstall -y nvidia-cuda-nvcc nvidia-cuda-cccl nvidia-cuda-crt nvidia-nvvm; \
    fi

ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH}

EXPOSE 8188 8190

# Note: Global sage-attention CLI flag is intentionally omitted so Qwen-Image stays on native PyTorch 2.14.1+cu130 bf16 SDPA while Wan 2.2 selectively uses StudioPatchSageAttention.
CMD ["python3", "main.py", "--listen", "0.0.0.0", "--port", "8188", "--preview-method", "none", "--fast", "fp8_matrix_mult", "cublas_ops", "--disable-fast-disk", "--reserve-vram", "2.5", "--cache-lru", "1"]
