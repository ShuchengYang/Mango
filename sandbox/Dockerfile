# docker_apis/sandbox

# Choose Python base matching your sandbox conda env (e.g., 3.9)
FROM python:3.11-slim

WORKDIR /docker_app_sandbox

# Install potential system deps (adjust if needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    wget \
    gnupg \
    ca-certificates \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    git \
    && update-ca-certificates \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* 
# Clean up apt cache

### 新增/修改开始 ###
# --- 安装 NVIDIA CUDA Toolkit (版本 12.6) ---
# !!! 版本号根据你的截图确定为 12.6 !!!
ARG CUDA_VERSION_MAJOR_MINOR=12.6
ARG CUDA_VERSION_SHORT=12-6 
# 注意这里的格式是 主版本号-次版本号
ARG CUDA_DEBIAN_FRONTEND=noninteractive

# 下载并添加 NVIDIA apt 仓库密钥和配置 (适用于 Debian 11)
# 注意: 如果 CUDA 12.6 的 keyring 文件名或路径变了，这里可能需要更新，但通常是向后兼容的
RUN wget https://developer.download.nvidia.com/compute/cuda/repos/debian11/x86_64/cuda-keyring_1.1-1_all.deb && \
    dpkg -i cuda-keyring_1.1-1_all.deb && \
    rm cuda-keyring_1.1-1_all.deb && \
    apt-get update

# 安装 CUDA 开发工具包 12.6
RUN apt-get install -y --no-install-recommends \
    cuda-toolkit-${CUDA_VERSION_SHORT} \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 设置 CUDA 环境变量 (指向 CUDA 12.6)
ENV CUDA_HOME=/usr/local/cuda-${CUDA_VERSION_MAJOR_MINOR}
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
# ---------------------------------------------
### 新增/修改结束 ###


# Install Python dependencies from requirements.txt
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


# Copy sandbox application code
COPY . /docker_app_sandbox 
# Copies everything from sandbox dir into /docker_app_sandbox in the container

# 确保 src 目录存在（你说 src 与 Dockerfile 同级）
# 并把 checkpoint 下载到指定目录
ARG DEPTH_ANYTHING_URL="https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/main/depth_anything_v2_vitb.pth"
RUN mkdir -p /docker_app_sandbox/src/tools/depth_estimator/checkpoints \
 && wget -nv -O /docker_app_sandbox/src/tools/depth_estimator/checkpoints/depth_anything_v2_vitb.pth "$DEPTH_ANYTHING_URL"


# =================================================================== #
# =============== 依照官方标准方法安装 Depth Anything V2 ================ #
# =================================================================== #
# 这个 RUN 指令在一个层里完成了所有步骤，以保持镜像整洁并减少层数
RUN echo "Cloning and installing Depth Anything V2..." && \
    # 1. 克隆官方仓库。由于 WORKDIR 是 /docker_app_sandbox，
    #    仓库将被克隆到 /docker_app_sandbox/Depth-Anything-V2
    git clone https://github.com/DepthAnything/Depth-Anything-V2.git && \
    \
    # 2. 使用 cd 进入克隆的目录，并安装其依赖
    #    我们用 && 将命令链接在一起，确保它们在同一个上下文中执行
    cd Depth-Anything-V2 && \
    \
    # 3. 使用 Conda 环境中的 pip 安装 requirements.txt
    #    这将把所有依赖包装到你的 Conda 环境中
    pip install -r requirements.txt && \
    echo "Depth Anything V2 installed successfully!"

ENV PYTHONPATH="/docker_app_sandbox/Depth-Anything-V2"
# =================================================================== #
# ============================ 修改结束 ============================ #
# =================================================================== #

# --- 安装 Segment Anything 2 (新增的部分) ---
RUN echo "Cloning and installing Segment Anything 2 (SAM2)..." && \
    git clone https://github.com/facebookresearch/sam2.git && \
    cd sam2 && \
    pip install -e . && \
    echo "Segment Anything 2 (SAM2) installed successfully!"

# 追加 SAM2 的路径到 PYTHONPATH
ENV PYTHONPATH="${PYTHONPATH}:/docker_app_sandbox/sam2"

# for orientation_estimator 
ENV PYTHONPATH="${PYTHONPATH}:/docker_app_sandbox/src/tools/orientation_estimator"
# onnxruntime, rembg, and huggingface-hub are installed via the main requirements.txt

# ENV PYTHONPATH="/docker_app_sandbox/sam2"

# Install Toolsbase
RUN pip install -e .
#RUN pip install dds-cloudapi-sdk gradio

# Expose the INTERNAL port sandbox_server.py will listen on
EXPOSE 8006

# Command to run your dino1p5 server inside the container
# Make sure sandbox_server.py listens on 0.0.0.0 and port 8003
CMD ["uvicorn", "sandbox_server:app", "--host", "0.0.0.0", "--port", "8006"]
# Ensure this matches how you run sandbox_server.py!