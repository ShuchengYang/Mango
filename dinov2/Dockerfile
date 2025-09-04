# my_docker_apis/dinov2_app/Dockerfile

# Match Python version used in your dinov2_env
FROM python:3.10-slim


# Install basics and potential dependencies (like libgl1 for graphics libraries)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    wget \
    git \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* # Clean up apt cache

WORKDIR /docker_app_dinov2

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 1) 先把 dinov2 运行必需的依赖装上（与它 setup 里的版本一致/兼容）
# 2) 再安装 dinov2 本体，但不解析依赖（避免拉到 cuml）
RUN pip install --no-cache-dir --no-deps \
    'git+https://github.com/facebookresearch/dinov2.git@main'


# Copy pre-downloaded models and cache
COPY . /docker_app_dinov2

# Expose the internal port specified in dinov2_server.py
EXPOSE 8004

# Command to run the server
CMD ["uvicorn", "dinov2_server:app", "--host", "0.0.0.0", "--port", "8004"]