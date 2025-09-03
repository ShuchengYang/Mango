# my_docker_apis/CLIP/Dockerfile

# Choose Python base matching your clip conda env (e.g., 3.9)
FROM python:3.9-slim

WORKDIR /docker_app_clip

# Install potential system deps (adjust if needed)
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 && rm -rf /var/lib/apt/lists/*

# Setup conda environment
ENV CONDA_ENV_PATH /opt/conda_env_clip 
# Unique path for this env
RUN mkdir -p $CONDA_ENV_PATH
COPY environment.tar.gz .
RUN tar -xzf environment.tar.gz -C $CONDA_ENV_PATH && rm environment.tar.gz
ENV PATH $CONDA_ENV_PATH/bin:$PATH

# Copy clip application code
COPY . /docker_app_clip 
# Copies everything from clip_app dir into /app

# Expose the INTERNAL port clip_server.py will listen on (use a DIFFERENT port than sam2)
EXPOSE 8002

# Command to run your CLIP server inside the container
# Make sure clip_server.py listens on 0.0.0.0 and port 8002
CMD ["uvicorn", "clip_server:app", "--host", "0.0.0.0", "--port", "8002"]
# Ensure this matches how you run clip_server.py!