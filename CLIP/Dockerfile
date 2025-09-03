# my_docker_apis/CLIP/Dockerfile

# Choose Python base matching your clip conda env (e.g., 3.9)
FROM python:3.9-slim

WORKDIR /docker_app_clip

# Install potential system deps (adjust if needed)
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy clip application code
COPY . /docker_app_clip 
# Copies everything from clip_app dir into /app

# Expose the INTERNAL port clip_server.py will listen on
EXPOSE 8002

# Command to run your CLIP server inside the container
CMD ["uvicorn", "clip_server:app", "--host", "0.0.0.0", "--port", "8002"]