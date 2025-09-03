from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
import torch
import clip
from PIL import Image
import io
import numpy as np
import os  # <-- Import the os module

from typing import List


app = FastAPI()
device = None
model = None
preprocess = None

@app.on_event("startup")
async def load_model():
    global device, model, preprocess
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- MODIFICATION START ---
    # Define the path to the pre-downloaded model file
    # Assumes 'checkpoints' is a subdirectory in the same directory as clip_server.py
    # MAKE SURE the filename 'ViT-B-32.pt' matches your actual downloaded file name
    model_filename = "ViT-B-32.pt"
    # Construct the path relative to the script location
    model_path = os.path.join("checkpoints", model_filename)

    print(f"Attempting to load CLIP model from local path: {model_path}")

    # Optional but recommended: Check if the file exists before loading
    if not os.path.exists(model_path):
        # If running inside docker, check absolute path based on WORKDIR /app
        abs_model_path = os.path.abspath(os.path.join("/app", model_path))
        print(f"Model not found at relative path, checking absolute path: {abs_model_path}")
        if not os.path.exists(abs_model_path):
             error_msg = f"ERROR: CLIP model file not found at {model_path} or {abs_model_path}. Ensure it was copied into the Docker image."
             print(error_msg)
             # Decide how to handle: raise error, exit, or fallback (not recommended here)
             # raise FileNotFoundError(error_msg) # Option 1: Raise error, app won't start
             return # Option 2: Silently fail startup (app likely won't work)
        else:
             model_path = abs_model_path # Use the found absolute path

    try:
        # Load the model directly from the file path
        model, preprocess = clip.load(model_path, device=device)
        print(f"CLIP model loaded successfully from local file on {device}")
    except Exception as e:
        print(f"ERROR: Failed to load CLIP model from {model_path}: {str(e)}")
        # Handle loading failure appropriately
        raise e # Re-raise the exception to prevent app from starting incorrectly
    # --- MODIFICATION END ---


@app.post("/clip-predict")
async def predict_clip(
    image: UploadFile = File(...),
    text_prompts: str = Form("a diagram,a dog,a cat") # 默认提示文本
):
    try:
        # Ensure model is loaded before processing
        if not model or not preprocess:
             return JSONResponse(
                 status_code=503, # Service Unavailable
                 content={"status": "error", "message": "Model is not loaded"}
             )

        # 读取并预处理图像
        image_data = await image.read()
        pil_image = Image.open(io.BytesIO(image_data)).convert("RGB")
        image_tensor = preprocess(pil_image).unsqueeze(0).to(device)

        # 处理文本输入
        text_list = [t.strip() for t in text_prompts.split(",") if t.strip()]
        if not text_list:
            return JSONResponse(
                status_code=400,
                content={"error": "At least one text prompt is required"}
            )

        text_tokens = clip.tokenize(text_list).to(device)

        # 执行推理
        with torch.no_grad():
            image_features = model.encode_image(image_tensor)
            text_features = model.encode_text(text_tokens)

            logits_per_image, _ = model(image_tensor, text_tokens)
            probs = logits_per_image.softmax(dim=-1).cpu().numpy()

        # 构建响应
        results = {
            "probabilities": np.round(probs[0].tolist(), 5).tolist(), # 保留5位小数
            "top_label": {
                "index": int(np.argmax(probs)),
                "label": text_list[np.argmax(probs)],
                "probability": float(np.max(probs))
            }
        }

        return JSONResponse({"status": "success", **results})

    except Exception as e:
        # Log the exception for debugging
        print(f"Error during prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": "Internal server error during prediction"} # Avoid sending raw error messages to client
        )

@app.post("/global_match")
async def global_match(
    ref_img: UploadFile = File(...),
    candidate_files: List[UploadFile] = File(...)
):
    """
    用 CLIP 对 reference 与多张 candidate 做全局语义匹配。
    返回最相似候选图的 idx。
    """
    if model is None:
        return JSONResponse(status_code=503, content={"status": "error", "msg": "model not loaded"})

    # ---------- 0. 读图 ----------
    img_data = await ref_img.read()
    def to_feat(img_data):
        pil = Image.open(io.BytesIO(img_data)).convert("RGB")  # 异步读取
        tensor = preprocess(pil).unsqueeze(0).to(device)               # (1,3,224,224)
        with torch.no_grad():
            feat = model.encode_image(tensor)                          # (1,D)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu()

    ref_feat = to_feat(img_data)  
    cand_data = [await f.read() for f in candidate_files]                                # (1,D)
    cand_feats = torch.cat([to_feat(f) for f in cand_data], dim=0)  # (N,D)

    # ---------- 1. 相似度 ----------
    sims = (100 * ref_feat @ cand_feats.T).softmax(dim=-1)             # (1,N)
    best_idx = int(sims.argmax())

    return {"status": "success", "matched_index": best_idx}



# This part remains the same, ensuring it runs on port 8002 when executed directly
if __name__ == "__main__":
    import uvicorn
    # Ensure the host and port match your Docker/Nginx setup for consistency
    # When running via Docker CMD, this block isn't executed, but it's good for direct testing
    uvicorn.run(app, host="0.0.0.0", port=8002)