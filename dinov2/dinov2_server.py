# dinov2_server.py
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
import torch, io, json
from PIL import Image
from typing import List
from torchvision import transforms

from dinov2.models import build_model_from_cfg
from dinov2.utils.config import get_cfg
from dinov2.utils.utils import load_pretrained_weights

app = FastAPI()

# ──────────────── 全局常量 ────────────────
PATCH_SIZE   = 14          # ViT-B patch 大小
RESIZE_SIZE  = 224         # 训练时输入尺寸
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
MODEL, EMBED = None, None  # 在 startup 中赋值


# ──────────────── 工具函数 ────────────────
def compute_iou(boxA, boxB):
    """IoU 计算，box=[x1,y1,x2,y2]"""
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter + 1e-6)


def best_patch_by_iou(ref_box, orig_size):
    """把 ref_box 投射到 224×224 后，找到 IoU 最大的 patch id"""
    w, h       = orig_size
    sx, sy     = RESIZE_SIZE / w, RESIZE_SIZE / h
    ref_scaled = [ref_box[0]*sx, ref_box[1]*sy, ref_box[2]*sx, ref_box[3]*sy]

    grid, best, best_iou = RESIZE_SIZE // PATCH_SIZE, 0, 0.0
    for r in range(grid):
        for c in range(grid):
            patch = [c*PATCH_SIZE, r*PATCH_SIZE,
                     (c+1)*PATCH_SIZE, (r+1)*PATCH_SIZE]
            iou   = compute_iou(ref_scaled, patch)
            if iou > best_iou:
                best, best_iou = r*grid + c, iou
    return best


prep = transforms.Compose([
    transforms.Resize((RESIZE_SIZE, RESIZE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406),
                         std =(0.229, 0.224, 0.225)),
])


# ──────────────── 启动时加载模型 ────────────────
# @app.on_event("startup")
# async def load_model():
#     global MODEL, EMBED
#     cfg = get_cfg("./dinov2/configs/eval/vitg14_pretrain.yaml")
#     MODEL, _, EMBED = build_model_from_cfg(cfg, only_teacher=False)
#     #ckpt = "weights/dinov2_vitb14_pretrain.pth"    # 根据你的目录调整
#     ckpt = "./torch_hub_cache/hub/checkpoints/dinov2_vitg14_pretrain.pth"
#     load_pretrained_weights(MODEL, ckpt, checkpoint_key="teacher")
#     MODEL.to(DEVICE).eval()
#     print("✔ DINOv2-ViT-B/14 加载完毕")

import os
from importlib.resources import files

# 可选：指定 torch hub 缓存，避免默认落到 /root/.cache/torch
os.environ.setdefault("TORCH_HOME", "/docker_app_dinov2/torch_hub_cache")

@app.on_event("startup")
async def load_model():
    global MODEL, EMBED
    # 1) 通过包资源定位配置文件（兼容 pip 安装）
    #    选 vitb14 或 vitg14，保证与权重一致
    cfg_path = files("dinov2").joinpath("configs/eval/vitb14_pretrain.yaml")
    cfg = get_cfg(str(cfg_path))

    MODEL, _, EMBED = build_model_from_cfg(cfg, only_teacher=False)

    # 2) 指定实际存在的权重路径（与上面的 vitb14/vitg14 一致）
    ckpt = "/docker_app_dinov2/torch_hub_cache/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    load_pretrained_weights(MODEL, ckpt, checkpoint_key="teacher")

    MODEL.to(DEVICE).eval()
    print("✔ DINOv2-ViT-B/14 加载完毕")



# ──────────────── 核心接口 ────────────────
@app.post("/local_match")
async def local_match(
    ref_img       : UploadFile = File(...),
    candidate_img : UploadFile = File(...),
    ref_bbox      : str        = Form(...),  # [[x1,y1],[x2,y2]]  JSON 字符串
    candidate_bbox: str        = Form(...),  # [[[x1,y1],[x2,y2]], ...]
):
    if MODEL is None:
        return JSONResponse(status_code=503,
                            content={"status":"error", "msg":"model not ready"})

    try:
        # ---------- 0. 解析输入 ----------
        ref_box  = json.loads(ref_bbox)       # [[x1,y1],[x2,y2]]
        ref_box  = [ref_box[0][0], ref_box[0][1],
                    ref_box[1][0], ref_box[1][1]]
        cand_box = json.loads(candidate_bbox) # [[[...]], ...]
        cand_box = [[b[0][0], b[0][1], b[1][0], b[1][1]] for b in cand_box]

        ref_pil = Image.open(io.BytesIO(await ref_img.read())).convert("RGB")
        can_pil = Image.open(io.BytesIO(await candidate_img.read())).convert("RGB")

        # ---------- 1. 选出 ref_patch ----------
        ref_patch_id = best_patch_by_iou(ref_box, ref_pil.size)

        # ---------- 2. 特征提取 ----------
        ref_t = prep(ref_pil).unsqueeze(0).to(DEVICE)
        can_t = prep(can_pil).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            ref_out = MODEL(ref_t, is_training=True)
            can_out = MODEL(can_t, is_training=True)

            ref_feat = ref_out["x_norm_patchtokens"][0, ref_patch_id].unsqueeze(0)
            ref_feat = ref_feat / ref_feat.norm(dim=-1, keepdim=True)
            can_feat = can_out["x_norm_patchtokens"][0]
            can_feat = can_feat / can_feat.norm(dim=-1, keepdim=True)

            sims = (100 * ref_feat @ can_feat.T).softmax(dim=-1)
            best  = int(sims.argmax())

        # ---------- 3. patch → 原图 bbox ----------
        grid = RESIZE_SIZE // PATCH_SIZE
        row, col = divmod(best, grid)
        patch_box_res = [col*PATCH_SIZE, row*PATCH_SIZE,
                         (col+1)*PATCH_SIZE, (row+1)*PATCH_SIZE]

        cw, ch    = can_pil.size
        sx, sy    = cw / RESIZE_SIZE, ch / RESIZE_SIZE
        patch_box = [patch_box_res[0]*sx, patch_box_res[1]*sy,
                     patch_box_res[2]*sx, patch_box_res[3]*sy]

        # ---------- 4. 与 candidate_bbox 做 IoU ----------
        best_idx, max_iou = 0, 0.0
        for i, bb in enumerate(cand_box):
            iou = compute_iou(bb, patch_box)
            if iou > max_iou:
                best_idx, max_iou = i, iou

        return {"status": "success", "matched_index": best_idx}

    except Exception as e:
        import traceback; traceback.print_exc()
        return JSONResponse(status_code=500,
                            content={"status":"error", "msg":str(e)})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8004)
