# Pixel-Level Depth Estimator
# https://github.com/DepthAnything/Depth-Anything-V2?tab=readme-ov-file#pre-trained-models

import argparse
import cv2
import glob
import matplotlib
import numpy as np
import os
import torch
import sys
# current_dir = os.path.dirname(os.path.abspath(__file__))
# root_dir = os.path.dirname(os.path.dirname(current_dir))
# sys.path.insert(0, root_dir)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
current_dir = os.path.dirname(os.path.abspath(__file__))
tools_dir   = os.path.dirname(current_dir)
sys.path.insert(0, tools_dir)
from basetool import BaseTool
from depth_anything_v2.dpt import DepthAnythingV2
from transformers import pipeline
from PIL import Image
import requests

import matplotlib.pyplot as plt

from transformers.pipelines import DepthEstimationPipeline

# 自定义深度估计 pipeline：先把输出 cast 到 float32
class F32DepthEstimationPipeline(DepthEstimationPipeline):
    def postprocess(self, model_outputs, **kwargs):
        # 先把 predicted_depth 从 bfloat16（或 float16）转为 float32
        model_outputs["predicted_depth"] = model_outputs["predicted_depth"].to(torch.float32)
        # 再调用原有 postprocess（里面做 detach/cpu()/numpy()）
        return super().postprocess(model_outputs, **kwargs)

class Depth_Estimator_Tool(BaseTool):
    def __init__(self):
        super().__init__(
            tool_module_name="depth_estimator",
            tool_class_name="Depth_Estimator_Tool",
            tool_description="A tool that estimates pixel-level depth from image or video, which is useful for distance estimation.",
            input_types={
                "mode": "str - The mode of operation, either 'image' or 'video' (default='image').",
                "image_path": "list[str] - The list of path to a single or several input images.",
                "output": "bool - If True, save the depth image or depth video (default: False).",
                "outdir": "str - The output directory to save the depth images/videos (default: './vis_depth').",
            },
            output_types={
                "image_results": (
                    "dict - dict - A dictionary containing the depth maps for each input image."
                    "Each key is the input `image_path`(str) and the corresponding value is a dictionary with keys:"
                    "e.g. 'assets/image1.jpg': {'depth_map': <numpy array with shape (H, W)>, 'output_image_path': 'path/to/saved/image.png'}"
                    "# Note that in the depth map, larger pixel values represent greater depth (i.e., further from the camera)."
                ),
            },
            demo_commands= [
            {
                "command": """
                depth_estimator_tool = Depth_Estimator_Tool()
                image_results = depth_estimator_tool.execute(image_path=['assets/image1', 'assets/image2'], output=True, outdir= './vis_depth') 
                """,
                "description": "Processes a list of input images, estimates their depth maps, and returns genereated depth images paths.",
                "output_examples": (
                        "{\n"
                        "  'assets/image1': {\n"
                        "      'depth_map': <numpy array with shape (H, W)>,\n"
                        "      'output_image_path': './vis_depth/image1.png'\n"
                        "  },\n"
                        "  'assets/image2': {\n"
                        "      'depth_map': <numpy array with shape (H, W)>,\n"
                        "      'output_image_path': './vis_depth/image2.png'\n"
                        "  }\n"
                        "}"
                ),
            },

            ],
            user_metadata={
                "Note": "Before running this tool, \
                you need to know the approximate locations of the two objects in the image in order to compare their distances based on depth information."
            }
        )
        # =========== 相对深度模型预加载 ===========
        encoder='vitb'
        self.device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
        }
        self.rel_model = DepthAnythingV2(**model_configs[encoder])
        sd = torch.load('./src/tools/depth_estimator/checkpoints/depth_anything_v2_vitb.pth', map_location='cpu')
        self.rel_model.load_state_dict(sd)
        self.rel_model.to(self.device).eval()
        print(f"loading model depth_anything_v2_{encoder}.pth on {self.device}")
        # 记得在 __init__ 中设置 self.device = cuda/mps/cpu

        # ============ 以下为新增 ============
        # 本地缓存目录（提前在联网环境用 transformers-cli 下载好模型到此目录）
        cache_dir = './src/tools/depth_estimator/ppckpt'

        # 预加载室外 metric 模型
        self.pipe_outdoor = pipeline(
            task="depth-estimation",
            model="depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
            cache_dir=cache_dir,
            local_files_only=True,
            pipeline_class=F32DepthEstimationPipeline
        )
        
        # 预加载室内 metric 模型
        self.pipe_indoor = pipeline(
            task="depth-estimation",
            model="depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
            cache_dir=cache_dir,
            local_files_only=True,
            pipeline_class=F32DepthEstimationPipeline
        )
        
        # ============ 以上为新增 ============

    def execute(self, image_path: list[str], depth_estimation_type: str = "relative", output=False, outdir='./vis_depth'):
        # always create directory
        os.makedirs(outdir, exist_ok=True)    
        image_results = {}
        if depth_estimation_type == 'relative':
            input_size=518
            depth_anything = self.rel_model

            # iterate over image_path
            for k, filename in enumerate(image_path):
                # print(f'Processing image {k+1}/{len(image_path)}: {filename}')
                raw_image = cv2.imread(filename)
                # print(f"raw_image shape: {raw_image.shape}")
                if raw_image is None:
                    print(f"Warning: Failed to load image {filename}")
                    continue
                
                # depth esetimation
                with torch.no_grad():
                    with torch.cuda.amp.autocast(enabled=self.device=='cuda'):
                        depth_raw = depth_anything.infer_image(raw_image, input_size).astype(np.float32)
                depth_vis = ((depth_raw - depth_raw.min()) /
                (depth_raw.max() - depth_raw.min() + 1e-8) * 255).astype(np.uint8)
                
                base_name = os.path.splitext(os.path.basename(filename))[0]
                npy_path = os.path.join(outdir, f"{base_name}_depth.npy")
                np.save(npy_path, depth_raw)  
                
                # Save depth image
                output_filename = None
                if output:
                    output_filename = os.path.join(outdir, os.path.splitext(os.path.basename(filename))[0] + '.png')
                    depth = np.repeat(depth_vis[..., np.newaxis], 3, axis=-1)
                    cv2.imwrite(output_filename, depth)
                    
                image_results[filename] = {
                "depth_map": depth_raw,
                "output_image_path": output_filename,
                "npy_path": npy_path
                }
            
            return image_results
        else:
            if depth_estimation_type == 'metric_outdoor':                
                # load pipe
                pipe = self.pipe_outdoor
            elif depth_estimation_type == 'metric_indoor':
                # load pipe
                pipe = self.pipe_indoor
            else:
                raise ValueError("No valid 'depth estimation type' ! \n ")

            for k, filename in enumerate(image_path):
                image = Image.open(filename).convert("RGB")
                # inference
                # metric
                depth = pipe(image)
                # print(depth["predicted_depth"].size())
                depth_metric = depth["predicted_depth"].squeeze(0).squeeze(0) # remove `dim==1`
                # depth info
                depth_info = depth["depth"]
                depth_info = np.array(depth_info)
                depth_info = depth_info[..., None]
                
                # # transfer to NumPy
                # depth_np = depth_metric.cpu().numpy().astype(np.float32)
                depth_np = depth_metric.to(torch.float32).cpu().numpy()
                
                base_name = os.path.splitext(os.path.basename(filename))[0]
                npy_path = os.path.join(outdir, f"{base_name}_depth.npy")
                np.save(npy_path, depth_np)
                
                # Save depth image
                output_filename = None
                if output:
                    output_filename = os.path.join(outdir, os.path.splitext(os.path.basename(filename))[0] + '.png')
                    depth = np.repeat(depth_info, 3, axis=-1)
                    cv2.imwrite(output_filename, depth)
                image_results[filename] = {
                    "depth_map": depth_np,
                    "output_image_path": output_filename,
                    "npy_path": npy_path,
                }
            return image_results
            
            
if __name__ == '__main__':
    import numpy as np

    # Test paths (update these paths with actual image/video locations)
    outdir = './vis_depth'

    # Create an instance of the Depth_Estimator_Tool
    tool = Depth_Estimator_Tool()
    # -----------------------
    # Test Image Mode
    # -----------------------
    # test_image_path = ['./assets/examples/demo01.jpg'] 
    # print("Testing image mode...")
    # # When testing image mode, the video_path parameter is not used.
    # image_results = tool.execute(
    #     mode='image',
    #     image_path=test_image_path,
    #     video_path='',  # Not used in image mode.
    #     output=True,    # Enable saving of depth images.
    #     outdir=outdir
    # )
    # print("Image mode depth results:")
    # for key, depth_img in image_results.items():
    #     print(f"Image {key}: depth map shape: {depth_img['depth_map'].shape}")
    # -----------------------------
    # metric type
    # -----------------------------
    test_image_path = ['./assets/examples/demo01.jpg'] 
    print("Testing image mode...")
    # When testing image mode, the video_path parameter is not used.
    image_results = tool.execute(
        depth_estimation_type='metric_indoor', # or metric_indoor relative
        image_path=test_image_path,
        output=True,    # Enable saving of depth images.
        outdir=outdir
    )
    for key, depth_img in image_results.items():
        print(f"Image {key}: depth map shape: {depth_img['depth_map'].shape}")
        print("min/max:", depth_img['depth_map'].min(), depth_img['depth_map'].max())
        
        depth_map = np.load(depth_img['npy_path'])
        print(f"depth map size: {depth_map.shape}.")
        