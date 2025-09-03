from basetool import BaseTool
import os
import io
import tempfile
from typing import List, Optional, Tuple
import requests
import torch
from PIL import Image

# --- Qwen 官方推荐的导入 ---
from transformers import (
    AutoProcessor,
)
from transformers import Qwen2_5_VLForConditionalGeneration
try:
    # pip install qwen-vl-utils
    from qwen_vl_utils import process_vision_info
except Exception as e:
    raise ImportError(
        "Missing dependency 'qwen_vl_utils'. Please install it via `pip install qwen-vl-utils`."
    ) from e


class Simple_VQA_Tool(BaseTool):
    # 支持：若提供 bboxes，则先按框裁剪后逐一 VQA；否则对整图 VQA。
    def __init__(self):
        super().__init__(
            tool_module_name="simple_vqa",
            tool_class_name="Simple_VQA_Tool",
            tool_description="A tool that answers questions about an image using a pre-trained vision-language model.",
            tool_version="1.0.0",
            input_types={
                "image": "str - The path or URL to the image file.",
                "question": "str - The question to be answered about the image.",
                "bboxes": "list[list[int]] (optional) - zero or more boxes in [xmin, ymin, xmax, ymax]; if provided, each region is cropped then answered"
            },
            output_types={
                "no_bboxes": "{'answer': str} - single answer for the full image",
                "with_bboxes": "{'answers': list[str], 'box_answers': list[{'box': list[int], 'answer': str}]} - per-box answers"
            },
            demo_commands=[
                {
                    "command": """
                    vqa_tool = Simple_VQA_Tool()
                    out1 = vqa_tool.execute(image="path/to/image_or_url", question="What is in the image?")
                    print(out1)  # {'answer': 'A cat sitting on a sofa.'}

                    bboxes = [[100,150,400,500], [50,80,300,350]]
                    out2 = vqa_tool.execute(image="path/to/image_or_url", question="What is this object?", bboxes=bboxes)
                    print(out2)  # {'answers': [...], 'box_answers': [{'box': [...], 'answer': '...'}, ...]}
                    """,
                    "description": "Answer a question about the content of an image.",
                    "output_example":  "{'answer': 'A cat sitting on a sofa.'}  # or per-box answers if bboxes are provided",
                },
            ],
            user_metadata={
                "important_note": "The accuracy of the answers may vary depending on the complexity of the question and the content of the image. \
                                    It is recommended to ask clear and specific questions for better results.",
           }
        )
        self.model, self.processor = self.build_tool()

    # this tool uses qwen2.5-vl-3b-instruct model
    def build_tool(self):
        """
        Builds and returns the vision-language model and processor for VQA.

        Returns:
            model: Qwen2_5_VLForConditionalGeneration
            processor: AutoProcessor
        """
        try:
            model_name = "Qwen/Qwen2.5-VL-3B-Instruct"

            # 加载模型：默认自动选设备与精度
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype="auto",
                device_map="auto",
            )
            model.eval()

            # 默认处理器；如需控制视觉token数可在此传入 min_pixels/max_pixels
            processor = AutoProcessor.from_pretrained(model_name)

            return model, processor
        except ImportError as e:
            raise ImportError(
                "Required libraries are not installed. Please install transformers, torch, and qwen-vl-utils."
            ) from e

    def _is_url(self, path: str) -> bool:
        p = path.lower()
        return p.startswith("http://") or p.startswith("https://")

    def _load_pil(self, image: str) -> Image.Image:
        """Load PIL image from local path or URL."""
        if self._is_url(image):
            resp = requests.get(image, timeout=20)
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content)).convert("RGB")
        return Image.open(image).convert("RGB")

    def _clip_box(self, box: List[int], w: int, h: int) -> Tuple[int, int, int, int]:
        """Clip [xmin,ymin,xmax,ymax] to image bounds and ensure valid box."""
        xmin, ymin, xmax, ymax = box
        xmin = max(0, min(int(xmin), w - 1))
        ymin = max(0, min(int(ymin), h - 1))
        xmax = max(0, min(int(xmax), w - 1))
        ymax = max(0, min(int(ymax), h - 1))
        # ensure xmin<=xmax, ymin<=ymax (if equal, expand by 1px if possible)
        if xmax < xmin:
            xmin, xmax = xmax, xmin
        if ymax < ymin:
            ymin, ymax = ymax, ymin
        if xmax == xmin and xmax < w - 1:
            xmax += 1
        if ymax == ymin and ymax < h - 1:
            ymax += 1
        return xmin, ymin, xmax, ymax

    def _save_temp_crop(self, pil_img: Image.Image) -> str:
        """Save PIL image to a temp PNG file and return its path."""
        fd, path = tempfile.mkstemp(prefix="vqa_crop_", suffix=".png")
        os.close(fd)
        pil_img.save(path, "PNG")
        return path

    def _run_single(self, image_source: str, question: str, **gen_kwargs) -> str:
        """
        对单张图片（路径或 URL 或本地临时裁剪文件）进行一次 VQA，返回 string 答案。
        与原 execute 的核心推理保持一致。
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_source},
                    {"type": "text", "text": question},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        if torch.cuda.is_available():
            inputs = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in inputs.items()}
        if "max_new_tokens" not in gen_kwargs:
            gen_kwargs["max_new_tokens"] = 128
        generated_ids = self.model.generate(**inputs, **gen_kwargs)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return (output_text[0].strip() if output_text else "")

    def execute(self, image: str, question: str, bboxes: Optional[List[List[int]]] = None, **gen_kwargs):
        """
        Executes the VQA tool to answer a question about an image.

        Parameters:
            image (str): The path or URL to the image file.
            question (str): The question to be answered about the image.
            bboxes (optional): list of [xmin,ymin,xmax,ymax]. If provided, each region is cropped then answered.
            **gen_kwargs: Extra generation kwargs forwarded to model.generate()
                e.g., max_new_tokens=128, temperature=0.2, top_p=0.9, do_sample=True, etc.

        Returns (dict):
            - If no bboxes: {'answer': <str>}
            - If bboxes: {'answers': [<str>, ...], 'box_answers': [{'box': [...], 'answer': <str>}, ...]}
        """
        # 参数校验
        if not isinstance(image, str) or not isinstance(question, str):
            raise TypeError("Both 'image' and 'question' must be strings.")
        if not self._is_url(image) and not os.path.isfile(image):
            raise FileNotFoundError(
                f"Image '{image}' is neither an existing local file nor an HTTP(S) URL."
            )

        # 无 bboxes：全图 VQA（保持原行为，但返回 dict）
        if not bboxes:
            try:
                ans = self._run_single(image_source=image, question=question, **gen_kwargs)
                return {"answer": ans}
            except Exception as e:
                raise RuntimeError(f"VQA inference failed: {e}")

        # 有 bboxes：先裁剪，再逐一 VQA
        # 1) 读入原图以做裁剪（无论本地还是 URL）
        try:
            base_img = self._load_pil(image)
        except Exception as e:
            raise RuntimeError(f"Failed to load image for cropping: {e}")
        w, h = base_img.width, base_img.height

        # 2) 校验并裁剪到临时文件
        if not isinstance(bboxes, list):
            raise TypeError("'bboxes' must be a list of [xmin, ymin, xmax, ymax]")
        temp_paths = []
        clipped_boxes = []
        try:
            for box in bboxes:
                if not (isinstance(box, (list, tuple)) and len(box) == 4):
                    raise ValueError("Each bbox must be [xmin, ymin, xmax, ymax].")
                xmin, ymin, xmax, ymax = self._clip_box(list(map(int, box)), w, h)
                crop = base_img.crop((xmin, ymin, xmax, ymax))
                tmp_path = self._save_temp_crop(crop)
                temp_paths.append(tmp_path)
                clipped_boxes.append([xmin, ymin, xmax, ymax])

            # 3) 逐裁剪图 VQA
            answers: List[str] = []
            for tmp_path in temp_paths:
                ans = self._run_single(image_source=tmp_path, question=question, **gen_kwargs)
                answers.append(ans)

            return {
                "answers": answers,
                "box_answers": [{"box": b, "answer": a} for b, a in zip(clipped_boxes, answers)]
            }
        except Exception as e:
            raise RuntimeError(f"VQA (with bboxes) failed: {e}")
        finally:
            # 4) 清理临时文件
            for p in temp_paths:
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except Exception:
                    pass

    def get_metadata(self):
        return super().get_metadata()