import json
import logging
import math
import os
import random
import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import cv2
import numpy as np
import omegaconf
import PIL
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps
from torchvision import transforms

from spag_dit.data.bucket_sampler import get_size_512, get_size_768, get_size_1024
from spag_dit.data.sampler import resize_shape
from spag_dit.data.utils import load_image_local, load_image_with_fallbacks
from spag_dit.structures import SpaGDiTInferenceSample as InferenceSample, TextSample, TrainingSample

CharCoordsDict = Dict[str, List[List[float]]]
logger = logging.getLogger(__name__)


class ImageLoader:
    @staticmethod
    def load_image(path: str, *args, **kwargs):
        return Image.open(path).convert("RGB")

    def __call__(self, path: str, *args, **kwargs):
        return Image.open(path).convert("RGB")

def _resize_tensor(img: torch.Tensor, size: int) -> torch.Tensor:
    # img: (C, H, W)
    b = img.unsqueeze(0)
    try:
        out = F.interpolate(b, size=(size, size), mode='bilinear', align_corners=False, antialias=True)
    except TypeError:
        out = F.interpolate(b, size=(size, size), mode='bilinear', align_corners=False)
    return out.squeeze(0)
def _to_abs_coords(nested_rel: Dict[str, Dict[Any, Tuple[float, float]]], w: int, h: int):
    return {
        text: {char: (coord[0] * w, coord[1] * h) for char, coord in chars.items()}
        for text, chars in nested_rel.items()
    }
def _filter_and_shift_for_crop(
    abs_coords: Dict[str, Dict[Any, Tuple[float, float]]],
    left: int,
    top: int,
    crop_side: int
):
    eps = 1e-6
    new_coords = {}
    for text, chars in abs_coords.items():
        inner = {}
        for char, (x, y) in chars.items():
            nx = x - left
            ny = y - top
            if -eps <= nx <= crop_side + eps and -eps <= ny <= crop_side + eps:
                # Clamp very slightly to [0, crop_side] to avoid tiny numeric drift
                nx = min(max(nx, 0.0), float(crop_side))
                ny = min(max(ny, 0.0), float(crop_side))
                inner[char] = (nx, ny)
            else:
                inner[char] = (0, 0)
        new_coords[text] = inner
    return new_coords
def _add_pad_and_shift(
    abs_coords: Dict[str, Dict[Any, Tuple[float, float]]],
    pad_left: int,
    pad_top: int
):
    return {
        text: {char: (x + pad_left, y + pad_top) for char, (x, y) in chars.items()}
        for text, chars in abs_coords.items()
    }
def _scale_coords(
    abs_coords: Dict[str, Dict[Any, Tuple[float, float]]],
    scale: float
):
    return {
        text: {char: (x * scale, y * scale) for char, (x, y) in chars.items()}
        for text, chars in abs_coords.items()
    }
def _to_rel_coords(
    abs_coords: Dict[str, Dict[Any, Tuple[float, float]]],
    denom: float
):
    return {
        text: {char: (x / denom, y / denom) for char, (x, y) in chars.items()}
        for text, chars in abs_coords.items()
    }


class SpaGDiTBaseSampleBuilder:
    def __init__(
        self,
        image_transforms,
        empty_prompts_prob: float = 0.0,
        random_choose_prompt: bool = False,
        flip_mask_prob: float = 0.0,
        text_position_drop_prob: float = 0.0,
        cache=None,
        mask_transforms=None,
        mask_generator=None,
        add_task_instruction=False,
        full_mask_prob=0.0,
        rec_prompt_prob=0.0,
        oss_load=False,
        text_position=False,
        cond_img=False,
        position_type='text',
        target_size=512,
        batch_size=1,
        drop_last=True
    ):
        # super().__init__(sampler=None, batch_size=batch_size, drop_last=drop_last)
        self.image_transforms = image_transforms
        self.mask_transforms = mask_transforms
        self.empty_prompts_prob = empty_prompts_prob
        self.random_choose_prompt = random_choose_prompt
        self.flip_mask_prob = flip_mask_prob
        self.cache = cache
        self.in_mdl = False
        self.mask_generator = mask_generator
        self.add_task_instruction = add_task_instruction
        self.full_mask_prob = full_mask_prob
        self.rec_prompt_prob = rec_prompt_prob
        self.oss_load = oss_load
        self.text_position = text_position
        self.cond_img = cond_img
        self.text_position_drop_prob = text_position_drop_prob
        self.position_type = position_type
        self.target_size = target_size

        print("flip_mask_prob: ", flip_mask_prob)
        print("rec_prompt_prob: ", rec_prompt_prob)
        print("text_position_drop_prob: ", text_position_drop_prob)

    def _process_prompt(self, datum):
        prompt = datum["prompt"]

        if random.random() < self.empty_prompts_prob:
            prompt = ""

        return prompt





    @staticmethod
    def generate_char_location_dict_and_visualize(
        ocr_res: dict,
        prompt: str,
        image: Image.Image,
        drawPoint: bool = False,
        wrapper: str = '"',      # '*' / '@' / '"'
        box_order: str = 'bl_tl_tr_br',  # ✅ 默认保持你现在的顺序；新增 tl_tr_br_bl
    ) -> Tuple[CharCoordsDict, Image.Image]:

        """
        为prompt中被引号“...”包括的文字生成其每个字符的【相对】中心点坐标字典，并返回可视化结果图。

        - 查找prompt中所有被“...”包括的文字。
        - 如果引号内的文字在OCR结果中找到，则通过插值计算其每个字符的中心点【绝对】坐标，
        此方法可适应横排、竖排或倾斜的文本。
        - 将绝对坐标除以图像的宽高，转换为【相对】坐标。
        - 将结果存储在字典中，键为字符，值为一个【内部字典】。
        - 内部字典的键为该字符在【完整prompt字符串中】的绝对位置索引，值为其相对坐标列表。
        - 在输入图片的副本上绘制文本的边界框和每个字符的中心点。

        Args:
            ocr_res (dict): OCR工具返回的结果字典, 格式如 {'texts': [...], 'boxes': [...]}.
                            'boxes' 应为四点坐标 [x1, y1, x2, y2, x3, y3, x4, y4]。
            prompt (str): 包含引号标记的完整prompt字符串。
            image (Image.Image): 待处理的原始Pillow图像对象。

        Returns:
            Tuple[CharCoordsDict, Image.Image]:
            - 一个defaultdict，映射字符到其坐标字典。
            例如，对于 prompt='“你好”', 输出为 {'你': {1: [x,y]}, '好': {2: [x,y]}}
            - 一个新的Pillow Image对象，其中包含了可视化标注。
        """

        import re
        import math
        from collections import defaultdict
        from typing import List, Dict, DefaultDict, Tuple
        from PIL import Image, ImageDraw

        CharCoordsDict = DefaultDict[str, Dict[int, List[float]]]

        info = ocr_res['info']
        width, height = info['width'], info['height']

        vis_image = image.copy()
        if vis_image.mode in ("P", "L"):
            vis_image = vis_image.convert("RGB")   # 或 "RGBA"

        if drawPoint:
            draw = ImageDraw.Draw(vis_image)

        text_to_box_map = {text: box for text, box in zip(ocr_res.get('texts', []), ocr_res.get('boxes', []))}
        char_to_coords_map: CharCoordsDict = defaultdict(dict)

        normalized_prompt = prompt.replace('\\"', '"')

        if wrapper not in {'*', '@', '"'}:
            raise ValueError('wrapper must be one of: *, @, "')
        quotes_pattern = re.compile(fr"{re.escape(wrapper)}(.+?){re.escape(wrapper)}")

        script_class = (
            r'\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF'
            r'\u0900-\u097F\u1CD0-\u1CFF\uA8E0-\uA8FF'
            r'\u0980-\u09FF'
            r'\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF65-\uFF9F'
            r'\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F\uA960-\uA97F\uD7B0-\uD7FF\uFFA0-\uFFDC'
            r'\u0E00-\u0E7F'
        )
        script_re = re.compile(f'[{script_class}]')
        rtl_re = re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]')

        try:
            import regex as rxx
            def split_units(s):
                clusters = [m.group(0) for m in rxx.finditer(r'\X', s)]
                offsets, pos = [], 0
                for c in clusters:
                    offsets.append(pos)
                    pos += len(c)
                return clusters, offsets
        except ImportError:
            def split_units(s):
                return list(s), list(range(len(s)))

        def is_valid_number(value) -> bool:
            if value is None:
                return False
            try:
                if isinstance(value, float) and math.isnan(value):
                    return False
                if isinstance(value, float) and math.isinf(value):
                    return False
                float(value)
                return True
            except (TypeError, ValueError):
                return False
        
    

        def validate_box(box) -> bool:
            return isinstance(box, (omegaconf.listconfig.ListConfig,list, tuple)) and len(box) == 8 and all(is_valid_number(c) for c in box)

        def normalize_box_points(box, order: str):
            """
            返回统一点位:
            p1 = 左上, p2 = 右上, p3 = 右下, p4 = 左下
            支持两种输入顺序:
            - bl_tl_tr_br: [左下, 左上, 右上, 右下]  (你当前默认)
            - tl_tr_br_bl: [左上, 右上, 右下, 左下]  (新增)
            """
            pts = [(box[i], box[i + 1]) for i in range(0, 8, 2)]

            if order == 'bl_tl_tr_br':
                # pts: [LB, LT, RT, RB]
                LB, LT, RT, RB = pts[0], pts[1], pts[2], pts[3]
                p1, p2, p3, p4 = LT, RT, RB, LB
                return p1, p2, p3, p4

            if order == 'tl_tr_br_bl':
                # pts: [LT, RT, RB, LB]
                LT, RT, RB, LB = pts[0], pts[1], pts[2], pts[3]
                p1, p2, p3, p4 = LT, RT, RB, LB
                return p1, p2, p3, p4

            raise ValueError("box_order must be 'bl_tl_tr_br' or 'tl_tr_br_bl'")

        for match in quotes_pattern.finditer(normalized_prompt):
            phrase_candidate = match.group(1)
            if phrase_candidate is None:
                continue
            # phrase_candidate = phrase_candidate.replace(',', '')
            if not script_re.search(phrase_candidate):
                continue

            phrase_text = phrase_candidate.strip()
            if not phrase_text:
                continue

            is_rtl = bool(rtl_re.search(phrase_text))

            if phrase_text not in text_to_box_map:
                continue

            box = text_to_box_map[phrase_text]
            if not validate_box(box):
                print(f"警告：文本 '{phrase_text}' 的box包含无效坐标，跳过处理。Box: {box}")
                continue

            # ✅ 这里替换原来的 p1/p2/p3/p4 赋值
            p1, p2, p3, p4 = normalize_box_points(box, box_order)

            units, offsets = split_units(phrase_text)
            text_len = len(units)
            if text_len == 0:
                continue

            if drawPoint:
                draw.polygon([p1, p2, p3, p4], outline='red', width=2)

            box_width = math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
            box_height = math.sqrt((p4[0] - p1[0])**2 + (p4[1] - p1[1])**2)
            is_vertical = box_height > box_width

            for i, unit in enumerate(units):
                try:
                    t = (i + 0.5) / text_len
                    if is_rtl:
                        t = 1 - t

                    if is_vertical:
                        left_edge_pt_x = p1[0] + t * (p4[0] - p1[0])
                        left_edge_pt_y = p1[1] + t * (p4[1] - p1[1])

                        right_edge_pt_x = p2[0] + t * (p3[0] - p2[0])
                        right_edge_pt_y = p2[1] + t * (p3[1] - p2[1])

                        center_x = (left_edge_pt_x + right_edge_pt_x) / 2
                        center_y = (left_edge_pt_y + right_edge_pt_y) / 2
                    else:
                        top_edge_pt_x = p1[0] + t * (p2[0] - p1[0])
                        top_edge_pt_y = p1[1] + t * (p2[1] - p1[1])

                        bottom_edge_pt_x = p4[0] + t * (p3[0] - p4[0])
                        bottom_edge_pt_y = p4[1] + t * (p3[1] - p4[1])

                        center_x = (top_edge_pt_x + bottom_edge_pt_x) / 2
                        center_y = (top_edge_pt_y + bottom_edge_pt_y) / 2

                    relative_x = center_x / width
                    relative_y = center_y / height

                    if relative_x < 0 or relative_x > 1 or relative_y < 0 or relative_y > 1:
                        if relative_x < 0: relative_x = 0.002
                        if relative_x > 1: relative_x = 0.998
                        if relative_y < 0: relative_y = 0.002
                        if relative_y > 1: relative_y = 0.998

                    relative_point = [round(relative_x, 4), round(relative_y, 4)]

                    absolute_char_idx = match.start(1) + offsets[i]
                    if not isinstance(absolute_char_idx, int) or absolute_char_idx < 0:
                        absolute_char_idx = 0

                    if drawPoint:
                        r = 3
                        draw.ellipse(
                            (center_x - r, center_y - r, center_x + r, center_y + r),
                            fill='green', outline='green'
                        )

                    char_to_coords_map[unit][absolute_char_idx] = relative_point

                except Exception as e:
                    print(f"错误：处理文本 '{phrase_text}' 字符 '{unit}' 时发生异常：{e}")
                    char_to_coords_map[unit][0] = [0, 0]
                    continue

        return char_to_coords_map, vis_image

    @staticmethod
    def generate_logo_location_dict_and_visualize(
        ocr_res: List[Dict],
        prompt: str,

        image: Image.Image,
        symbol:str="",
        drawPoint: bool = False
    ) -> Tuple[Dict[str, Dict[int, List[float]]], Image.Image]:
        """
        为prompt中提及的商标/Logo信息生成其中心点坐标字典，并返回可视化结果图。

        Args:
            ocr_res (List[Dict]): Logo检测结果列表，每项格式为:
                                {"bbox": [x1, y1, x2, y2], "logo知识点": "商标名"}
                                其中 (x1, y1) 为右下角，(x2, y2) 为左上角
            prompt (str): 包含商标信息的完整描述文本
            image (Image.Image): 待处理的原始Pillow图像对象
            drawPoint (bool): 是否绘制可视化标注

        Returns:
            Tuple[Dict, Image.Image]:
            - 字典映射商标名到坐标字典
            例如: {'MAC/魅可': {'MAC': [0.5, 0.6], '魅可': [0.5, 0.6]}, ...}
            - 包含可视化标注的新Pillow Image对象
        """
        


        # 获取图像尺寸
        width, height = image.size

        if width == 0 or height == 0:
            print("错误：图像的宽度和高度不能为零。")
            return defaultdict(dict), image

        # 创建可绘制的图像副本用于可视化
        vis_image = image.copy()
        draw = ImageDraw.Draw(vis_image) if drawPoint else None

        # 初始化结果字典
        logo_to_coords_map: Dict[str, Dict[str, List[float]]] = defaultdict(dict)

        # 归一化prompt（处理转义引号）
        normalized_prompt = prompt.replace('\\"', '"')

        def is_valid_number(value) -> bool:
            """检查值是否为有效的数字"""
            if value is None:
                return False
            try:
                if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                    return False
                float(value)
                return True
            except (TypeError, ValueError):
                return False

        def validate_bbox(bbox) -> bool:
            """验证bbox的有效性：[x1, y1, x2, y2]"""
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                return False
            return all(is_valid_number(coord) for coord in bbox)

        def validate_coordinates(center_x, center_y) -> bool:
            """验证坐标的有效性"""
            if not all(is_valid_number(val) for val in [center_x, center_y]):
                return False
            if center_x < 0 or center_y < 0 or center_x > width or center_y > height:
                return False
            return True

        def extract_logo_variants(logo_name: str) -> Set[str]:
            """
            从商标全名中提取所有可能的变体。
            例如：'MAC/魅可' -> {'MAC/魅可', 'MAC', '魅可'}
            """
            variants = set()
            variants.add(logo_name)  # 添加全名
            
            # 按分隔符分割（支持 / 和 ·）
            parts = re.split(r'[/·\s]+', logo_name)
            for part in parts:
                if part.strip():
                    variants.add(part.strip())
            
            return variants

        # 处理每个Logo
        logo_items_info = []  # 用于存储所有有效的logo信息

        for logo_item in ocr_res:
            try:
                bbox = logo_item.get('bbox')
                logo_name = logo_item.get('logo知识点', '').strip()

                # 验证数据有效性
                if not logo_name:
                    print(f"警告：Logo信息缺少名称，跳过处理。Item: {logo_item}")
                    continue

                if not validate_bbox(bbox):
                    print(f"警告：Logo '{logo_name}' 的bbox无效: {bbox}")
                    continue

                # 解析bbox：[x1, y1, x2, y2]
                # (x1, y1) 为右下角，(x2, y2) 为左上角
                # x1, y1, x2, y2 = bbox
                x1, y1, wid, hei = bbox
                x2,y2 =x1+wid,y1+hei 

                # 计算实际的左上角和右下角
                left = min(x1, x2)
                right = max(x1, x2)
                top = min(y1, y2)
                bottom = max(y1, y2)

                # 计算中心点【绝对】坐标
                center_x = (left + right) // 2
                center_y = (top + bottom) // 2

                # 验证坐标有效性
                if not validate_coordinates(center_x, center_y):
                    print(f"警告：Logo '{logo_name}' 的中心坐标无效 "
                        f"({center_x}, {center_y})，使用默认坐标 [0, 0]")
                    relative_point = [0.0, 0.0]
                else:
                    # 计算【相对】坐标
                    relative_x = center_x / width
                    relative_y = center_y / height
                    relative_point = [round(relative_x, 4), round(relative_y, 4)]

                # 保存有效的logo信息
                logo_items_info.append({
                    'name': logo_name,
                    'bbox': (left, top, right, bottom),  # 标准化为 (left, top, right, bottom)
                    'center': (center_x, center_y),
                    'relative_point': relative_point,
                    'variants': extract_logo_variants(logo_name)
                })

                # 可视化：绘制bbox
                if drawPoint and draw:
                    # 绘制矩形框
                    bbox_coords = [left, top, right, bottom]
                    draw.rectangle(bbox_coords, outline='red', width=2)

                    # 绘制中心点
                    point_radius = 5
                    draw.ellipse(
                        (center_x - point_radius, center_y - point_radius,
                        center_x + point_radius, center_y + point_radius),
                        fill='green', outline='green'
                    )

                    # 绘制文本标签
                    # draw.text((left, top - 15), logo_name, fill='yellow')

            except Exception as e:
                print(f"错误：处理Logo项时发生异常：{e}")
                continue

        # 在prompt中查找商标并建立映射
        # 为了避免重复匹配，记录已匹配的位置
        matched_positions = set()

        for logo_info in logo_items_info:
            logo_name = logo_info['name']
            relative_point = logo_info['relative_point']
            variants = logo_info['variants']

            # 对每个变体进行搜索
            for variant in variants:
                try:
                    # 构建正则表达式
                    pattern = re.escape(variant)
                    
                    for match in re.finditer(pattern, normalized_prompt):
                        match_start = match.start()
                        match_text = match.group()

                        # 避免重复匹配同一位置
                        if match_start not in matched_positions:
                            # 创建唯一的key：使用匹配文本
                            entry_key = match_text
                            
                            if logo_name not in logo_to_coords_map:
                                logo_to_coords_map[logo_name] = {}
                            
                            # 存储坐标
                            logo_to_coords_map[logo_name][entry_key] = relative_point
                            matched_positions.add(match_start)

                except Exception as e:
                    print(f"警告：在prompt中查找 '{variant}' 时出错: {e}")
                    continue

        return dict(logo_to_coords_map), vis_image


    @staticmethod
    def generate_logo3k_location_dict_and_visualize(
        ocr_result: List[Dict],
        prompt: str,
        image: Image.Image,
        drawPoint: bool = False,
    ) -> Tuple[Dict[str, Dict[str, List[float]]], Image.Image]:
        """
        适配新数据格式：
        sample = {
        "prompt": "... @yonex@ ...",
        "ocr_result": {"boxes": [[l,t,r,b], ...], "class_name": ["yonex", ...]}
        }

        Returns:
        logo_to_coords_map: {logo_name: {matched_text_in_prompt: [rx, ry]}}
        vis_image
        """
        # prompt: str = (sample.get("prompt") or "")
        # ocr_result: Dict[str, Any] = sample.get("ocr_result") or {}
        boxes: List[List[float]] = ocr_result.get("boxes") or []
        class_names: List[str] = ocr_result.get("class_name") or []

        width, height = image.size
        if width == 0 or height == 0:
            return {}, image

        vis_image = image.copy()
        draw = ImageDraw.Draw(vis_image) if drawPoint else None

        def is_valid_number(v) -> bool:
            if v is None:
                return False
            try:
                if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    return False
                float(v)
                return True
            except Exception:
                return False

        def validate_box_xyxy(box) -> bool:
            return isinstance(box, (list, tuple)) and len(box) == 4 and all(is_valid_number(x) for x in box)

        def clamp(v, lo, hi):
            return max(lo, min(hi, v))

        # 1) 收集检测结果：logo_name -> 相对中心点（若同名多个，保留第一个；可按需改策略）
        detected_center_map: Dict[str, List[float]] = {}      # key: lower(logo_name)
        detected_name_map: Dict[str, str] = {}               # lower -> original name for output

        n = min(len(boxes), len(class_names))
        for i in range(n):
            box = boxes[i]
            name = (class_names[i] or "").strip()
            if not name or not validate_box_xyxy(box):
                continue

            left, top, right, bottom = map(float, box)
            l, r = min(left, right), max(left, right)
            t, b = min(top, bottom), max(top, bottom)

            l = clamp(l, 0, width)
            r = clamp(r, 0, width)
            t = clamp(t, 0, height)
            b = clamp(b, 0, height)

            cx = (l + r) / 2.0
            cy = (t + b) / 2.0
            rel = [round(cx / width, 4), round(cy / height, 4)]

            key = name.lower()
            if key not in detected_center_map:
                detected_center_map[key] = rel
                detected_name_map[key] = name

            if drawPoint and draw:
                draw.rectangle([l, t, r, b], outline="red", width=2)
                pr = 5
                draw.ellipse([cx - pr, cy - pr, cx + pr, cy + pr], fill="green", outline="green")

        # 2) 从 prompt 中提取 @logo@ 提及
        normalized_prompt = prompt.replace('\\"', '"')
        mentioned = [m.group(1).strip() for m in re.finditer(r'@([^@]+)@', normalized_prompt) if m.group(1).strip()]

        # 3) 构建输出：{detected_logo_name: {mentioned_text: [rx,ry]}}
        logo_to_coords_map: Dict[str, Dict[str, List[float]]] = defaultdict(dict)

        for inner in mentioned:
            key = inner.lower()
            if key not in detected_center_map:
                continue
            out_logo_name = detected_name_map[key]  # 输出用检测到的原始name
            logo_to_coords_map[out_logo_name][inner] = detected_center_map[key]

        return dict(logo_to_coords_map), vis_image
    
    @staticmethod
    def generate_obj_location_dict_and_visualize(
        ocr_res: Dict,
        prompt: str,
        image: Image.Image,
        drawPoint: bool = False,
        wrappers: Optional[str] = None,   # 新：例如 "**" 或 "@"
        ignore_case: bool = True,
        output_keep_wrapper: bool = False # False: 输出 key 为纯 name；True: 输出 key 为带包裹的原文
    ) -> Tuple[List[Dict[str, Dict[str, List[float]]]], Image.Image]:

        width, height = image.size
        if width == 0 or height == 0:
            return [], image

        vis_image = image.copy()
        draw = ImageDraw.Draw(vis_image) if drawPoint else None

        # 关键：把 \" 还原成 "，这样 "name" 和 \"name\" 都能统一处理
        # normalized_prompt = (prompt or "").replace('\\"', '"')
        normalized_prompt = prompt
        def is_valid_number(value) -> bool:
            if value is None:
                return False
            try:
                if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                    return False
                float(value)
                return True
            except (TypeError, ValueError):
                return False

        def validate_bbox(bbox) -> bool:
            return isinstance(bbox, (list, tuple)) and len(bbox) == 8 and all(is_valid_number(c) for c in bbox)

        def core_pattern(name: str) -> str:
            """构造 name 的核心匹配（英文/数字加单词边界）"""
            escaped = re.escape(name)
            if re.search(r"[A-Za-z0-9]", name):
                return r"\b" + escaped + r"\b"
            return escaped

        def build_patterns(name: str) -> List[str]:
            """默认匹配双引号包裹；如果 wrappers 传了，再额外匹配 wrappers 包裹"""
            flags = "(?i)" if ignore_case else ""
            core = core_pattern(name)

            patterns = []
            # 默认：双引号包裹 "name"


            # 可选：自定义同符号包裹，例如 **name** 或 @name@
            if wrappers:
                w = re.escape(wrappers)
                patterns.append(flags + w + core + w)
            else:
                patterns.append(flags + r'"' + core + r'"')

            return patterns

        # 1) 按 class_name 分组并计算中心点
        class_to_items = defaultdict(list)
        boxes = (ocr_res or {}).get("boxes", []) or []
        class_names = (ocr_res or {}).get("class_name", []) or []

        n = min(len(boxes), len(class_names))
        for i in range(n):
            bbox = boxes[i]
            name = class_names[i]
            if not name or not validate_bbox(bbox):
                continue

            x1, y1, x2, y2, x3, y3, x4, y4 = bbox
            left = min(x1, x2, x3, x4)
            right = max(x1, x2, x3, x4)
            top = min(y1, y2, y3, y4)
            bottom = max(y1, y2, y3, y4)

            cx = (left + right) / 2.0
            cy = (top + bottom) / 2.0
            rel = [round(cx / width, 4), round(cy / height, 4)]

            class_to_items[name].append({
                "bbox": (left, top, right, bottom),
                "center": (cx, cy),
                "relative_point": rel
            })

        # 2) 在 prompt 中匹配（只匹配被包裹的形式），并按出现顺序分配 bbox
        matches = []
        for class_name in class_to_items.keys():
            for pat in build_patterns(class_name):
                for m in re.finditer(pat, normalized_prompt):
                    out_key = m.group(0) if output_keep_wrapper else class_name
                    matches.append((m.start(), class_name, out_key))

        # 同一位置可能被 "..." 和 **...** 同时匹配到：按位置去重
        matches.sort(key=lambda x: x[0])
        filtered = []
        seen_pos = set()
        for pos, cn, out_key in matches:
            if pos in seen_pos:
                continue
            seen_pos.add(pos)
            filtered.append((pos, cn, out_key))

        used_count = defaultdict(int)
        results: List[Dict[str, Dict[str, List[float]]]] = []

        for _, class_name, out_key in filtered:
            idx = used_count[class_name]
            items = class_to_items.get(class_name, [])
            if idx >= len(items):
                continue

            item = items[idx]
            used_count[class_name] += 1

            if drawPoint and draw:
                l, t, r, b = item["bbox"]
                draw.rectangle([l, t, r, b], outline="red", width=2)
                cx, cy = item["center"]
                pr = 5
                draw.ellipse([cx - pr, cy - pr, cx + pr, cy + pr], fill="green", outline="green")

            results.append({out_key: {out_key: item["relative_point"]}})

        return results, vis_image
    
    
    
    
    def transform_image_and_coords_tensor(self,
        image: torch.Tensor,
        text_position: Optional[Dict[str, Dict[Any, Tuple[float, float]]]] = None,
        target_size: int = 512,
        mode: str = 'center_crop'
    ):
        """
        将图像变换为正方形，同时变换坐标（Tensor 版本）
        Args:
        image: torch.Tensor, 形状 (C, H, W)，像素范围 [-1, 1]
        text_position: dict { text: { char_id: [x, y], ... }, ... }，x,y 为相对坐标 (0-1)；None 表示没有坐标
        target_size: 目标正方形边长
        mode: 'padding'、'center_crop' 或 'random_crop'

    Returns:
        transformed_image: torch.Tensor (C, target_size, target_size)，像素范围 [-1, 1]
        transformed_position: dict { text: { char_id: (x, y) } }，变换后的相对坐标 (0-1)；若输入为 None 则返回 None
    """
        assert image.ndim == 3, "image must be a 3D tensor (C, H, W)"
        C, original_h, original_w = image.shape
        device = image.device
        dtype = image.dtype

        # 如果没有坐标，只处理图像
        if not text_position:
            if mode == 'padding':
                max_side = max(original_w, original_h)
                if original_w == original_h:
                    padded = image
                else:
                    if original_w > original_h:
                        pad_total = original_w - original_h
                        pad_top = pad_total // 2
                        pad_bottom = pad_total - pad_top
                        pads = (0, 0, pad_top, pad_bottom)  # (left, right, top, bottom) but for 3D use H,W order
                        # torch.nn.functional.pad expects (left, right, top, bottom) for 3D (C,H,W)
                        # so we need to provide for W then H -> correct order is (left, right, top, bottom)
                        # Here we don't change width, so left=right=0
                        padded = F.pad(image, (0, 0, pad_top, pad_bottom), mode='constant', value=-1.0)
                    else:
                        pad_total = original_h - original_w
                        pad_left = pad_total // 2
                        pad_right = pad_total - pad_left
                        padded = F.pad(image, (pad_left, pad_right, 0, 0), mode='constant', value=-1.0)
                if max_side != target_size:
                    out = _resize_tensor(padded, target_size)
                else:
                    out = padded
                return out.to(dtype=dtype, device=device), None

            else:
                min_side = min(original_w, original_h)
                if mode == 'center_crop':
                    left = (original_w - min_side) // 2
                    top = (original_h - min_side) // 2
                elif mode == 'random_crop':
                    left = random.randint(0, original_w - min_side) if original_w > min_side else 0
                    top = random.randint(0, original_h - min_side) if original_h > min_side else 0
                else:
                    raise ValueError("mode must be 'padding', 'center_crop', or 'random_crop'")

                cropped = image[:, top:top + min_side, left:left + min_side]
                if min_side != target_size:
                    out = _resize_tensor(cropped, target_size)
                else:
                    out = cropped
                return out.to(dtype=dtype, device=device), None

        # 有坐标的情况：先转为绝对坐标（像素）
        abs_coords = _to_abs_coords(text_position, original_w, original_h)

        if mode == 'padding':
            max_side = max(original_w, original_h)
            if original_w >= original_h:
                # pad vertically to match width
                pad_total = original_w - original_h
                pad_top = pad_total // 2
                pad_bottom = pad_total - pad_top
                padded_img = F.pad(image, (0, 0, pad_top, pad_bottom), mode='constant', value=-1.0)
                new_coords = _add_pad_and_shift(abs_coords, pad_left=0, pad_top=pad_top)
            else:
                # pad horizontally to match height
                pad_total = original_h - original_w
                pad_left = pad_total // 2
                pad_right = pad_total - pad_left
                padded_img = F.pad(image, (pad_left, pad_right, 0, 0), mode='constant', value=-1.0)
                new_coords = _add_pad_and_shift(abs_coords, pad_left=pad_left, pad_top=0)

            if max_side != target_size:
                scale = target_size / float(max_side)
                resized_img = _resize_tensor(padded_img, target_size)
                new_coords = _scale_coords(new_coords, scale)
            else:
                resized_img = padded_img

        elif mode in ('center_crop', 'random_crop'):
            min_side = min(original_w, original_h)
            # if mode == 'center_crop':
            left = (original_w - min_side) // 2
            top = (original_h - min_side) // 2
            # else:  # random_crop
            #     left = random.randint(0, original_w - min_side) if original_w > min_side else 0
            #     top = random.randint(0, original_h - min_side) if original_h > min_side else 0

            cropped_img = image[:, top:top + min_side, left:left + min_side]
            # 调整并过滤坐标（移除裁剪区域外的点）
            new_coords = _filter_and_shift_for_crop(abs_coords, left, top, min_side)

            if min_side != target_size:
                scale = target_size / float(min_side)
                resized_img = _resize_tensor(cropped_img, target_size)
                new_coords = _scale_coords(new_coords, scale)
            else:
                resized_img = cropped_img
        else:
            raise ValueError("mode must be 'padding', 'center_crop', or 'random_crop'")

        # 转回相对坐标 (0-1)
        rel_coords = _to_rel_coords(new_coords, float(target_size))

        return resized_img.to(dtype=dtype, device=device), rel_coords


    def __call__(self, datum: dict) -> TrainingSample:
        while True:
            prompt = self._process_prompt(datum)

            assert isinstance(prompt, str)
            image_path = datum["image_path"]

            if image_path.startswith("__unused__"):
                image_path = image_path.replace(
                    "__unused__", "__unused__"
                ).split("?")[0]

            ## NOTE 兼容RGBA读取
            try:
                image = load_image_with_fallbacks(image_path, try_mount_path_if_oss_fail=self.in_mdl, oss_load=self.oss_load)
            except Exception as e:
                logger.info(f"fail to load image from: {image_path} with exception: {e}, try to load data from cache.")
                idx = random.randint(0, len(self.cache) - 1)
                datum = self.cache.pop(idx)
                continue

            ## 获取文字位置
            if self.text_position:
                if self.position_type=='text':
                    ocr_res = datum["ocr_result"]
                    text_position, vis_img = self.generate_char_location_dict_and_visualize(ocr_res, prompt, image,drawPoint=False)
                    # text_position, vis_img = self.generate_char_location_dict_and_visualize(ocr_res, prompt, image,drawPoint=True) 
                elif self.position_type=='logo':
                    ocr_res = datum["ocr_result"]
                    text_position, vis_img = self.generate_logo_location_dict_and_visualize(ocr_res, prompt, image,drawPoint=True)
                elif self.position_type=='obj':
                    ocr_res = datum["ocr_result"]
                    text_position, vis_img = self.generate_obj_location_dict_and_visualize(ocr_res, prompt, image,drawPoint=True)
            else:
                text_position = None

            self.cache.append(datum)
            if len(self.cache) > 10:
                self.cache.pop(0)

            image = image.convert("RGB")
            image_tensor = self.image_transforms(image)

            image_tensor_cropped,text_position_cropped = self.transform_image_and_coords_tensor(image_tensor,
                                                                                        text_position,
                                                                                        target_size=self.target_size,
                                                                                        )

            if self.full_mask_prob > 0 and random.random() < self.full_mask_prob:
                mask_tensor[:] = 1


            if random.random() < self.text_position_drop_prob:
                text_position = None

            sample = TrainingSample(
                image=image_tensor_cropped,
                prompt=prompt,
                image_pil=image,
                text_position=text_position_cropped
            )

            return sample


class SpaGDiTTrainSampleBuilder(SpaGDiTBaseSampleBuilder):
    """
    继承SpaGDiTBaseSampleBuilder，添加分箱操作功能。
    支持根据图像宽高比将数据分箱，用于批处理时保持相同分辨率。
    """
    
    def __init__(
        self,
        image_transforms,
        empty_prompts_prob: float = 0.0,
        random_choose_prompt: bool = False,
        flip_mask_prob: float = 0.0,
        text_position_drop_prob: float = 0.0,
        cache=None,
        mask_transforms=None,
        mask_generator=None,
        add_task_instruction=False,
        full_mask_prob=0.0,
        rec_prompt_prob=0.0,
        oss_load=False,
        text_position=False,
        cond_img=False,
        position_type='text',
        target_size=512,
    ):
        super().__init__(
            image_transforms=image_transforms,
            empty_prompts_prob=empty_prompts_prob,
            random_choose_prompt=random_choose_prompt,
            flip_mask_prob=flip_mask_prob,
            text_position_drop_prob=text_position_drop_prob,
            cache=cache,
            mask_transforms=mask_transforms,
            mask_generator=mask_generator,
            add_task_instruction=add_task_instruction,
            full_mask_prob=full_mask_prob,
            rec_prompt_prob=rec_prompt_prob,
            oss_load=oss_load,
            text_position=text_position,
            cond_img=cond_img,
            position_type=position_type,
            target_size=target_size,
        )
        
        self.resolution = target_size
        print(f"[SpaGDiTTrainSampleBuilder] Initialized with resolution: {self.resolution}")
    
    def get_bucket_key(self, datum: dict,image:Image.Image=None) -> tuple:
        """
        获取数据对应的bucket key
        
        Args:
            datum: 数据字典
            
        Returns:
            tuple: ((target_resolution, source_resolution), bucket_type)
        """
        if hasattr(datum,"ocr_result"):
            try:
                ocr_results = datum.get("ocr_result", {})
                info = ocr_results.get("info", {})
                w = int(info.get("width", 512))
                h = int(info.get("height", 512))
            except:
                # 如果无法获取尺寸，使用默认值
                w, h = 512, 512
        elif hasattr(datum,"detection_result"):
            try:
                ocr_results = datum.get("detection_result", {})
                info = ocr_results.get("info", {})
                w = int(info.get("width", 512))
                h = int(info.get("height", 512))
            except:
                # 如果无法获取尺寸，使用默认值
                w, h = 512, 512
        else:
            try:
                w, h = image.size
            except:
                w, h = 512, 512
        
        # 选择合适的分辨率函数
        if self.resolution == 1024:
            get_size_func = get_size_1024
        elif self.resolution == 768:
            get_size_func = get_size_768
        else:
            get_size_func = get_size_512
            
        reso_target = get_size_func(w, h)
        
        # 处理source分辨率（如果存在）
        reso_source = None
        if "source_width" in datum and "source_height" in datum:
            try:
                source_w = int(datum["source_width"])
                source_h = int(datum["source_height"])
                reso_source = get_size_func(source_w, source_h)
            except:
                pass
        
        size_key = (reso_target, reso_source)
        task_type = datum.get("task_type", "TextToImage")
        bucket_type = "TextToImage" if task_type == "TextToImage" else "MixedTasks"
        
        return (size_key, bucket_type)
    
    def resize_image_to_bucket(self, image: Image.Image, bucket_key: tuple) -> Image.Image:
        """
        根据bucket信息调整图像大小
        
        Args:
            image: PIL Image对象
            bucket_key: bucket键值
            
        Returns:
            Image.Image: 调整后的图像
        """
        size_key, _ = bucket_key
        reso_target, _ = size_key
        
        return image.resize(reso_target, Image.Resampling.LANCZOS)
    
    def __call__(self, datum: dict) -> TrainingSample:
        """
        处理单个数据样本，支持分箱操作
        """
        while True:
            prompt = self._process_prompt(datum)
            if not isinstance(prompt, str):
                print("prompt is not a string.")
                try:
                    prompt = prompt[0]
                except:
                    prompt = ""
                
            
            image_path = datum["image_path"]
            
            if image_path.startswith("__unused__"):
                image_path = image_path.replace(
                    "__unused__", "__unused__"
                ).split("?")[0]
            
            # 加载图像
            try:
                image = load_image_with_fallbacks(
                    image_path, 
                    try_mount_path_if_oss_fail=self.in_mdl, 
                    oss_load=self.oss_load
                )
            except Exception as e:
                logger.info(f"fail to load image from: {image_path} with exception: {e}, try to load data from cache.")
                if self.cache and len(self.cache) > 0:
                    idx = random.randint(0, len(self.cache) - 1)
                    datum = self.cache.pop(idx)
                    continue
                else:
                    raise
            
            # 获取bucket信息并调整图像大小
            bucket_key = self.get_bucket_key(datum)
            
            # 获取文字位置
            text_position = None
            if self.text_position:
                ocr_res = datum.get("ocr_result")
                if ocr_res:
                    if self.position_type == 'text':
                        text_position, vis_img = self.generate_char_location_dict_and_visualize(
                            ocr_res, prompt, image, drawPoint=False
                        )
                    elif self.position_type == 'text*':
                        text_position, vis_img = self.generate_char_location_dict_and_visualize(
                            ocr_res, prompt, image, drawPoint=False,wrapper="*",box_order="tl_tr_br_bl"
                        )
                    elif self.position_type == 'logo':
                        text_position, vis_img = self.generate_logo_location_dict_and_visualize(
                            ocr_res, prompt, image, drawPoint=False
                        )
                    elif self.position_type == 'logo@':
                        text_position, vis_img = self.generate_logo3k_location_dict_and_visualize(
                            ocr_res, prompt, image, drawPoint=False
                        )
                    elif self.position_type == 'obj':
                        text_position, vis_img = self.generate_obj_location_dict_and_visualize(
                            ocr_res, prompt, image, drawPoint=False
                        )
            
            # 添加到cache
            if self.cache is None:
                self.cache = []
            self.cache.append(datum)
            if len(self.cache) > 10:
                self.cache.pop(0)
            
            # 转换图像
            image = image.convert("RGB")
            
            # 根据bucket_key调整图像大小
            image = self.resize_image_to_bucket(image, bucket_key)
            
            # 应用transforms
            image_tensor = self.image_transforms(image)
            
            # 应用全mask概率
            if self.full_mask_prob > 0 and random.random() < self.full_mask_prob:
                pass  # 如果需要mask操作可以在这里添加
            
            # 应用文本位置dropout
            if random.random() < self.text_position_drop_prob:
                text_position = None
            
            sample = TrainingSample(
                image=image_tensor,
                image_url=image_path,
                ocr_res=ocr_res,
                prompt=prompt,
                image_pil=image,
                text_position=text_position
            )
            
            return sample


class SpaGDiTInferSampleBuilder:
    def __init__(self, image_transforms=None, mask_transforms=None, 
                 flip_mask: bool = False, t2i_mask=False, 
                 oss_load=False, text_position=False,
                 position_type="txt",cache=None):
        self.image_transforms = image_transforms
        self.mask_transforms = mask_transforms
        self.flip_mask = flip_mask
        self.t2i_mask = t2i_mask
        self.oss_load = oss_load
        self.in_mdl = False
        self.text_position = text_position
        self.position_type=position_type 
        self.cache = cache

    def generate_char_location_dict(
        self, 
        ocr_res: dict, 
        prompt: str, 
        height: int, 
        width: int
    ) -> CharCoordsDict:
        import re
        from collections import defaultdict
        from typing import List, Dict, DefaultDict


        """
        为prompt中被引号“...”包括的文字生成其每个字符的【相对】中心点坐标字典。

        - 查找prompt中所有被“...”包括的文字。
        - 如果引号内的文字在OCR结果中找到，则计算其每个字符的中心点【绝对】坐标。
        - 将绝对坐标除以图像的宽高，转换为【相对】坐标。
        - 将结果存储在字典中，键为字符，值为一个【内部字典】。
        - 内部字典的键为该字符在【完整prompt字符串中】的绝对位置索引，值为其相对坐标列表。
        
        Args:
            ocr_res (dict): OCR工具返回的结果字典, 格式如 {'texts': [...], 'boxes': [...]}.
            prompt (str): 包含引号标记的完整prompt字符串。
            height (int): 图像的原始高度。
            width (int): 图像的原始宽度。

        Returns:
            defaultdict: 一个字典，映射字符到其坐标字典。
                            例如，对于 prompt='“你好”', 输出为 {'你': {1: [x,y]}, '好': {2: [x,y]}}
        """
        # 0. 安全性检查
        if width == 0 or height == 0:
            print("错误：图像的宽度和高度不能为零。")
            return defaultdict(dict)

        # 1. OCR结果预处理
        text_to_box_map = {text: box for text, box in zip(ocr_res.get('texts', []), ocr_res.get('boxes', []))}
        
        # 2. 初始化结果字典
        char_to_coords_map: CharCoordsDict = defaultdict(dict)
        
        # 3. 查找所有在引号“...”内的文本
        for match in re.finditer(r'“([^”]+)”', prompt):
            phrase_text = match.group(1)
            
            # 4. 检查文本是否存在于OCR结果中
            if phrase_text in text_to_box_map:
                box = text_to_box_map[phrase_text]
                text_len = len(phrase_text)
                
                if text_len == 0:
                    continue

                top_left_x, top_left_y = box[0], box[1]
                top_right_x = box[2]
                bottom_left_y = box[7] 
                
                total_width = top_right_x - top_left_x
                char_width = total_width / text_len
                center_y = (top_left_y + bottom_left_y) / 2
                
                # 5. 遍历每个字符
                for i, char in enumerate(phrase_text):
                    center_x = top_left_x + (i + 0.5) * char_width
                    
                    relative_x = center_x / width
                    relative_y = center_y / height
                    
                    relative_point = [round(relative_x, 4), round(relative_y, 4)]
                    
                    # --- 核心修改点: 计算并使用字符在整个prompt中的绝对位置索引 ---
                    # match.start(1) 是被引号包裹的文本的起始索引
                    # i 是当前字符在被引包裹文本内的相对索引
                    absolute_char_idx = match.start(1) + i
                    
                    # 使用绝对位置索引作为键，存入坐标
                    char_to_coords_map[char][absolute_char_idx] = relative_point

        return char_to_coords_map
        
    def paste_image_on_background(self, rgba_image: Image.Image, 
                                background_image: Image.Image, 
                                position: tuple = (0, 0)) -> Image.Image:
        """
        将一个 RGBA Image 对象粘贴到另一个 Image 对象（背景）上。

        为了防止意外修改原始图片，此函数会在背景图片的副本上进行操作。

        Args:
            rgba_image: 要粘贴的 Pillow 图片对象，应为 RGBA 模式以便利用透明通道。
            background_image: 作为背景的 Pillow 图片对象。可以是任何模式（如 RGB, RGBA）。
            position: 一个包含 (x, y) 坐标的元组，指定粘贴位置的左上角。
                    默认为 (0, 0)。

        Returns:
            一个新的、合并后的 Pillow Image 对象。
        """
        # 确保要粘贴的图片是 RGBA 模式，以便获取 Alpha 通道
        if rgba_image.mode != 'RGBA':
            rgba_image = rgba_image.convert('RGBA')

        # 创建背景图片的一个副本，以避免直接修改原始传入的对象
        output_image = background_image.copy()

        # 使用 RGBA 图片的 Alpha 通道作为蒙版进行粘贴
        # Pillow 能够智能地处理将 RGBA 图像粘贴到不同模式（如RGB）的背景上
        output_image.paste(rgba_image, position, mask=rgba_image)

        return output_image


    def generate_char_location_dict_and_visualize(
        self,
        ocr_res: dict,
        prompt: str,
        image: Image.Image,
        drawPoint: bool = False
    ) -> Tuple[CharCoordsDict, Image.Image]:

        """
        为prompt中被引号“...”包括的文字生成其每个字符的【相对】中心点坐标字典，并返回可视化结果图。

        - 查找prompt中所有被“...”包括的文字。
        - 如果引号内的文字在OCR结果中找到，则通过插值计算其每个字符的中心点【绝对】坐标，
        此方法可适应横排、竖排或倾斜的文本。
        - 将绝对坐标除以图像的宽高，转换为【相对】坐标。
        - 将结果存储在字典中，键为字符，值为一个【内部字典】。
        - 内部字典的键为该字符在【完整prompt字符串中】的绝对位置索引，值为其相对坐标列表。
        - 在输入图片的副本上绘制文本的边界框和每个字符的中心点。

        Args:
            ocr_res (dict): OCR工具返回的结果字典, 格式如 {'texts': [...], 'boxes': [...]}.
                            'boxes' 应为四点坐标 [x1, y1, x2, y2, x3, y3, x4, y4]。
            prompt (str): 包含引号标记的完整prompt字符串。
            image (Image.Image): 待处理的原始Pillow图像对象。

        Returns:
            Tuple[CharCoordsDict, Image.Image]:
            - 一个defaultdict，映射字符到其坐标字典。
            例如，对于 prompt='“你好”', 输出为 {'你': {1: [x,y]}, '好': {2: [x,y]}}
            - 一个新的Pillow Image对象，其中包含了可视化标注。
        """
        
        import re
        from collections import defaultdict
        from typing import List, Dict, DefaultDict, Tuple
        from PIL import Image, ImageDraw
        import json 

        CharCoordsDict = DefaultDict[str, Dict[int, List[float]]]

        # 0. 从图像对象获取尺寸并进行安全性检查
        info = ocr_res['info']
        width, height = info['width'], info['height']

        if width == 0 or height == 0:
            print("错误：图像的宽度和高度不能为零。")
            # return defaultdict(dict), image

        # 创建一个可绘制的图像副本用于可视化
        vis_image = image.copy()

        if drawPoint:
            draw = ImageDraw.Draw(vis_image)

        # 1. OCR结果预处理
        # 假设 'boxes' 是一个列表，其中每个box是包含8个浮点数的列表（4个点的xy坐标）
        text_to_box_map = {text: box for text, box in zip(ocr_res.get('texts', []), ocr_res.get('boxes', []))}

        # 2. 初始化结果字典
        char_to_coords_map: CharCoordsDict = defaultdict(dict)

        
        # 还原转义双引号
        normalized_prompt = prompt.replace('\\"', '"')

        # 同时支持多种引号
        quotes_pattern = re.compile(
            r'(?:“([^”]+)”|"([^"]+)"|‘([^’]+)’|\'([^\']+)\'|「([^」]+)」|『([^』]+)』)'
        )

        # 多脚本联合检测（阿拉伯、天城文、孟加拉语、日语、韩语、泰语）

        script_class = (
            # Arabic + supplements/presentation
            r'\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF'
            # Devanagari (Hindi) + Vedic + Extended
            r'\u0900-\u097F\u1CD0-\u1CFF\uA8E0-\uA8FF'
            # Bengali 
            r'\u0980-\u09FF'
            # Japanese: Hiragana, Katakana, Katakana Phonetic Extensions, CJK, Compatibility Ideographs, Halfwidth Katakana
            r'\u3040-\u309F\u30A0-\u30FF\u31F0-\u31FF\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\uFF65-\uFF9F'
            # Korean: Hangul syllables, Jamo, Extended A/B, Compatibility Jamo, Halfwidth Hangul
            r'\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F\uA960-\uA97F\uD7B0-\uD7FF\uFFA0-\uFFDC'
            # Thai
            r'\u0E00-\u0E7F'
        )


        script_re = re.compile(f'[{script_class}]')

        # 用于判定 RTL（这里只针对阿拉伯）
        rtl_re = re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]')

        # 尝试使用 regex 库按字素簇拆分（更准确）
        try:
            import regex as rxx
            def split_units(s):
                # 返回 (clusters, cluster_offsets)
                clusters = [m.group(0) for m in rxx.finditer(r'\X', s)]
                offsets = []
                pos = 0
                for c in clusters:
                    offsets.append(pos)
                    pos += len(c)
                return clusters, offsets
        except ImportError:
            def split_units(s):
                # 退回逐 codepoint（可能把组合记号拆散）
                clusters = list(s)
                offsets = list(range(len(s)))
                return clusters, offsets
        def is_valid_number(value,width=None,height=None) -> bool:
            """检查值是否为有效的数字（不是NaN、None或无穷大）"""
            if value is None:
                return False
            try:
                # 检查是否为NaN
                if isinstance(value, float) and math.isnan(value):
                    return False
                # 检查是否为无穷大
                if isinstance(value, float) and math.isinf(value):
                    return False
                # if value<0:
                #     return False
                # if width is not None:
                #     if value>max(width,height):
                #         return False
                # 尝试转换为float检查数值有效性
                float(value)
                return True
            except (TypeError, ValueError):
                return False

        def validate_box(box,width,height) -> bool:
            """验证box的有效性：8个有效的数字"""
            if not isinstance(box, (list, tuple)) or len(box) != 8:
                return False

            return all(is_valid_number(coord,width,height) for coord in box)

        def validate_coordinates(center_x, center_y, width, height) -> bool:
            """验证坐标的有效性"""
            if not all(is_valid_number(val) for val in [center_x, center_y, width, height]):
                return False
            if width <= 0 or height <= 0:
                return False
            return True

        def validate_prompt_index(index) -> bool:
            """
            验证prompt中的绝对位置索引：
            - 必须是非负整数
            - 必须是有效的数字
            """
            if not isinstance(index, int):
                return False
            if index < 0:
                return False
            return True

        for match in quotes_pattern.finditer(normalized_prompt):

            phrase_candidate = None
            matched_group_idx = None
            # 取匹配到的内容（可能在多个分组之一）
            for group_idx in range(1, 7):
                candidate = match.group(group_idx)
                if candidate is not None:
                    phrase_candidate = candidate
                    matched_group_idx = group_idx
                    break
            if phrase_candidate is None:
                continue
            phrase_candidate = phrase_candidate.replace(',','')
            # 过滤：只处理包含目标脚本的文本
            if not script_re.search(phrase_candidate):
                continue

            phrase_text = phrase_candidate.strip()
            if not phrase_text:
                continue
            is_rtl = bool(rtl_re.search(phrase_text))

            # 4. 检查文本是否存在于 OCR 结果中
            if phrase_text not in text_to_box_map:
                continue

            box = text_to_box_map[phrase_text]

            if not validate_box(box,width,height):
                print(f"警告：文本 '{phrase_text}' 的box包含无效坐标，跳过处理。Box: {box}")
                continue

            # 5. 计算每个字符（或字素簇）的中心
            # p1, p2, p3, p4 分别为 左上, 右上, 右下, 左下

            # box 位置为 左上, 右上, 右下, 左下
            # p1 = (box[0], box[1])
            # p2 = (box[2], box[3])
            # p3 = (box[4], box[5])
            # p4 = (box[6], box[7])


            # box 位置为 左下, 左上, 右上, 右下

            p1 = (box[2], box[3])  # 左上
            p2 = (box[4], box[5])  # 右上
            p3 = (box[6], box[7])  # 右下
            p4 = (box[0], box[1])  # 左下






            units, offsets = split_units(phrase_text)
            text_len = len(units)
            if text_len == 0:
                print('error: no text matched')
                continue

            # 可视化整框
            if drawPoint:
                draw.polygon([p1, p2, p3, p4], outline='red', width=2)

            box_width = math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
            # p1→p4 是左边高度
            box_height = math.sqrt((p4[0] - p1[0])**2 + (p4[1] - p1[1])**2)
            if box_height>box_width:
                is_vertical=True
            else:
                is_vertical=False

            for i, unit in enumerate(units):
                try:
                    # t 是当前“单位”（字符或字素簇）在整体中的比例位置
                    t = (i + 0.5) / text_len
                    if is_rtl:
                        t = 1 - t

                    # 顶边与底边线性插值
                    if is_vertical:
                        # ✅ 竖直文本：沿着垂直方向插值
                        # 左边：p1(左上) → p4(左下)
                        left_edge_pt_x = p1[0] + t * (p4[0] - p1[0])
                        left_edge_pt_y = p1[1] + t * (p4[1] - p1[1])

                        # 右边：p2(右上) → p3(右下)
                        right_edge_pt_x = p2[0] + t * (p3[0] - p2[0])
                        right_edge_pt_y = p2[1] + t * (p3[1] - p2[1])

                        # 中点即中心
                        center_x = (left_edge_pt_x + right_edge_pt_x) / 2
                        center_y = (left_edge_pt_y + right_edge_pt_y) / 2
                    else:
                        # ✅ 水平文本：沿着水平方向插值
                        # 顶边：p1(左上) → p2(右上)
                        top_edge_pt_x = p1[0] + t * (p2[0] - p1[0])
                        top_edge_pt_y = p1[1] + t * (p2[1] - p1[1])

                        # 底边：p4(左下) → p3(右下)
                        bottom_edge_pt_x = p4[0] + t * (p3[0] - p4[0])
                        bottom_edge_pt_y = p4[1] + t * (p3[1] - p4[1])

                        # 中点即中心
                        center_x = (top_edge_pt_x + bottom_edge_pt_x) / 2
                        center_y = (top_edge_pt_y + bottom_edge_pt_y) / 2

                    # ✅ 新增：验证坐标有效性
                    # if not validate_coordinates(center_x, center_y, width, height):
                    #     print(f"警告：文本 '{phrase_text}' 字符 '{unit}' 的中心坐标无效 "
                    #         f"({center_x}, {center_y})，使用默认坐标 [0, 0]")
                    #     relative_point = [0, 0]
                    # else:
                        # 6. 相对坐标
                    relative_x = center_x / width
                    relative_y = center_y / height
                    
                    if relative_x<0 or relative_x>1 or relative_y<0 or relative_y>1:
                        print(f"警告：文本 '{phrase_text}' 字符 '{unit}' 的中心坐标无效 ")
                        
                        if relative_x<0:
                            relative_x = 0.002
                        if relative_x>1:
                            relative_x = 0.998
                        if relative_y<0:
                            relative_y = 0.002
                        if relative_y>1:
                            relative_y = 0.998
                        print( f"使用坐标{relative_x}, {relative_y}")
                               
                                
                        relative_point = [round(relative_x, 4), round(relative_y, 4)]

                    # ✅ 新增：验证prompt中的绝对位置索引
                    absolute_char_idx = match.start(matched_group_idx) + offsets[i]


                    if not validate_prompt_index(absolute_char_idx):
                        print(f"警告：文本 '{phrase_text}' 字符 '{unit}' 的prompt索引无效 ({absolute_char_idx})，"
                            f"使用默认索引 0")
                        absolute_char_idx = 0



                    # 小圆点可视化
                    if drawPoint:
                        point_radius = 3
                        draw.ellipse(
                            (center_x - point_radius, center_y - point_radius,
                            center_x + point_radius, center_y + point_radius),
                            fill='green', outline='green'
                        )


                    relative_point = [round(relative_x, 4), round(relative_y, 4)]

                    # 使用字素簇在原 prompt 中的绝对位置索引
                    absolute_char_idx = match.start(group_idx) + offsets[i]

                    # 写入字典
                    if unit not in char_to_coords_map:
                        char_to_coords_map[unit] = {}
                    char_to_coords_map[unit][absolute_char_idx] = relative_point
                except Exception as e:
                    print(f"错误：处理文本 '{phrase_text}' 字符 '{unit}' 时发生异常：{e}")
                    # 出错时使用默认值
                    if unit not in char_to_coords_map:
                        char_to_coords_map[unit] = {}
                    char_to_coords_map[unit][0] = [0, 0]
                    continue




        return char_to_coords_map, vis_image


    def __call__(self, datum: dict) -> InferenceSample:
        while True:
            prompt = datum.get("prompt", None)

            image_path = datum["image_path"]

            ## NOTE 兼容RGBA读取
            try:
                image = load_image_with_fallbacks(image_path, try_mount_path_if_oss_fail=self.in_mdl, oss_load=self.oss_load)
            except Exception as e:
                logger.info(f"fail to load image from: {image_path} with exception: {e}, try to load data from cache.")
                idx = random.randint(0, len(self.cache) - 1)
                datum = self.cache.pop(idx)
                continue
            
            image = image.convert("RGB")
            if self.text_position:
                ocr_res = datum["ocr_result"]
                if self.position_type == 'text':
                    text_position, vis_img = self.generate_char_location_dict_and_visualize(
                        ocr_res, prompt, image,drawPoint=False)

                elif self.position_type == 'logo':
                    text_position, vis_img = SpaGDiTTrainSampleBuilder.generate_logo_location_dict_and_visualize(
                        ocr_res, prompt, image, drawPoint=False
                    )
                elif self.position_type == 'logo@':
                    text_position, vis_img = SpaGDiTTrainSampleBuilder.generate_logo3k_location_dict_and_visualize(
                        ocr_res, prompt, image, drawPoint=False
                    )
                elif self.position_type == 'obj*':
                    text_position, vis_img = SpaGDiTTrainSampleBuilder.generate_obj_location_dict_and_visualize(
                        ocr_res, prompt, image, drawPoint=False,wrappers="*"
                    )
                elif self.position_type == 'obj':
                    text_position, vis_img = SpaGDiTTrainSampleBuilder.generate_obj_location_dict_and_visualize(
                        ocr_res, prompt, image, drawPoint=False
                    )

            else:
                text_position = None

            if self.image_transforms is not None:
                image = self.image_transforms(image)

            sample = InferenceSample(image=image, prompt=prompt,text_position=text_position)
            return sample

