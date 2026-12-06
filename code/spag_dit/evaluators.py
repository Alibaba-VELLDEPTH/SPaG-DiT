import itertools
import json
import logging
import os
from typing import List, Tuple

import pandas as pd
from detectron2.utils.file_io import PathManager
from detectron2.evaluation import DatasetEvaluator
from PIL import Image

from spag_dit import comm
def oss_path_to_url(p): return str(p)
from spag_dit.structures import FluxInjectionInferenceSample, SDXLInferenceSample
from spag_dit.testing_utils import generate_html, get_md5, html_head

logger = logging.getLogger(__name__)


class ImageVisualizer(DatasetEvaluator):
    def __init__(
        self,
        html_path: str,
        image_save_dir: str,
        image_save_format="png",
        md5_as_pred_name: bool = True,
        auto_count_and_add_to_html_name: bool = True,
        keep_previous_vis: int = 0,
        prompt_as_vis_name: bool = False,
        duplicate_removal: bool = True,
    ):
        """

        Args:
            html_path: 保存html的路径。支持本地路径、或者oss路径.
            image_save_dir:  保存可视化图片路径，必须是oss路径，且在`local_dir` bucket里.
            image_save_format: 保存可视化的图片的格式，默认为png.
            md5_as_pred_name: 是否用可视化图片的md5作为图片名字，默认为True。若为false则使用input image的name。
            auto_count_and_add_to_html_name: 考虑到训练时会多次做validation，而html_path是写死的，后面的validation的可视化结果会
                覆盖掉前面的结果，因而增加这个选项。若为True则会自动统计执行的次数，然后在save html时给名字加上`_i`作为后缀以区分。
            keep_previous_vis： 保存前几次可视化的结果，merge到最新的可视化结果里（从左往右依次变新）。为0时不merge。
        """
        assert html_path.endswith(".html"), f"html_path:{html_path} should be *.html"
        self.html_path = html_path
        self.auto_count_and_add_to_html_name = auto_count_and_add_to_html_name
        if auto_count_and_add_to_html_name:
            self.count = 0

        self.oss_manager = None
        if image_save_dir.startswith("remote://"):
            if os.environ.get("AVCORE_DISABLE_OSS") == "1":
                raise ValueError("OSS visualization is disabled; use a local output directory")
            self.oss_manager = get_oss_manager_is_content_gen()
            assert self.oss_manager._is_valid_oss_path(
                image_save_dir
            ), "image_save_dir is not a valid oss path of bucket 'local_dir'."
        else:
            if html_path.startswith("remote://"):
                raise ValueError("Local images require a local HTML output path")
            os.makedirs(image_save_dir, exist_ok=True)
            os.makedirs(os.path.dirname(os.path.abspath(html_path)), exist_ok=True)
        self.image_save_dir = image_save_dir

        self.image_save_format = image_save_format
        self.md5_as_pred_name = md5_as_pred_name
        self.keep_previous_vis = keep_previous_vis
        self.prompt_as_vis_name = prompt_as_vis_name
        self.duplicate_removal = duplicate_removal
        if comm.is_main_process():
            self.previous_vis = []

        self.case_urls: List[Tuple[str, List[str]]] = []

    def _save_image(self, image, path):
        if self.oss_manager is not None:
            self.oss_manager.upload_image(image, path)
            return self.oss_manager.oss_path_to_url(path)
        image.save(path, format=self.image_save_format)
        return os.path.relpath(path, os.path.dirname(os.path.abspath(self.html_path)))

    def reset(self):
        self.case_urls.clear()

    def process(self, samples: List[SDXLInferenceSample], preds: list):
        for sample, pred_imgs in zip(samples, preds):

            print(sample.prompt)
            if sample.image_name is not None:
                image_name = sample.image_name
            else:
                image_name = get_md5(sample.image, self.image_save_format)

            if sample.url is not None:
                input_img_url = sample.url
            else:
                oss_save_path = os.path.join(self.image_save_dir, f"{image_name}.{self.image_save_format}")
                input_img_url = self._save_image(sample.image, oss_save_path)

            pred_urls = []
            for i, pred_img in enumerate(pred_imgs):
                assert isinstance(pred_img, Image.Image)
                if self.md5_as_pred_name:
                    pred_name = get_md5(pred_img, self.image_save_format)
                else:
                    pred_name = f"{image_name}_res{i}"

                oss_save_path = os.path.join(self.image_save_dir, f"{pred_name}.{self.image_save_format}")
                pred_img_url = self._save_image(pred_img, oss_save_path)
                print(pred_img_url)
                pred_urls.append(pred_img_url)

            if self.prompt_as_vis_name:
                self.case_urls.append((image_name + "-" + sample.prompt, [input_img_url] + pred_urls))
            else:
                self.case_urls.append((image_name, [input_img_url] + pred_urls))

    def evaluate(self):
        if comm.get_world_size() > 1:
            all_results = comm.gather(self.case_urls, dst=0)
            all_results = list(itertools.chain(*all_results))
        else:
            all_results = self.case_urls

        if comm.is_main_process():
            if self.auto_count_and_add_to_html_name:
                html_path = f"{self.html_path[:-5]}_{self.count}.html"
                self.count += 1
            else:
                html_path = self.html_path

            logger.info(f"Write visualization result to html: {html_path}")

            if self.duplicate_removal:
                # accelerate prepare的even_batches为True，可能会对test data做pad使得各gpu的图片数量一致。
                # 这里我们做一个去重
                unique_results = {x[0]: x for x in all_results}
                all_results = list(unique_results.values())

            # 按照image_name排序，让多次运行时的可视化顺序是一致的，方便人眼比较
            all_results.sort(key=lambda x: x[0])
            if self.keep_previous_vis > 0:
                # 因为sort排序过了，所以可以通过idx直接将同一个图的结果对应起来。
                for i, (_, urls) in enumerate(all_results):
                    for prev_vis in self.previous_vis:
                        urls.insert(-1, prev_vis[i])

                cur_pred_urls = [urls[-1] for _, urls in all_results]
                self.previous_vis.append(cur_pred_urls)
                if len(self.previous_vis) > self.keep_previous_vis:
                    self.previous_vis.pop(0)

            with PathManager.open(html_path, "w", encoding="utf-8") as f:
                f.write(html_head)
                for name, urls in all_results:
                    #     f.write(generate_html(urls, name))
                    html_content = generate_html(urls, name)
                    try:
                        f.write(html_content)
                    except UnicodeEncodeError:
                        # 捕获到错误，回退到 'ascii' 编码，并用 '?' 替换无法编码的字符
                        print(f"Warning: UnicodeEncodeError occurred. Replacing non-ASCII chars in content for: {name}")
                        safe_content = html_content.encode('ascii', 'replace').decode('ascii')
                        f.write(safe_content)

            csv_path = html_path.replace(".html", ".csv")
            logger.info("Write visualization to {}".format(csv_path))
            logger.info("Write visualization to {}".format(html_path))
            col_names = ["image_name"] + [f"info{i}" for i in range(len(all_results[0][1]))]
            col_data = [[name] + urls for name, urls in all_results]
            df = pd.DataFrame(col_data, columns=col_names)

            try:
                # 1. 使用 PathManager 以 UTF-8 编码打开文件句柄 f
                with PathManager.open(csv_path, "w", encoding="utf-8") as f:
                    df.to_csv(f, index=False) 
            except UnicodeEncodeError as e:
                logger.warning(f"Severe UnicodeEncodeError during CSV write: {e}. Attempting direct write with replacement.")
                df.to_csv(csv_path, index=False, encoding="utf-8", errors='replace')

        return ""


class ImageVisualizerWithOCR(ImageVisualizer):
    def __init__(
        self,
        html_path: str,
        image_save_dir: str,
        image_save_format="png",
        md5_as_pred_name: bool = True,
        auto_count_and_add_to_html_name: bool = True,
        keep_previous_vis: int = 0,
        prompt_as_vis_name: bool = False,
        duplicate_removal: bool = True,
    ):
        """
        继承ImageVisualizer，添加OCR结果和原始URL到可视化结果中。

        Args:
            其他参数同ImageVisualizer
        """
        super().__init__(
            html_path=html_path,
            image_save_dir=image_save_dir,
            image_save_format=image_save_format,
            md5_as_pred_name=md5_as_pred_name,
            auto_count_and_add_to_html_name=auto_count_and_add_to_html_name,
            keep_previous_vis=keep_previous_vis,
            prompt_as_vis_name=prompt_as_vis_name,
            duplicate_removal=duplicate_removal,
        )
        # 存储扩展信息：(name, urls, prompt, ocr_result, original_url)
        self.case_urls_with_metadata: List[Tuple[str, List[str], str, str, str]] = []

    def reset(self):
        super().reset()
        self.case_urls_with_metadata.clear()

    def process(self, samples: List[SDXLInferenceSample], preds: list):
        for sample, pred_imgs in zip(samples, preds):
            if sample.image_name is not None:
                image_name = sample.image_name
            else:
                image_name = get_md5(sample.image, self.image_save_format)

            if sample.url is not None:
                input_img_url = sample.url
            else:
                oss_save_path = os.path.join(self.image_save_dir, f"{image_name}.{self.image_save_format}")
                input_img_url = self._save_image(sample.image, oss_save_path)

            pred_urls = []
            for i, pred_img in enumerate(pred_imgs):
                assert isinstance(pred_img, Image.Image)
                if self.md5_as_pred_name:
                    pred_name = get_md5(pred_img, self.image_save_format)
                else:
                    pred_name = f"{image_name}_res{i}"

                oss_save_path = os.path.join(self.image_save_dir, f"{pred_name}.{self.image_save_format}")
                pred_img_url = self._save_image(pred_img, oss_save_path)
                pred_urls.append(pred_img_url)

            if self.prompt_as_vis_name:
                vis_name = image_name + "-" + sample.prompt
            else:
                vis_name = image_name

            # 获取OCR结果和原始URL
            ocr_result = getattr(sample, 'ocr_result', '')
            original_url = sample.url if sample.url is not None else ''

            # 同时存储到两个列表中
            self.case_urls.append((vis_name, [input_img_url] + pred_urls))
            self.case_urls_with_metadata.append(
                (vis_name, [input_img_url] + pred_urls, sample.prompt, ocr_result, original_url)
            )

    def evaluate(self):
        if comm.get_world_size() > 1:
            all_results = comm.gather(self.case_urls_with_metadata, dst=0)
            all_results = list(itertools.chain(*all_results))
        else:
            all_results = self.case_urls_with_metadata

        if comm.is_main_process():
            if self.auto_count_and_add_to_html_name:
                html_path = f"{self.html_path[:-5]}_{self.count}.html"
                self.count += 1
            else:
                html_path = self.html_path

            logger.info(f"Write visualization result to html: {html_path}")

            if self.duplicate_removal:
                # 使用name作为key去重
                unique_results = {x[0]: x for x in all_results}
                all_results = list(unique_results.values())

            # 按照image_name排序
            all_results.sort(key=lambda x: x[0])

            if self.keep_previous_vis > 0:
                for i, (_, urls, _, _, _) in enumerate(all_results):
                    for prev_vis in self.previous_vis:
                        urls.insert(-1, prev_vis[i])

                cur_pred_urls = [urls[-1] for _, urls, _, _, _ in all_results]
                self.previous_vis.append(cur_pred_urls)
                if len(self.previous_vis) > self.keep_previous_vis:
                    self.previous_vis.pop(0)

            # 写入HTML
            with PathManager.open(html_path, "w", encoding="utf-8") as f:
                f.write(html_head)
                for name, urls, prompt, ocr_result, original_url in all_results:
                    # 构建包含额外信息的HTML内容
                    html_content = self._generate_html_with_metadata(
                        urls, name, prompt, ocr_result, original_url
                    )
                    try:
                        f.write(html_content)
                    except UnicodeEncodeError:
                        logger.warning(f"UnicodeEncodeError occurred. Replacing non-ASCII chars for: {name}")
                        safe_content = html_content.encode('ascii', 'replace').decode('ascii')
                        f.write(safe_content)

            # 写入CSV
            csv_path = html_path.replace(".html", ".csv")
            logger.info("Write visualization to {}".format(csv_path))
            logger.info("Write visualization to {}".format(html_path))

            # 构建CSV数据
            col_names = [
                "image_name",
                "prompt",
                "ocr_result",
                "original_url",
            ] + [f"info{i}" for i in range(len(all_results[0][1]))]

            col_data = [
                [name, prompt, ocr_result, original_url] + urls
                for name, urls, prompt, ocr_result, original_url in all_results
            ]

            df = pd.DataFrame(col_data, columns=col_names)

            try:
                with PathManager.open(csv_path, "w", encoding="utf-8") as f:
                    df.to_csv(f, index=False)
            except UnicodeEncodeError as e:
                logger.warning(f"Severe UnicodeEncodeError during CSV write: {e}. Attempting direct write with replacement.")
                df.to_csv(csv_path, index=False, encoding="utf-8", errors='replace')

        return ""

    def _generate_html_with_metadata(
        self,
        urls: List[str],
        name: str,
        prompt: str,
        ocr_result: str,
        original_url: str,
    ) -> str:
        """
        生成包含元数据的HTML内容
        
        Args:
            urls: 图片URL列表
            name: 可视化名称
            prompt: 提示词
            ocr_result: OCR结果
            original_url: 原始URL
            
        Returns:
            HTML字符串
        """
        # 首先使用原有的generate_html函数生成基础HTML
        base_html = generate_html(urls, name)

        # 在基础HTML中插入元数据信息
        metadata_html = f"""
        <div style="margin: 20px 0; padding: 10px; border-left: 4px solid #4CAF50; background-color: #f9f9f9;">
            <div><strong>Prompt:</strong> {self._escape_html(prompt)}</div>
            <div><strong>Original URL:</strong> <a href="{self._escape_html(original_url)}" target="_blank">{self._escape_html(original_url)}</a></div>
            <div><strong>OCR Result:</strong> {self._escape_html(ocr_result)}</div>
        </div>
        """

        # 将metadata_html插入到base_html中（在</div>前面）
        if '</div>' in base_html:
            insertion_point = base_html.rfind('</div>')
            return base_html[:insertion_point] + metadata_html + base_html[insertion_point:]
        else:
            return base_html + metadata_html

    @staticmethod
    def _escape_html(text: str) -> str:
        """
        转义HTML特殊字符
        
        Args:
            text: 需要转义的文本
            
        Returns:
            转义后的文本
        """
        if not isinstance(text, str):
            text = str(text)
        return (
            text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&#39;")
        )



class InjectionVisualizer(ImageVisualizer):
    def process(self, samples: List[FluxInjectionInferenceSample], preds: list):
        for sample, pred_imgs in zip(samples, preds):
            if sample.image_name is not None:
                image_name = sample.image_name
            else:
                image_name = get_md5(sample.image, self.image_save_format)

            if sample.url is not None:
                input_img_url = sample.url
            else:
                oss_save_path = os.path.join(self.image_save_dir, f"{image_name}.{self.image_save_format}")
                self.oss_manager.upload_image(sample.image, oss_save_path)
                input_img_url = oss_path_to_url(oss_save_path)

            if sample.mask_path is not None:
                mask_path = sample.mask_path
            else:
                assert sample.mask is not None
                mask_name = get_md5(sample.mask, self.image_save_format)
                mask_path = os.path.join(self.image_save_dir, f"{mask_name}.{self.image_save_format}")
                self.oss_manager.upload_image(sample.mask, mask_path)

            injection_img_urls = []
            for k in sample.injection_images:
                injection_img = sample.injection_images[k]
                img_name = get_md5(injection_img, self.image_save_format)
                img_path = os.path.join(self.image_save_dir, f"{img_name}.{self.image_save_format}")
                self.oss_manager.upload_image(injection_img, img_path)
                img_url = oss_path_to_url(img_path)
                injection_img_urls.append(img_url)

            if mask_path.startswith("remote://"):
                mask_path = oss_path_to_url(mask_path)

            pred_urls = []
            for i, pred_img in enumerate(pred_imgs):
                assert isinstance(pred_img, Image.Image)
                if self.md5_as_pred_name:
                    pred_name = get_md5(pred_img, self.image_save_format)
                else:
                    pred_name = f"{image_name}_res{i}"

                oss_save_path = os.path.join(self.image_save_dir, f"{pred_name}.{self.image_save_format}")
                self.oss_manager.upload_image(pred_img, oss_save_path)
                pred_img_url = self.oss_manager.oss_path_to_url(oss_save_path)
                pred_urls.append(pred_img_url)

            gt_urls = [input_img_url] + injection_img_urls + [mask_path]

            if self.prompt_as_vis_name:
                self.case_urls.append((image_name + "-" + sample.prompt, gt_urls + pred_urls))
            else:
                self.case_urls.append((image_name, gt_urls + pred_urls))


class MultiLabelClassificationEvaluator(DatasetEvaluator):
    def __init__(self, score_thresh=0.5, html_path=None, res_path=None):
        self.score_thresh = score_thresh
        self.html_path = html_path
        self.res_path = res_path
        self.num_correct = 0
        self.num_total = 0
        self.vis = []
        self.res = []

    def reset(self):
        self.vis.clear()
        self.res.clear()
        self.num_correct = 0
        self.num_total = 0

    def process(self, samples: List, pred_scores: list):
        for sample, score in zip(samples, pred_scores):
            score = score.detach().cpu()
            hits = (score >= self.score_thresh) == sample.label
            self.num_correct += hits.sum().item()
            self.num_total += len(hits)
            if self.html_path is not None and sample.url is not None:
                strs = []
                for i in range(len(score)):
                    flag = "T" if hits[i] else "F"
                    s = f"{score[i]:.2f}"
                    strs.append(f"{flag}: {s}")

                self.vis.append((sample.url, ",".join(strs)))

            if self.res_path is not None:
                self.res.append(dict(url=sample.url, scores=score.detach().cpu().numpy().tolist()))

    def evaluate(self):
        if comm.get_world_size() > 1:
            num_total = sum(comm.gather(self.num_total, dst=0))
            num_correct = sum(comm.gather(self.num_correct, dst=0))
            if self.html_path is not None:
                vis = comm.gather(self.vis, dst=0)
                vis = list(itertools.chain(*vis))
            else:
                vis = self.vis

            if self.res_path is not None:
                res = comm.gather(self.res, dst=0)
                res = list(itertools.chain(*res))
            else:
                res = self.res
        else:
            num_total = self.num_total
            num_correct = self.num_correct
            vis = self.vis
            res = self.res

        if comm.is_main_process():
            accuracy = num_correct / num_total
            if self.html_path is not None and len(vis) > 0:
                html_path = os.path.join(self.html_path, "vis.html")
                logger.info(f"Visualize classification result to html: {html_path}")
                with PathManager.open(html_path, "w") as f:
                    f.write(html_head)
                    for url, name in vis:
                        f.write(generate_html([url], name))

            if self.res_path is not None and len(res) > 0:
                res_path = os.path.join(self.res_path, "res.json")
                logger.info(f"Dump classification result to json: {res_path}.")
                with PathManager.open(res_path, "w") as f:
                    json.dump(res, f, indent=2)

            return {"all_accuracy": accuracy}

        return ""
