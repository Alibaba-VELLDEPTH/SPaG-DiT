import pandas as pd
import json
import requests
from io import BytesIO
from PIL import Image
import easyocr
import os
import Levenshtein
import numpy as np
import torch
import pyiqa
import tempfile
from torchvision import transforms
from tqdm import tqdm

# ===== 语言映射和OCR初始化 =====
LANGUAGE_MAP = {
    'Japanese': 'ja',
    'Arabic': 'ar',
    'Hindi': 'hi',
    'Korean': 'ko',
    'Bangla': 'bn'
}

def extract_language_from_prompt(prompt_text):
    """
    从prompt文本中识别语言类型，基于Unicode字符范围
    快速识别：只需检测到一个字符就返回
    
    Parameters:
    -----------
    prompt_text: str
        prompt 文本内容
    
    Returns:
    --------
    str: 语言代码 ('ar', 'ja', 'hi', 'ko', 'bn')
    """
    if not prompt_text or not isinstance(prompt_text, str):
        return 'ko'  # 默认语言
    
    # 定义各语言的Unicode范围
    unicode_ranges = {
        'ar': [(0x0600, 0x06FF)],  # 阿拉伯文
        'ja': [(0x3040, 0x309F), (0x30A0, 0x30FF), (0x4E00, 0x9FFF)],  # 日文(平假名、片假名、汉字)
        'hi': [(0x0900, 0x097F)],  # 印地文(天城文)
        'ko': [(0xAC00, 0xD7AF)],  # 韩文(谚文)
        'bn': [(0x0980, 0x09FF)]   # 孟加拉文
    }
    
    # 扫描文本，快速识别
    for char in prompt_text:
        char_code = ord(char)
        for lang, ranges in unicode_ranges.items():
            for start, end in ranges:
                if start <= char_code <= end:
                    print(f"✓ 检测到语言: {lang} (字符: '{char}')")
                    return lang
    
    print(f"⚠️ 无法从prompt识别语言，使用默认语言 'ko'")
    return 'ko'
    
LANGUAGE_READERS = {}

def init_ocr_readers(languages=['ar', 'ja', 'hi', 'ko', 'bn']):
    """初始化多语言 OCR readers"""
    global LANGUAGE_READERS
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 使用设备: {device}")
    
    for lang in languages:
        print(f"📖 初始化 {lang} 语言 reader...")
        LANGUAGE_READERS[lang] = easyocr.Reader([lang], gpu=(device.type == 'cuda'))
    
    print(f"✅ 已初始化 {len(LANGUAGE_READERS)} 个语言 reader\n")

def get_language_code(language_name):
    """
    从 JSON 中的语言名称转换为语言代码
    """
    if isinstance(language_name, list):
        if language_name:
            language_name = language_name[0]
        else:
            return 'ja'  # 默认语言
    
    language_name = language_name.strip() if isinstance(language_name, str) else str(language_name)
    
    # 精确匹配
    if language_name in LANGUAGE_MAP:
        return LANGUAGE_MAP[language_name]
    
    # 模糊匹配
    language_name_lower = language_name.lower()
    for key, value in LANGUAGE_MAP.items():
        if key.lower() in language_name_lower or language_name_lower in key.lower():
            return value
    
    print(f"⚠️ 未知的语言: {language_name}，使用默认语言 'ja'")
    return 'ja'

def download_image(url):
    """下载图片"""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content)).convert('RGB')
        return image
    except Exception as e:
        print(f"⚠️ 无法下载或打开图片 {url}: {e}")
        return None

def ocr_image(image_input, language='ja'):
    """
    支持传入 URL 或 PIL Image 的 OCR
    """
    try:
        if isinstance(image_input, str):  # 是 URL
            image = download_image(image_input)
            if image is None:
                return [], None
        else:
            image = image_input
        
        # 获取对应语言的 reader
        if language not in LANGUAGE_READERS:
            print(f"⚠️ 语言 {language} 未初始化，使用默认 reader")
            language = list(LANGUAGE_READERS.keys())[0] if LANGUAGE_READERS else 'ja'
        
        reader = LANGUAGE_READERS[language]
        results = reader.readtext(np.array(image), detail=0)
        return [text.strip() for text in results if text.strip()], image
    except Exception as e:
        print(f"⚠️ OCR 处理失败 (语言: {language}): {e}")
        return [], None

def calculate_ned(ls1, ls2):
    """计算归一化编辑距离"""
    edit_dist = Levenshtein.distance(ls1, ls2)
    return 1 - edit_dist / (max(len(ls1), len(ls2)) + 1e-5)

def calculate_ocr_metrics(ocr_texts, ground_truth_texts):
    """
    计算单个图片的 OCR 指标
    返回: sen_acc_list, ned_list, total_lines
    """
    sen_acc_scores = []
    ned_scores = []
    
    if not ocr_texts and not ground_truth_texts:
        return [1], [1], 1
    elif not ground_truth_texts:
        return [0] * len(ocr_texts), [0] * len(ocr_texts), len(ocr_texts)
    elif not ocr_texts:
        return [0] * len(ground_truth_texts), [0] * len(ground_truth_texts), len(ground_truth_texts)




    
    min_len = min(len(ocr_texts), len(ground_truth_texts))
    
    # 匹配的行数
    for i in range(min_len):
        pred = ocr_texts[i]
        gt = ground_truth_texts[i]
        if pred == gt:
            sen_acc_scores.append(1)
        else:
            sen_acc_scores.append(0)

        ned_scores.append(calculate_ned(pred, gt))
    
    # 不匹配的行数（多出来的行）
    extra_lines = abs(len(ocr_texts) - len(ground_truth_texts))
    for _ in range(extra_lines):
        sen_acc_scores.append(0)
        ned_scores.append(0)
    
    total_lines = len(sen_acc_scores)

    if len(ocr_texts)!=len(ground_truth_texts):
        ocr_texts_all = " ".join(ocr_texts)
        ground_truth_texts_all = " ".join(ground_truth_texts)
            # 整体句子准确率
        sen_acc_all = 1 if ocr_texts_all == ground_truth_texts_all else 0
        
        # 整体NED
        ned_all = calculate_ned(ocr_texts_all, ground_truth_texts_all)
        

        ned_scores_mean  = np.mean(ned_scores)
        ned_scores_max = np.max(ned_scores)
        if ned_all>ned_scores_mean and ned_all>ned_scores_max:
            ned_scores = [ned_all]
            sen_acc_scores = [sen_acc_all]
            total_lines = 1


    
    return sen_acc_scores, ned_scores, total_lines

# ===== 图像质量评估 =====
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔧 使用设备: {device}")

# 初始化图像质量评估指标
lpips_metric = pyiqa.create_metric('lpips', device=device)
ssim_metric = pyiqa.create_metric('ssim', device=device)

# 图像预处理
img_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

def calculate_image_metrics(pred_image, gt_image):
    """
    计算 LPIPS, SSIM
    """
    try:
        # 转换为 tensor
        pred_tensor = img_transform(pred_image).unsqueeze(0).to(device)
        gt_tensor = img_transform(gt_image).unsqueeze(0).to(device)
        
        # 计算 LPIPS (越低越好)
        lpips_score = lpips_metric(pred_tensor, gt_tensor).item()
        
        # 计算 SSIM (越高越好)
        ssim_score = ssim_metric(pred_tensor, gt_tensor).item()
        
        return {
            'lpips': lpips_score,
            'ssim': ssim_score
        }
    except Exception as e:
        print(f"⚠️ 图像指标计算失败: {e}")
        return {
            'lpips': None,
            'ssim': None
        }

def calculate_fid_from_folders(pred_folder, gt_folder):
    """
    从两个文件夹计算 FID
    """
    try:
        fid_metric = pyiqa.create_metric('fid', device=device)
        fid_score = fid_metric(pred_folder, gt_folder)
        return fid_score
    except Exception as e:
        print(f"⚠️ FID 计算失败: {e}")
        return None

def save_images_to_folder(images, folder_path):
    """
    将 PIL Image 列表保存到文件夹
    """
    os.makedirs(folder_path, exist_ok=True)
    for idx, img in enumerate(images):
        img_path = os.path.join(folder_path, f"image_{idx:04d}.png")
        img.save(img_path)
    print(f"✅ 已保存 {len(images)} 张图片到 {folder_path}")

def filter_results(df_results, sen_acc_threshold=0.8, ned_threshold=0.8, lpips_threshold=0.3):
    """
    根据阈值筛选评估结果
    
    Parameters:
    -----------
    df_results: pd.DataFrame
        包含评估指标的数据框
    sen_acc_threshold: float
        句子精确度阈值 (0-1, 越高越严格)
    ned_threshold: float
        归一化编辑距离阈值 (0-1, 越高越严格)
    lpips_threshold: float
        LPIPS 阈值 (0-1, 越低越严格)
    
    Returns:
    --------
    pd.DataFrame: 筛选后的数据框
    """
    print(f"\n{'='*80}")
    print(f"🔍 开始数据筛选")
    print(f"{'='*80}")
    print(f"筛选条件:")
    print(f"  - Sen.ACC >= {sen_acc_threshold:.4f}")
    print(f"  - NED >= {ned_threshold:.4f}")
    print(f"  - LPIPS <= {lpips_threshold:.4f}")
    print(f"{'='*80}\n")
    
    original_count = len(df_results)
    
    # 初始化筛选掩码为全 True
    mask = pd.Series([True] * len(df_results), index=df_results.index)
    
    # 筛选 sen_acc
    if 'sen_acc' in df_results.columns:
        sen_acc_mask = df_results['sen_acc'] >= sen_acc_threshold
        mask = mask & sen_acc_mask
        filtered_by_sen_acc = (~sen_acc_mask).sum()
        print(f"  • Sen.ACC 筛选: 排除 {filtered_by_sen_acc} 行")
    
    # 筛选 ned
    if 'ned' in df_results.columns:
        ned_mask = df_results['ned'] >= ned_threshold
        mask = mask & ned_mask
        filtered_by_ned = (~ned_mask).sum()
        print(f"  • NED 筛选: 排除 {filtered_by_ned} 行")
    
    # 筛选 lpips (注意: LPIPS 越低越好，所以用 <=)
    if 'lpips' in df_results.columns:
        # 处理 NaN 值
        lpips_mask = (df_results['lpips'].isna()) | (df_results['lpips'] <= lpips_threshold)
        mask = mask & lpips_mask
        filtered_by_lpips = (~lpips_mask).sum()
        print(f"  • LPIPS 筛选: 排除 {filtered_by_lpips} 行")
    
    filtered_df = df_results[mask].copy()
    final_count = len(filtered_df)
    
    print(f"\n✅ 筛选完成:")
    print(f"  • 原始数据: {original_count} 行")
    print(f"  • 保留数据: {final_count} 行")
    print(f"  • 排除数据: {original_count - final_count} 行")
    print(f"  • 保留比例: {100*final_count/original_count:.2f}%")
    print(f"{'='*80}\n")
    
    return filtered_df

def main(csv_path, json_path=None, output_csv='evaluation_results.csv', 
         sen_acc_threshold=0.8, ned_threshold=0.8, lpips_threshold=0.3,
         output_filtered_csv='evaluation_results_filtered.csv'):
    """
    主评估函数 - 支持多语言OCR评估，并可进行结果筛选
    
    Parameters:
    -----------
    csv_path: str
        输入 CSV 文件路径
    json_path: str
        JSON 文件路径（可选）
    output_csv: str
        评估结果输出 CSV 文件
    sen_acc_threshold: float
        句子精确度筛选阈值 (0-1)
    ned_threshold: float
        归一化编辑距离筛选阈值 (0-1)
    lpips_threshold: float
        LPIPS 筛选阈值 (0-1)
    output_filtered_csv: str
        筛选后结果输出 CSV 文件
    """
    # 1. 读取 CSV
    df = pd.read_csv(csv_path)
    print(f"✅ 读取 CSV 完成，共 {len(df)} 行")
    
    # 保存原始 CSV 列，用于最后保存筛选结果
    original_columns = df.columns.tolist()
    
    # 创建评估结果字典列表
    evaluation_results_list = []

    # OCR 指标 - 按语言分别统计
    ocr_metrics_by_language = {}
    total_lines_by_language = {}
    
    # 图像质量指标
    lpips_list = []
    ssim_list = []
    pred_images_for_fid = []
    gt_images_for_fid = []

    # 2. 遍历 CSV
    print("\n📊 开始评估...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="处理图片"):
        gt_image_url = row['info0']  # GT 图片
        pred_image_url = row['info1']  # 生成的图片
        full_image_name = row['image_name']
        name_list = full_image_name.split('-')
        image_prefix = name_list[0]
        text_list = name_list[1::]
        prompt_text = '-'.join(text_list)
        
        # 获取语言信息（如果存在）
        # language_name = row.get('language', 'ja') if 'language' in row else 'ja'
        # language_code = get_language_code(language_name)

        # language_code, language_name = get_language_code_from_id(full_image_name)
        language_code = extract_language_from_prompt(prompt_text)
        # if language_code!='hi':
        #     continue
            

        # 下载 GT 图片
        gt_image = download_image(gt_image_url)
        if gt_image is None:
            print(f"⚠️ 跳过图片 {image_prefix} - GT 图片下载失败")
            continue

        # 下载预测图片
        pred_image = download_image(pred_image_url)
        if pred_image is None:
            print(f"⚠️ 跳过图片 {image_prefix} - 预测图片下载失败")
            continue

        # ===== OCR 评估 =====
        # 使用对应语言的 EasyOCR 从 GT 图片提取文本
        ground_truth_texts, _ = ocr_image(gt_image, language=language_code)
        # 使用对应语言的 EasyOCR 从预测图片提取文本
        ocr_texts, _ = ocr_image(pred_image, language=language_code)

        # 计算 OCR 指标
        sen_acc_scores, ned_scores, total_lines = calculate_ocr_metrics(ocr_texts, ground_truth_texts)
        
        # 按语言统计
        if language_code not in ocr_metrics_by_language:
            ocr_metrics_by_language[language_code] = {'sen_acc': [], 'ned': []}
            total_lines_by_language[language_code] = 0
        
        ocr_metrics_by_language[language_code]['sen_acc'].extend(sen_acc_scores)
        ocr_metrics_by_language[language_code]['ned'].extend(ned_scores)
        total_lines_by_language[language_code] += total_lines

        # ===== 图像质量评估 =====
        if gt_image.size != pred_image.size:
            pred_image = pred_image.resize(gt_image.size)
        
        metrics = calculate_image_metrics(pred_image, gt_image)
        
        # 初始化当前行的评估结果
        current_result = {
            'image_name': full_image_name,
            'language': language_code,
            'sen_acc': np.mean(sen_acc_scores) if sen_acc_scores else 0,
            'ned': np.mean(ned_scores) if ned_scores else 0,
            'ocr_lines': total_lines,
            'lpips': metrics.get('lpips'),
            'ssim': metrics.get('ssim')
        }
        evaluation_results_list.append(current_result)
        
        if metrics['lpips'] is not None:
            lpips_list.append(metrics['lpips'])
            ssim_list.append(metrics['ssim'])
            
            # 收集用于 FID 计算的图像
            pred_images_for_fid.append(pred_image)
            gt_images_for_fid.append(gt_image)

        if (idx + 1) % 10 == 0 or idx == 0:
            lpips_str = f"{metrics.get('lpips'):.4f}" if metrics.get('lpips') else 'N/A'
            ssim_str = f"{metrics.get('ssim'):.4f}" if metrics.get('ssim') else 'N/A'
            sen_acc_str = f"{current_result['sen_acc']:.4f}"
            ned_str = f"{current_result['ned']:.4f}"

            print(f" [{idx+1}/{len(df)}] 图片: {image_prefix[:10]}... | "
                f"语言: {language_code} | "
                f"OCR Pred: {len(ocr_texts)} 行 | GT: {len(ground_truth_texts)} 行 | "
                f"Sen.ACC: {sen_acc_str} | NED: {ned_str} | "
                f"LPIPS: {lpips_str} | SSIM: {ssim_str}")

    # 3. 计算最终指标
    print(f"\n{'='*80}")
    print(f"📈 评估结果汇总")
    print(f"{'='*80}")
    
    # 初始化结果字典
    results = {
        'total_lines_all_languages': 0,
        'sen_acc_all': None,
        'ned_all': None,
        'lpips_mean': None,
        'ssim_mean': None,
        'fid': None,
        'num_images': len(lpips_list)
    }
    
    # ===== OCR 指标 - 全体 =====
    all_sen_acc = []
    all_ned = []
    
    print(f"\n📝 OCR 指标 - 按语言统计:")
    print(f"{'='*80}")
    print(f"{'语言':<10} | {'总行数':<10} | {'Sen.ACC':<12} | {'1-NED':<12}")
    print("-" * 80)
    
    for lang_code in sorted(ocr_metrics_by_language.keys()):
        sen_acc_scores = ocr_metrics_by_language[lang_code]['sen_acc']
        ned_scores = ocr_metrics_by_language[lang_code]['ned']
        total_lines = total_lines_by_language[lang_code]
        
        if sen_acc_scores:
            sen_acc = np.mean(sen_acc_scores)
            ned = np.mean(ned_scores)
            
            print(f"{lang_code:<10} | {total_lines:<10} | {sen_acc:<12.4f} | {ned:<12.4f}")
            
            all_sen_acc.extend(sen_acc_scores)
            all_ned.extend(ned_scores)
            
            results[f'{lang_code}_sen_acc'] = sen_acc
            results[f'{lang_code}_ned'] = ned
            results[f'{lang_code}_total_lines'] = total_lines
    
    # 全体指标
    if all_sen_acc:
        sen_acc_all = np.mean(all_sen_acc)
        ned_all = np.mean(all_ned)
        total_lines_all = len(all_sen_acc)
        
        results['sen_acc_all'] = sen_acc_all
        results['ned_all'] = ned_all
        results['total_lines_all_languages'] = total_lines_all
        
        print("-" * 80)
        print(f"{'ALL':<10} | {total_lines_all:<10} | {sen_acc_all:<12.4f} | {ned_all:<12.4f}")
        print(f"{'='*80}")
    else:
        print("\n❌ 没有有效的 OCR 数据用于评估")
    
    # ===== 图像质量指标 =====
    if lpips_list:
        avg_lpips = np.mean(lpips_list)
        avg_ssim = np.mean(ssim_list)
        results['lpips_mean'] = avg_lpips
        results['ssim_mean'] = avg_ssim
        
        print(f"\n🖼️  图像质量指标 (基于 {len(lpips_list)} 张图片):")
        print(f"{'='*80}")
        print(f"   LPIPS (mean): {avg_lpips:.4f}  (越低越好, 范围 0-1)")
        print(f"   SSIM (mean):  {avg_ssim:.4f}  (越高越好, 范围 0-1)")
        
        # 计算 FID
        if len(pred_images_for_fid) >= 2:
            print(f"\n🔄 正在计算 FID (需要较长时间)...")
            # 创建临时文件夹
            temp_dir = tempfile.mkdtemp()
            pred_folder = os.path.join(temp_dir, 'pred')
            gt_folder = os.path.join(temp_dir, 'gt')
            
            # 保存图片到临时文件夹
            save_images_to_folder(pred_images_for_fid, pred_folder)
            save_images_to_folder(gt_images_for_fid, gt_folder)
            
            # 计算 FID
            fid_score = calculate_fid_from_folders(pred_folder, gt_folder)
            if fid_score is not None:
                results['fid'] = fid_score
                print(f"   FID: {fid_score:.4f}  (越低越好)")
        else:
            print(f"   FID: 无法计算 (需要至少 2 张图片，当前只有 {len(pred_images_for_fid)} 张)")
    else:
        print("\n⚠️ 未计算图像质量指标")
    
    print(f"{'='*80}\n")
    
    # 4. 保存所有评估结果到 CSV
    results_df = pd.DataFrame([results])
    results_df.to_csv(output_csv, index=False)
    print(f"✅ 全局评估结果已保存到 {output_csv}")
    
    # 打印 CSV 内容预览
    print(f"\n📄 全局结果预览:")
    print(results_df.to_string(index=False))
    
    # 5. 保存单个图片的评估结果
    evaluation_df = pd.DataFrame(evaluation_results_list)
    evaluation_per_image_csv = output_csv.replace('.csv', '_per_image.csv')
    evaluation_df.to_csv(evaluation_per_image_csv, index=False)
    print(f"\n✅ 逐图片评估结果已保存到 {evaluation_per_image_csv}")
    
    # 6. 进行结果筛选
    print(f"\n{'='*80}")
    print(f"🔎 开始进行数据筛选...")
    print(f"{'='*80}")
    
    # 将原始 CSV 和评估结果合并
    df_with_metrics = df.copy()
    
    # 添加评估指标列
    for col in evaluation_df.columns:
        if col != 'image_name':
            df_with_metrics[col] = df_with_metrics['image_name'].map(
                pd.Series(evaluation_df[col].values, index=evaluation_df['image_name']).to_dict()
            )
    
    # 应用筛选
    filtered_df = filter_results(
        df_with_metrics,
        sen_acc_threshold=sen_acc_threshold,
        ned_threshold=ned_threshold,
        lpips_threshold=lpips_threshold
    )
    
    # 7. 保存筛选后的原始数据（保持原始 CSV 格式）
    if len(filtered_df) > 0:
        # 只保留原始列
        filtered_df_original = filtered_df[original_columns].copy()
        filtered_df_original.to_csv(output_filtered_csv, index=False)
        print(f"✅ 筛选后数据已保存到 {output_filtered_csv}")
        print(f"   保存了 {len(filtered_df_original)} 条记录\n")
        
        # 也保存包含评估指标的版本
        filtered_with_metrics_csv = output_filtered_csv.replace('.csv', '_with_metrics.csv')
        filtered_df.to_csv(filtered_with_metrics_csv, index=False)
        print(f"✅ 筛选后数据（含评估指标）已保存到 {filtered_with_metrics_csv}\n")
        
        # 打印筛选后的统计信息
        print(f"\n📊 筛选后数据统计:")
        print(f"{'='*80}")
        if 'sen_acc' in filtered_df.columns:
            print(f"   Sen.ACC - 均值: {filtered_df['sen_acc'].mean():.4f}, "
                  f"最小: {filtered_df['sen_acc'].min():.4f}, "
                  f"最大: {filtered_df['sen_acc'].max():.4f}")
        if 'ned' in filtered_df.columns:
            print(f"   NED - 均值: {filtered_df['ned'].mean():.4f}, "
                  f"最小: {filtered_df['ned'].min():.4f}, "
                  f"最大: {filtered_df['ned'].max():.4f}")
        if 'lpips' in filtered_df.columns:
            lpips_valid = filtered_df['lpips'].dropna()
            if len(lpips_valid) > 0:
                print(f"   LPIPS - 均值: {lpips_valid.mean():.4f}, "
                      f"最小: {lpips_valid.min():.4f}, "
                      f"最大: {lpips_valid.max():.4f}")
        if 'language' in filtered_df.columns:
            print(f"   按语言分布:\n{filtered_df['language'].value_counts()}")
        print(f"{'='*80}\n")
    else:
        print("⚠️ 没有数据满足筛选条件！")
    
    return {
        'results': results,
        'evaluation_per_image': evaluation_df,
        'filtered_data': filtered_df,
        'original_count': len(df),
        'filtered_count': len(filtered_df)
    }

if __name__ == "__main__":
    # ===== 初始化多语言 OCR readers =====
    print("🚀 初始化多语言 OCR...\n")
    init_ocr_readers(['ar', 'ja', 'hi', 'ko', 'bn'])
    
    # ===== 方式 1: 从 CSV 评估 =====
    print("\n" + "="*80)
    print("方式 1: 从 CSV 文件评估")
    print("="*80)



    # ids
    # csv_file = "/path/to/data/ckpt/spag_dit/exps/txtid_t2i/qwen_image_txt_ids_mlt19_all_lan_debug_1030/checkpoint_0037999/vis_test_qwen_image_mlt19_all_lan_text_ids_0.csv"
    # ft
    # csv_file = "/path/to/data/ckpt/spag_dit/exps/txtid_t2i/qwen_image_orig_ft_mlt19_all_lang/checkpoint_0037999/vis_test_qwen_image_mlt19_all_lan_orig_ft_0.csv"
    # orig
    # csv_file = "/path/to/data/ckpt/spag_dit/exps/txtid_t2i/qwen_image_orig_ft_mlt19_all_lang/orig/vis_test_qwen_image_mlt19_all_lan_orig_0.csv"

    # csv_file = "/path/to/data/ckpt/spag_dit/exps/txtid_t2i/qwen_image_txt_ids_mlt19_arabic1104_bucket_pos_loss/vis_test_qwen_image_mlt19_arabic_200_trainset_w_id_0.csv"
    
    # arabic_200_w_id_checkpoint_0004999_0 on arabic test bench
    # csv_file = "/path/to/data/ckpt/spag_dit/exps/txtid_t2i/qwen_image_txt_idsV2_mlt19_arabic1104_bucket/vis_test_qwen_image_mlt19_arabic_200_w_idv2_trainset_checkpoint_0011999_0.csv"

    # csv_file = "/path/to/data/ckpt/spag_dit/exps/txtid_t2i/qwen_image_txt_idsV3_mlt19_korean1104_bucket_local/vis_test_qwen_image_mlt19_korean_200_w_idv3_trainset_checkpoint_0023999_0.csv"
    # csv_file = "/path/to/data/ckpt/spag_dit/exps/txtid_t2i/qwen_image_txt_idsV2_mlt19_korean1104_bucket/vis_test_qwen_image_mlt19_korean_200_w_idv3_trainset_checkpoint_0023999_0.csv"
    # csv_file = "/path/to/data/ckpt/spag_dit/exps/txtid_t2i/qwen_image_txt_idsV3_mlt19_korean1104_bucket_local/vis_test_qwen_image_mlt19_korean_200_w_idv3_checkpoint_0023999_0.csv"
    # csv_file = "/path/to/data/ckpt/spag_dit/exps/txtid_t2i/qwen_image_txt_idsV3_mlt19_korean1104_bucket_local/vis_test_qwen_image_mlt19_korean_200_wo_idv3_checkpoint_0023999_0.csv"
    root = "/path/to/data/ckpt/spag_dit/exps/txtid_t2i/"

    type = "orig_all_lan"


    # orig-1107 later
    # csv_file = "qwen_image_txt_idsV3_mlt19_korean1104_1107_bucket/orig/vis_test_qwen_image_mlt19_korean_0"
    # csv_file = "qwen_image_txt_idsV3_mlt19_all_lan_bucket_local/orig/vis_test_qwen_image_mlt19_korean_0"


    # orig_ft
    # csv_file = "qwen_image_orig_ft_mlt19_korean_bucket_filter1111data/vis_test_qwen_image_mlt19_all_lan_orig_ft_checkpoint_0023999_0"
    # csv_file = "qwen_image_orig_ft_mlt19_all_lang_bucket_filter1111data/vis_test_qwen_image_mlt19_all_lan_orig_ft_checkpoint_0099999_0"

    # negv1
    # csv_file = "qwen_image_txt_idsV3_mlt19_korean1104_bucket_local/vis_test_qwen_image_mlt19_korean_neg_prptv1_w_idv3_checkpoint_0023999_0"
    # negv2
    # csv_file = "qwen_image_txt_idsV3_mlt19_korean1104_bucket_local/vis_test_qwen_image_mlt19_korean_neg_prptv2_w_idv3_checkpoint_0023999_0"
    
    csv_file = "qwen_image_txt_idsV3_mlt19_all_lan_bucket_local/vis_test_qwen_image_mlt19_all_lan_neg_prptv2_w_idv3_checkpoint_0066999_0"

    # csv_file = "qwen_image_txt_idsV3_mlt19_korean1104_1107_bucket/orig/vis_test_qwen_image_mlt19_korean_0"

    # csv_file = "qwen_image_txt_idsV3_mlt19_korean1104_bucket_local/vis_test_qwen_image_mlt19_korean_200_w_idv3_checkpoint_0023999_0"
    
    
    
    
    
    
    
    # csv_file = root + csv_file + ".csv"

    type = "anytext2_pre"
    csv_file = "/workspace/py/AnyText2/all_languages_full_img_txt_ids_merge1104_test_filtered_2/vis_0.csv"


    output_file = type+"evaluation_results_csv.csv"
    output_filtered_file = type+"evaluation_results_filtered.csv"
    
    # 定义筛选阈值
    # 定义筛选阈值
    SEN_ACC_THRESHOLD = 0      # 句子精确度阈值
    NED_THRESHOLD = 0.2          # 归一化编辑距离阈值
    LPIPS_THRESHOLD = 1        # LPIPS 阈值 (越低越好)
    
    try:
        results = main(
            csv_file, 
            output_csv=output_file,
            output_filtered_csv=output_filtered_file,
            sen_acc_threshold=SEN_ACC_THRESHOLD,
            ned_threshold=NED_THRESHOLD,
            lpips_threshold=LPIPS_THRESHOLD
        )
        
        print("\n" + "="*80)
        print("✅ 评估完成！")
        print("="*80)
        print(f"📁 输出文件:")
        print(f"  • 全局评估结果: {output_file}")
        print(f"  • 逐图片评估结果: {output_file.replace('.csv', '_per_image.csv')}")
        print(f"  • 筛选后原始数据: {output_filtered_file}")
        print(f"  • 筛选后完整数据: {output_filtered_file.replace('.csv', '_with_metrics.csv')}")
        print("="*80)
        
    except Exception as e:
        print(f"❌ CSV 评估失败: {e}")
        import traceback
        traceback.print_exc()


