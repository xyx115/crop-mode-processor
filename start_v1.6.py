
"""
Crop Mode Image Processor
=========================

本工具用于批量处理本地图像文件，核心功能为：
- 将图像按比例缩放至目标尺寸
- 从图像中心进行裁剪，确保输出尺寸一致
- 支持格式转换（如统一为 WebP）
- 支持压缩质量控制与可选无损压缩
- 自动跳过已处理文件（通过 MD5 校验）

适用于头像生成、缩略图标准化、图像压缩优化等场景。
当前版本仅实现“裁剪模式”，不包含填充或原始缩放逻辑。
"""

import os
import argparse
import logging
import hashlib
from PIL import Image

# =========================
# 🔧 默认配置（集中管理）
# =========================

DEFAULT_INPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'source')
# 输入目录：待处理图像文件所在路径

DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
# 输出目录：处理后的图像将保存至此路径

DEFAULT_WIDTH = 300
DEFAULT_HEIGHT = 300
# 输出图像尺寸（单位：像素），用于裁剪目标尺寸

DEFAULT_FORMAT = 'webp'
# 输出格式：
# - 'original'：保持原始格式（仅限 JPG、PNG、WEBP）
# - 'webp'：统一转换为 WebP 格式

DEFAULT_QUALITY = 100
# 压缩质量（范围 0–100）：
# - 对 JPG/WEBP 有效，数值越高质量越好但文件越大
# - 对 PNG 映射为 compress_level（0 表示无压缩）

DEFAULT_LOSSLESS = False
# 是否启用无损压缩（仅对 WebP/PNG 有效）

SUPPORTED_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
# 支持的图像扩展名（不包含 GIF，避免动图处理逻辑）

# =========================
# 📋 日志配置
# =========================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("image_process_log.txt", encoding='utf-8'),
        logging.StreamHandler()
    ]
)

# =========================
# 🔧 核心处理函数
# =========================

def compute_file_md5(file_path: str) -> str:
    """计算文件的 MD5 值，用于完整性校验与跳过重复处理"""
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def resize_and_center_crop(image: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    """
    将图像按比例缩放后，从中心裁剪为指定尺寸。
    保证输出图像尺寸一致，适用于头像、缩略图等场景。
    """
    target_width, target_height = target_size
    img_ratio = image.width / image.height
    target_ratio = target_width / target_height

    if img_ratio > target_ratio:
        new_height = target_height
        new_width = int(image.width * (target_height / image.height))
    else:
        new_width = target_width
        new_height = int(image.height * (target_width / image.width))

    image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

    left = (new_width - target_width) / 2
    top = (new_height - target_height) / 2
    right = left + target_width
    bottom = top + target_height

    return image.crop((left, top, right, bottom))


def process_single_image(
    input_path: str,
    output_dir: str,
    target_size: tuple[int, int],
    output_format: str,
    quality: int,
    use_lossless: bool
) -> bool:
    """
    处理单张图像：
    - 打开图像
    - 转换模式（如 RGBA → RGB）
    - 缩放 + 居中裁剪
    - 按指定格式保存
    - 支持跳过已处理文件（通过 MD5 校验）
    """
    try:
        image = Image.open(input_path)

        if image.mode not in ('RGB', 'L'):
            image = image.convert('RGB')

        processed_image = resize_and_center_crop(image, target_size)

        original_ext = os.path.splitext(input_path)[1].lower()
        ext = original_ext if output_format == 'original' and original_ext in SUPPORTED_EXTENSIONS else '.webp'

        base_name = os.path.splitext(os.path.basename(input_path))[0]
        output_name = f"{base_name}_{target_size[0]}x{target_size[1]}{ext}"
        output_path = os.path.realpath(os.path.join(output_dir, output_name))

        if os.path.exists(output_path) and compute_file_md5(input_path) == compute_file_md5(output_path):
            logging.info(f"Skipped (already processed): {input_path}")
            return True

        save_params = {}
        if ext in ('.jpg', '.jpeg'):
            save_params['quality'] = quality
        elif ext == '.png':
            save_params['compress_level'] = 0 if quality == 100 else (100 - quality) // 10
        elif ext == '.webp':
            save_params['quality'] = quality
            save_params['lossless'] = use_lossless
            save_params['method'] = 6 if quality == 100 else 4

        try:
            processed_image.save(output_path, **save_params)
        except Exception as save_err:
            logging.error(f"Failed to save {output_path}: {save_err}")
            return False

        original_size = os.path.getsize(input_path)
        new_size = os.path.getsize(output_path)
        if quality < 100 and new_size >= original_size:
            logging.warning(f"Compression ineffective: {input_path}")

        logging.info(f"Processed: {input_path} → {output_path}")
        return True

    except Exception as e:
        logging.error(f"Error processing {input_path}: {e}")
        return False


def batch_process_images(args: argparse.Namespace) -> None:
    """批量处理图像入口函数，遍历输入目录并调用处理逻辑"""
    input_dir = os.path.realpath(args.input_dir)
    output_dir = os.path.realpath(args.output_dir)
    target_size = (args.width, args.height)

    if not os.path.isdir(input_dir):
        logging.error(f"Input directory does not exist: {input_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    success_count = 0
    for filename in os.listdir(input_dir):
        input_path = os.path.join(input_dir, filename)
        if os.path.isfile(input_path) and filename.lower().endswith(SUPPORTED_EXTENSIONS):
            if process_single_image(
                input_path,
                output_dir,
                target_size,
                args.format,
                args.quality,
                args.lossless
            ):
                success_count += 1

    logging.info(f"Total images processed successfully: {success_count}")


def parse_arguments() -> argparse.Namespace:
    """命令行参数解析，支持自定义输入输出路径、尺寸、格式、质量等"""
    parser = argparse.ArgumentParser(description="Crop Mode Image Processor")

    parser.add_argument('--input_dir', default=DEFAULT_INPUT_DIR,
                        help=f'Input directory (default: {DEFAULT_INPUT_DIR})')
    parser.add_argument('--output_dir', default=DEFAULT_OUTPUT_DIR,
                        help=f'Output directory (default: {DEFAULT_OUTPUT_DIR})')
    parser.add_argument('--width', type=int, default=DEFAULT_WIDTH,
                        help=f'Output image width (default: {DEFAULT_WIDTH})')
    parser.add_argument('--height', type=int, default=DEFAULT_HEIGHT,
                        help=f'Output image height (default: {DEFAULT_HEIGHT})')
    parser.add_argument('--format', default=DEFAULT_FORMAT, choices=['original', 'webp'],
                        help=f'Output format: original or webp (default: {DEFAULT_FORMAT})')
    parser.add_argument('--quality', type=int, default=DEFAULT_QUALITY,
                        help=f'Compression quality (0–100, default: {DEFAULT_QUALITY})')
    parser.add_argument('--lossless', action='store_true',
                        help=f'Enable lossless compression for WebP/PNG (default: {DEFAULT_LOSSLESS})')

    return parser.parse_args()


def main():
    """主函数入口"""
    args = parse_arguments()
    batch_process_images(args)


if __name__ == "__main__":
    main()
