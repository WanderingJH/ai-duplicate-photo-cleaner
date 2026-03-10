#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI 智能重复照片清理工具
使用感知哈希 (pHash) 和余弦相似度检测重复或相似的图片
"""

import os
import sys
import argparse
import shutil
from pathlib import Path
from collections import defaultdict
from typing import List, Tuple, Dict, Set
import hashlib

from PIL import Image
import imagehash
import numpy as np
from tqdm import tqdm


class PhotoCleaner:
    """AI 智能照片清理器"""
    
    SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
    
    def __init__(self, threshold: float = 0.9, threads: int = 4):
        """
        初始化清理器
        
        Args:
            threshold: 相似度阈值 (0.0-1.0)
            threads: 并行线程数
        """
        self.threshold = threshold
        self.threads = threads
        self.image_hashes: Dict[str, str] = {}  # path -> phash
        self.image_features: Dict[str, np.ndarray] = {}  # path -> feature vector
        
    def is_supported_image(self, filepath: str) -> bool:
        """检查文件是否为支持的图片格式"""
        ext = Path(filepath).suffix.lower()
        return ext in self.SUPPORTED_FORMATS
    
    def calculate_phash(self, image_path: str) -> str:
        """计算图片的感知哈希值"""
        try:
            with Image.open(image_path) as img:
                # 转换为 RGB 模式（处理各种格式）
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                # 计算 pHash
                phash = str(imagehash.phash(img))
                return phash
        except Exception as e:
            print(f"警告: 无法处理图片 {image_path}: {e}")
            return None
    
    def extract_features(self, image_path: str) -> np.ndarray:
        """
        提取图片特征向量
        使用缩略图的像素值作为特征
        """
        try:
            with Image.open(image_path) as img:
                # 转换为 RGB
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                # 创建缩略图作为特征 (32x32 = 1024 维特征)
                thumb = img.resize((32, 32), Image.Resampling.LANCZOS)
                # 转换为灰度并归一化
                gray = thumb.convert('L')
                features = np.array(gray).flatten()
                # 归一化
                features = features / 255.0
                return features
        except Exception as e:
            print(f"警告: 无法提取特征 {image_path}: {e}")
            return None
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算两个向量的余弦相似度"""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot_product / (norm1 * norm2)
    
    def hamming_distance(self, hash1: str, hash2: str) -> int:
        """计算两个哈希值的汉明距离"""
        return sum(c1 != c2 for c1, c2 in zip(hash1, hash2))
    
    def scan_directory(self, directory: str, recursive: bool = True) -> List[str]:
        """
        扫描目录中的所有图片文件
        
        Returns:
            图片文件路径列表
        """
        image_files = []
        directory = Path(directory)
        
        if recursive:
            pattern = "**/*"
        else:
            pattern = "*"
        
        for filepath in directory.glob(pattern):
            if filepath.is_file() and self.is_supported_image(str(filepath)):
                image_files.append(str(filepath))
        
        return image_files
    
    def analyze_images(self, image_files: List[str]) -> None:
        """分析所有图片，计算哈希和特征"""
        print(f"🔍 正在分析 {len(image_files)} 张图片...")
        
        for img_path in tqdm(image_files, desc="处理图片"):
            # 计算 pHash
            phash = self.calculate_phash(img_path)
            if phash:
                self.image_hashes[img_path] = phash
            
            # 提取特征向量
            features = self.extract_features(img_path)
            if features is not None:
                self.image_features[img_path] = features
    
    def find_duplicates(self) -> List[List[str]]:
        """
        查找重复/相似的图片组
        
        Returns:
            相似图片组列表，每组包含相似图片的路径
        """
        print("🧠 正在检测相似图片...")
        
        duplicate_groups = []
        processed = set()
        
        # 首先通过 pHash 找出完全相同的图片
        hash_groups: Dict[str, List[str]] = defaultdict(list)
        for path, phash in self.image_hashes.items():
            hash_groups[phash].append(path)
        
        # 处理完全相同的图片
        for phash, paths in hash_groups.items():
            if len(paths) > 1:
                duplicate_groups.append(paths)
                processed.update(paths)
        
        # 然后通过余弦相似度找出相似的图片
        image_list = list(self.image_features.keys())
        
        for i, img1 in enumerate(tqdm(image_list, desc="相似度比对")):
            if img1 in processed:
                continue
            
            similar_group = [img1]
            features1 = self.image_features[img1]
            
            for img2 in image_list[i+1:]:
                if img2 in processed:
                    continue
                
                features2 = self.image_features[img2]
                similarity = self.cosine_similarity(features1, features2)
                
                if similarity >= self.threshold:
                    similar_group.append(img2)
            
            if len(similar_group) > 1:
                duplicate_groups.append(similar_group)
                processed.update(similar_group)
        
        return duplicate_groups
    
    def select_best_image(self, group: List[str]) -> str:
        """
        从一组相似图片中选择最佳的一张（分辨率最高）
        
        Returns:
            最佳图片的路径
        """
        best_path = group[0]
        best_size = 0
        
        for img_path in group:
            try:
                with Image.open(img_path) as img:
                    size = img.width * img.height
                    if size > best_size:
                        best_size = size
                        best_path = img_path
            except:
                pass
        
        return best_path
    
    def preview_duplicates(self, duplicate_groups: List[List[str]]) -> None:
        """预览重复图片组"""
        if not duplicate_groups:
            print("✅ 未发现重复或相似的图片！")
            return
        
        print(f"\n📊 发现 {len(duplicate_groups)} 组相似图片:\n")
        
        for i, group in enumerate(duplicate_groups, 1):
            best = self.select_best_image(group)
            print(f"【第 {i} 组 - 共 {len(group)} 张】")
            print(f"  ⭐ 推荐保留: {best}")
            
            for img_path in group:
                marker = "  ✅ " if img_path == best else "  ❌ "
                size_mb = os.path.getsize(img_path) / (1024 * 1024)
                print(f"{marker}{img_path} ({size_mb:.2f} MB)")
            print()
    
    def move_duplicates(self, duplicate_groups: List[List[str]], output_dir: str) -> None:
        """将重复图片移动到指定目录"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        moved_count = 0
        saved_space = 0
        
        for group in duplicate_groups:
            best = self.select_best_image(group)
            
            for img_path in group:
                if img_path != best:
                    src = Path(img_path)
                    dst = output_path / src.name
                    
                    # 处理重名
                    counter = 1
                    while dst.exists():
                        stem = src.stem
                        suffix = src.suffix
                        dst = output_path / f"{stem}_{counter}{suffix}"
                        counter += 1
                    
                    try:
                        file_size = os.path.getsize(img_path)
                        shutil.move(str(src), str(dst))
                        moved_count += 1
                        saved_space += file_size
                        print(f"📦 已移动: {img_path} -> {dst}")
                    except Exception as e:
                        print(f"❌ 移动失败 {img_path}: {e}")
        
        saved_mb = saved_space / (1024 * 1024)
        print(f"\n✅ 完成！移动了 {moved_count} 张图片，节省了 {saved_mb:.2f} MB 空间")
    
    def delete_duplicates(self, duplicate_groups: List[List[str]]) -> None:
        """删除重复图片（保留最佳的一张）"""
        deleted_count = 0
        saved_space = 0
        
        for group in duplicate_groups:
            best = self.select_best_image(group)
            
            for img_path in group:
                if img_path != best:
                    try:
                        file_size = os.path.getsize(img_path)
                        os.remove(img_path)
                        deleted_count += 1
                        saved_space += file_size
                        print(f"🗑️  已删除: {img_path}")
                    except Exception as e:
                        print(f"❌ 删除失败 {img_path}: {e}")
        
        saved_mb = saved_space / (1024 * 1024)
        print(f"\n✅ 完成！删除了 {deleted_count} 张图片，节省了 {saved_mb:.2f} MB 空间")
    
    def run(self, directory: str, action: str = "preview", output_dir: str = None, 
            recursive: bool = True) -> None:
        """
        运行清理流程
        
        Args:
            directory: 要扫描的目录
            action: 操作类型 (preview/move/delete)
            output_dir: 移动目标目录
            recursive: 是否递归扫描
        """
        # 扫描图片
        image_files = self.scan_directory(directory, recursive)
        
        if not image_files:
            print("❌ 未找到任何支持的图片文件")
            return
        
        print(f"📁 找到 {len(image_files)} 张图片")
        
        # 分析图片
        self.analyze_images(image_files)
        
        # 查找重复
        duplicate_groups = self.find_duplicates()
        
        # 执行操作
        if action == "preview":
            self.preview_duplicates(duplicate_groups)
        elif action == "move":
            if not output_dir:
                output_dir = "./duplicates"
            self.move_duplicates(duplicate_groups, output_dir)
        elif action == "delete":
            # 确认删除
            self.preview_duplicates(duplicate_groups)
            if duplicate_groups:
                confirm = input("\n⚠️  确认删除上述重复图片？(yes/no): ")
                if confirm.lower() == 'yes':
                    self.delete_duplicates(duplicate_groups)
                else:
                    print("❌ 已取消删除操作")


def main():
    parser = argparse.ArgumentParser(
        description='AI 智能重复照片清理工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python photo_cleaner.py ~/Pictures                    # 预览模式
  python photo_cleaner.py ~/Pictures --action move      # 移动重复图片
  python photo_cleaner.py ~/Pictures --action delete    # 删除重复图片
  python photo_cleaner.py ~/Pictures --threshold 0.85   # 设置相似度阈值
        """
    )
    
    parser.add_argument('path', help='要扫描的图片目录路径')
    parser.add_argument('--threshold', type=float, default=0.9,
                        help='相似度阈值 (0.0-1.0)，默认 0.9')
    parser.add_argument('--action', choices=['delete', 'move', 'preview'], 
                        default='preview',
                        help='对重复图片的操作：delete(删除), move(移动), preview(仅预览)')
    parser.add_argument('--output', help='移动重复图片的目标目录')
    parser.add_argument('--recursive', '-r', action='store_true', default=True,
                        help='递归扫描子目录')
    parser.add_argument('--threads', type=int, default=4,
                        help='并行处理线程数，默认 4')
    
    args = parser.parse_args()
    
    # 验证路径
    if not os.path.isdir(args.path):
        print(f"❌ 错误: 目录不存在 - {args.path}")
        sys.exit(1)
    
    # 创建清理器并运行
    cleaner = PhotoCleaner(threshold=args.threshold, threads=args.threads)
    
    try:
        cleaner.run(
            directory=args.path,
            action=args.action,
            output_dir=args.output,
            recursive=args.recursive
        )
    except KeyboardInterrupt:
        print("\n\n⚠️  操作已取消")
        sys.exit(0)


if __name__ == '__main__':
    main()
