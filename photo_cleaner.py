#!/usr/bin/env python3
"""
AI 智能重复照片清理工具
使用感知哈希 (pHash) 和余弦相似度检测重复或相似图片
"""

import os
import sys
import argparse
import shutil
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Tuple, Set
import hashlib

from PIL import Image
import imagehash
import numpy as np
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity


class PhotoCleaner:
    """AI 智能照片清理器"""
    
    SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
    VERSION = "1.1.0"  # 版本号
    
    def __init__(self, threshold: float = 0.9, threads: int = 4):
        """
        初始化照片清理器
        
        Args:
            threshold: 相似度阈值 (0.0-1.0)，默认 0.9
            threads: 并行处理线程数
        """
        self.threshold = threshold
        self.threads = threads
        self.image_data: Dict[str, dict] = {}
        
    def scan_directory(self, path: str, recursive: bool = True) -> List[str]:
        """
        扫描目录中的图片文件
        
        Args:
            path: 目录路径
            recursive: 是否递归扫描子目录
            
        Returns:
            图片文件路径列表
        """
        image_files = []
        base_path = Path(path)
        
        if not base_path.exists():
            print(f"❌ 错误: 路径不存在 - {path}")
            return []
            
        pattern = "**/*" if recursive else "*"
        
        for file_path in base_path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_FORMATS:
                image_files.append(str(file_path))
                
        print(f"📁 找到 {len(image_files)} 个图片文件")
        return image_files
    
    def compute_hash(self, image_path: str) -> Tuple[imagehash.ImageHash, np.ndarray]:
        """
        计算图片的感知哈希和特征向量
        
        Args:
            image_path: 图片路径
            
        Returns:
            (phash, feature_vector) 元组
        """
        try:
            with Image.open(image_path) as img:
                # 转换为 RGB
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # 计算感知哈希
                phash = imagehash.phash(img)
                
                # 生成特征向量（缩放到统一尺寸后展平）
                img_resized = img.resize((64, 64))
                feature_vector = np.array(img_resized).flatten()
                
                # 归一化
                feature_vector = feature_vector / 255.0
                
                return phash, feature_vector
                
        except Exception as e:
            print(f"⚠️  处理图片失败 {image_path}: {e}")
            return None, None
    
    def analyze_images(self, image_paths: List[str]) -> Dict[str, dict]:
        """
        分析所有图片，计算哈希和特征
        
        Args:
            image_paths: 图片路径列表
            
        Returns:
            图片数据字典
        """
        print(f"🔍 正在分析 {len(image_paths)} 张图片...")
        
        results = {}
        with ThreadPoolExecutor(max_workers=self.threads) as executor:
            future_to_path = {
                executor.submit(self.compute_hash, path): path 
                for path in image_paths
            }
            
            for future in tqdm(as_completed(future_to_path), total=len(image_paths), desc="分析进度"):
                path = future_to_path[future]
                try:
                    phash, features = future.result()
                    if phash is not None:
                        results[path] = {
                            'phash': phash,
                            'features': features,
                            'size': os.path.getsize(path)
                        }
                except Exception as e:
                    print(f"⚠️  分析失败 {path}: {e}")
                    
        self.image_data = results
        print(f"✅ 成功分析 {len(results)} 张图片")
        return results
    
    def find_duplicates(self) -> List[List[str]]:
        """
        查找重复或相似的图片组
        
        Returns:
            相似图片组列表，每组是一个图片路径列表
        """
        if not self.image_data:
            print("❌ 没有可分析的图片数据")
            return []
        
        print("🔍 正在查找重复图片...")
        
        # 第一步：使用 pHash 分组（完全相同的图片）
        phash_groups: Dict[str, List[str]] = defaultdict(list)
        for path, data in self.image_data.items():
            phash_str = str(data['phash'])
            phash_groups[phash_str].append(path)
        
        # 第二步：在 pHash 相似组内使用余弦相似度进一步分组
        duplicate_groups = []
        
        for phash_str, paths in tqdm(phash_groups.items(), desc="聚类分析"):
            if len(paths) == 1:
                continue
                
            # 提取特征向量
            features = []
            valid_paths = []
            for path in paths:
                if path in self.image_data:
                    features.append(self.image_data[path]['features'])
                    valid_paths.append(path)
            
            if len(valid_paths) < 2:
                continue
                
            # 计算相似度矩阵
            feature_matrix = np.array(features)
            similarity_matrix = cosine_similarity(feature_matrix)
            
            # 使用简单聚类：相似度超过阈值归为一组
            visited = set()
            for i in range(len(valid_paths)):
                if i in visited:
                    continue
                    
                group = [valid_paths[i]]
                visited.add(i)
                
                for j in range(i + 1, len(valid_paths)):
                    if j in visited:
                        continue
                    if similarity_matrix[i][j] >= self.threshold:
                        group.append(valid_paths[j])
                        visited.add(j)
                
                if len(group) > 1:
                    duplicate_groups.append(group)
        
        print(f"🎯 找到 {len(duplicate_groups)} 组重复/相似图片")
        return duplicate_groups
    
    def preview_duplicates(self, groups: List[List[str]]):
        """
        预览重复图片组
        
        Args:
            groups: 相似图片组列表
        """
        if not groups:
            print("✨ 未发现重复或相似的图片")
            return
            
        print(f"\n{'='*60}")
        print(f"📊 发现 {len(groups)} 组重复/相似图片")
        print(f"{'='*60}\n")
        
        for i, group in enumerate(groups, 1):
            print(f"\n📌 第 {i} 组 ({len(group)} 张图片):")
            print("-" * 40)
            
            # 按文件大小排序，最大的可能是质量最好的
            sorted_group = sorted(
                group, 
                key=lambda x: self.image_data.get(x, {}).get('size', 0), 
                reverse=True
            )
            
            for j, path in enumerate(sorted_group, 1):
                size_mb = self.image_data.get(path, {}).get('size', 0) / (1024 * 1024)
                marker = "👑 推荐保留" if j == 1 else f"  可考虑删除"
                print(f"  {j}. {path}")
                print(f"     大小: {size_mb:.2f} MB {marker}")
    
    def process_duplicates(self, groups: List[List[str]], action: str, output_dir: str = None):
        """
        处理重复图片
        
        Args:
            groups: 相似图片组列表
            action: 操作类型 ('delete', 'move', 'preview')
            output_dir: 移动操作的目标目录
        """
        if action == 'preview':
            self.preview_duplicates(groups)
            return
            
        if not groups:
            print("✨ 没有需要处理的重复图片")
            return
        
        total_duplicates = sum(len(g) - 1 for g in groups)
        print(f"\n⚡ 将处理 {len(groups)} 组，共 {total_duplicates} 张重复图片")
        
        if action == 'delete':
            confirm = input(f"\n⚠️  确认删除 {total_duplicates} 张图片? 此操作不可恢复! [y/N]: ")
            if confirm.lower() != 'y':
                print("❌ 操作已取消")
                return
        
        processed = 0
        for group in groups:
            # 按文件大小排序，保留最大的
            sorted_group = sorted(
                group, 
                key=lambda x: self.image_data.get(x, {}).get('size', 0), 
                reverse=True
            )
            
            keep = sorted_group[0]  # 保留最大的
            duplicates = sorted_group[1:]  # 处理其余的
            
            for dup_path in duplicates:
                try:
                    if action == 'delete':
                        os.remove(dup_path)
                        print(f"🗑️  已删除: {dup_path}")
                    elif action == 'move':
                        if not output_dir:
                            print("❌ 移动操作需要指定输出目录")
                            return
                            
                        os.makedirs(output_dir, exist_ok=True)
                        filename = os.path.basename(dup_path)
                        dest = os.path.join(output_dir, filename)
                        
                        # 处理重名
                        counter = 1
                        while os.path.exists(dest):
                            name, ext = os.path.splitext(filename)
                            dest = os.path.join(output_dir, f"{name}_{counter}{ext}")
                            counter += 1
                            
                        shutil.move(dup_path, dest)
                        print(f"📦 已移动: {dup_path} -> {dest}")
                        
                    processed += 1
                except Exception as e:
                    print(f"❌ 处理失败 {dup_path}: {e}")
        
        print(f"\n✅ 完成! 共处理 {processed} 张图片")
        print(f"👑 保留了 {len(groups)} 张最佳质量图片")


def main():
    parser = argparse.ArgumentParser(
        description='AI 智能重复照片清理工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 预览模式
  python photo_cleaner.py ~/Pictures --action preview
  
  # 移动重复图片
  python photo_cleaner.py ~/Pictures --action move --output ~/Duplicates
  
  # 删除重复图片（谨慎使用）
  python photo_cleaner.py ~/Pictures --action delete --threshold 0.95
        """
    )
    
    parser.add_argument('path', help='要扫描的图片目录路径')
    parser.add_argument('--threshold', type=float, default=0.9,
                       help='相似度阈值 (0.0-1.0)，默认 0.9')
    parser.add_argument('--action', choices=['delete', 'move', 'preview'], 
                       default='preview',
                       help='对重复图片的操作：delete(删除), move(移动), preview(仅预览)')
    parser.add_argument('--output', '-o', help='移动重复图片的目标目录')
    parser.add_argument('--recursive', '-r', action='store_true', default=True,
                       help='递归扫描子目录 (默认开启)')
    parser.add_argument('--threads', '-t', type=int, default=4,
                       help='并行处理线程数，默认 4')
    
    args = parser.parse_args()
    
    # 验证参数
    if args.action == 'move' and not args.output:
        parser.error("--action move 需要指定 --output 目录")
    
    if args.threshold < 0 or args.threshold > 1:
        parser.error("--threshold 必须在 0.0 到 1.0 之间")
    
    # 初始化清理器
    cleaner = PhotoCleaner(threshold=args.threshold, threads=args.threads)
    
    # 扫描目录
    print(f"🚀 启动 AI 智能照片清理工具 v{PhotoCleaner.VERSION}")
    print(f"📂 扫描目录: {args.path}")
    print(f"🔧 相似度阈值: {args.threshold}")
    print(f"⚙️  线程数: {args.threads}\n")
    
    image_files = cleaner.scan_directory(args.path, args.recursive)
    
    if not image_files:
        print("❌ 未找到图片文件")
        sys.exit(1)
    
    # 分析图片
    cleaner.analyze_images(image_files)
    
    # 查找重复
    duplicate_groups = cleaner.find_duplicates()
    
    # 处理重复
    cleaner.process_duplicates(duplicate_groups, args.action, args.output)
    
    print("\n✨ 任务完成!")


if __name__ == '__main__':
    main()
