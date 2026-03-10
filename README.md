# AI 智能重复照片清理工具

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

一个基于 AI 技术的智能重复照片检测和清理工具，使用感知哈希 (pHash) 和余弦相似度算法，帮助您快速找出并清理重复或相似的图片。

## ✨ 主要功能

- 🔍 **智能检测**：使用感知哈希 (pHash) 快速识别完全相同的图片
- 🧠 **AI 相似度**：基于余弦相似度检测视觉上相似的图片
- 📁 **批量扫描**：支持递归扫描整个目录
- 🖼️ **多格式支持**：支持 JPG, JPEG, PNG, GIF, BMP, WebP 格式
- 👁️ **可视化预览**：交互式预览相似图片组
- 🗂️ **安全处理**：支持选择性删除或移动到指定目录
- ⚡ **高性能**：多线程处理，快速完成大量图片分析

## 🚀 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 基本使用

```bash
# 扫描目录并检测重复图片
python photo_cleaner.py /path/to/your/photos

# 设置相似度阈值（默认 0.9）
python photo_cleaner.py /path/to/photos --threshold 0.85

# 自动移动重复图片到指定目录
python photo_cleaner.py /path/to/photos --action move --output ./duplicates
```

## 📖 详细用法

```
usage: photo_cleaner.py [-h] [--threshold THRESHOLD] [--action {delete,move,preview}]
                        [--output OUTPUT] [--recursive] [--threads THREADS]
                        path

AI 智能重复照片清理工具

positional arguments:
  path                  要扫描的图片目录路径

optional arguments:
  -h, --help            显示帮助信息
  --threshold THRESHOLD
                        相似度阈值 (0.0-1.0)，默认 0.9
  --action {delete,move,preview}
                        对重复图片的操作：delete(删除), move(移动), preview(仅预览)
  --output OUTPUT       移动重复图片的目标目录
  --recursive, -r       递归扫描子目录
  --threads THREADS     并行处理线程数，默认 4
```

## 🛠️ 技术栈

- **Python 3.8+** - 核心编程语言
- **Pillow** - 图像处理库
- **imagehash** - 感知哈希算法实现
- **scikit-learn** - 余弦相似度计算
- **numpy** - 数值计算
- **tqdm** - 进度条显示

## 🔧 工作原理

1. **感知哈希 (pHash)**：计算图片的感知哈希值，识别完全相同的图片
2. **特征提取**：将图片转换为特征向量
3. **相似度计算**：使用余弦相似度比较图片特征
4. **聚类分组**：将相似图片分组，方便批量处理

## 📋 示例

```bash
# 预览模式 - 仅查看重复图片，不做任何操作
python photo_cleaner.py ~/Pictures --action preview

# 移动模式 - 将重复图片移动到单独目录
python photo_cleaner.py ~/Pictures --action move --output ~/Duplicates --recursive

# 严格模式 - 提高相似度阈值，只找出几乎相同的图片
python photo_cleaner.py ~/Pictures --threshold 0.95 --action delete
```

## ⚠️ 注意事项

- 建议在首次使用时先使用 `--action preview` 模式查看结果
- 删除操作不可恢复，请确保已备份重要图片
- 程序会自动保留每组相似图片中质量最高的一张

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📝 更新日志

### v1.0.0 (2025-03-10)
- ✨ 初始版本发布
- 🔍 支持 pHash 和余弦相似度检测
- 🖼️ 支持多种图片格式
- 👁️ 交互式预览功能
