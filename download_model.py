#!/usr/bin/env python3
"""
模型下载脚本
支持 HuggingFace 和 ModelScope（国内镜像）
"""
import os
import sys
from pathlib import Path

# 使用 ModelScope 国内镜像（推荐）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

def download_from_modelscope():
    """从 ModelScope 下载（国内推荐，速度快）"""
    print("使用 ModelScope 下载模型...")
    
    try:
        from modelscope import snapshot_download
    except ImportError:
        print("错误: 未安装 modelscope")
        print("安装命令: pip install modelscope")
        return False
    
    model_id = "qwen/Qwen2-VL-2B-Instruct"
    cache_dir = "./model_cache"
    
    print(f"模型: {model_id}")
    print(f"保存路径: {cache_dir}")
    print("开始下载（约 4GB，需要几分钟到十几分钟）...")
    
    try:
        local_path = snapshot_download(
            model_id,
            cache_dir=cache_dir,
            revision="master"
        )
        print(f"✅ 下载完成: {local_path}")
        return True
    except Exception as e:
        print(f"❌ 下载失败: {e}")
        return False


def download_from_huggingface():
    """从 HuggingFace 下载（需要代理）"""
    print("使用 HuggingFace 下载模型...")
    
    try:
        from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
    except ImportError:
        print("错误: 未安装 transformers")
        return False
    
    model_name = "Qwen/Qwen2-VL-2B-Instruct"
    cache_dir = "./model_cache/huggingface"
    
    print(f"模型: {model_name}")
    print(f"缓存路径: {cache_dir}")
    print("开始下载...")
    
    try:
        # 下载模型（会自动缓存）
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            torch_dtype="auto",
            device_map="cpu",  # 下载时用 CPU，省显存
        )
        processor = Qwen2VLProcessor.from_pretrained(
            model_name,
            cache_dir=cache_dir,
        )
        print(f"✅ 下载完成，缓存于: {cache_dir}")
        return True
    except Exception as e:
        print(f"❌ 下载失败: {e}")
        print("提示: 国内用户建议使用 ModelScope 下载")
        return False


def main():
    print("=" * 60)
    print("Qwen2-VL-2B-Instruct 模型下载工具")
    print("=" * 60)
    
    print("\n请选择下载源:")
    print("1. ModelScope（推荐，国内速度快）")
    print("2. HuggingFace（需要代理/VPN）")
    
    choice = input("\n输入选项 (1/2): ").strip()
    
    if choice == "1":
        success = download_from_modelscope()
    elif choice == "2":
        success = download_from_huggingface()
    else:
        print("无效选项")
        return
    
    if success:
        print("\n✅ 模型下载成功！")
        print("现在可以运行: python app.py")
    else:
        print("\n❌ 模型下载失败")
        print("请检查网络连接或手动下载")


if __name__ == "__main__":
    main()
