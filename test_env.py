#!/usr/bin/env python3
"""
环境测试脚本
验证项目环境是否正确配置
"""
import sys


def check_python_version():
    """检查 Python 版本"""
    version = sys.version_info
    print(f"Python 版本: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 版本过低，需要 3.8+")
        return False
    print("✅ Python 版本符合要求")
    return True


def check_torch():
    """检查 PyTorch 和 CUDA"""
    try:
        import torch
        print(f"PyTorch 版本: {torch.__version__}")
        
        if torch.cuda.is_available():
            print(f"✅ CUDA 可用")
            print(f"   CUDA 版本: {torch.version.cuda}")
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            print("⚠️ CUDA 不可用，将使用 CPU（速度较慢）")
        return True
    except ImportError:
        print("❌ PyTorch 未安装")
        return False


def check_transformers():
    """检查 Transformers"""
    try:
        import transformers
        print(f"✅ Transformers 版本: {transformers.__version__}")
        return True
    except ImportError:
        print("❌ Transformers 未安装")
        return False


def check_gradio():
    """检查 Gradio"""
    try:
        import gradio
        print(f"✅ Gradio 版本: {gradio.__version__}")
        return True
    except ImportError:
        print("❌ Gradio 未安装")
        return False


def check_model():
    """检查模型是否存在"""
    from pathlib import Path
    
    model_path = Path("./model_cache/qwen/Qwen2-VL-2B-Instruct")
    
    if model_path.exists():
        print(f"✅ 模型已存在于: {model_path.absolute()}")
        
        # 检查关键文件
        required_files = ["config.json", "model.safetensors.index.json"]
        missing = []
        for f in required_files:
            if not list(model_path.rglob(f)):
                missing.append(f)
        
        if missing:
            print(f"⚠️ 缺失文件: {missing}")
            print("   建议运行: python download_model.py")
            return False
        return True
    else:
        print(f"❌ 模型不存在: {model_path}")
        print("   请运行: python download_model.py")
        return False


def test_model_loading():
    """测试模型是否能加载"""
    print("\n测试模型加载（可能需要几秒）...")
    
    try:
        from utils.model_utils import load_model
        
        model, processor = load_model("./model_cache/qwen/Qwen2-VL-2B-Instruct")
        print("✅ 模型加载成功！")
        
        # 测试简单推理
        from PIL import Image
        import numpy as np
        
        # 创建测试图片
        img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        
        # 测试推理
        from utils.model_utils import predict_single
        result = predict_single(model, processor, img, "描述颜色", max_new_tokens=10)
        print(f"✅ 测试推理成功，输出: {result[:30]}...")
        
        return True
    except Exception as e:
        print(f"❌ 模型测试失败: {e}")
        return False


def main():
    print("=" * 60)
    print("工业视觉问答系统 - 环境检测")
    print("=" * 60)
    
    checks = [
        ("Python 版本", check_python_version),
        ("PyTorch/CUDA", check_torch),
        ("Transformers", check_transformers),
        ("Gradio", check_gradio),
        ("模型文件", check_model),
    ]
    
    results = []
    for name, check_func in checks:
        print(f"\n[{name}]")
        results.append(check_func())
    
    # 如果基础检查都通过，测试模型加载
    if all(results):
        print("\n" + "=" * 60)
        test_model_loading()
    
    print("\n" + "=" * 60)
    if all(results):
        print("✅ 所有基础检查通过！可以运行: python app.py")
    else:
        print("❌ 部分检查未通过，请根据提示修复")
        print("安装依赖: pip install -r requirements.txt")
    print("=" * 60)


if __name__ == "__main__":
    main()
