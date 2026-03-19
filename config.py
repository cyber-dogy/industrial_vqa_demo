"""
项目配置
工业视觉问答系统 - 多轮对话版
"""
import os
from pathlib import Path

# ========== 模型配置 ==========
# 模型路径（相对于项目根目录）
#MODEL_PATH = "./model_cache/qwen/Qwen2-VL-2B-Instruct"
MODEL_PATH = "E:/code/industrial_vqa/model_cache/qwen/Qwen2-VL-2B-Instruct"

# 如果没有本地模型，使用 Hugging Face 模型名（需要联网下载）
# MODEL_PATH = "Qwen/Qwen2-VL-2B-Instruct"

# ========== 推理配置 ==========
# 最大生成 token 数
MAX_NEW_TOKENS = 512

# 是否使用采样（False=贪心解码，更确定；True=随机采样，更多样）
DO_SAMPLE = False

# 设备配置（"auto" 自动选择，"cuda" 强制GPU，"cpu" 强制CPU）
DEVICE = "auto"

# 数据类型（"bfloat16" 省显存且快，"float16"，"float32" 更精确但更慢）
DTYPE = "bfloat16"

# ========== 界面配置 ==========
# 服务端口
PORT = 7860

# 是否允许局域网访问（"0.0.0.0"=允许，"127.0.0.1"=仅本地）
HOST = "0.0.0.0"

# 是否生成公网链接（需要联网）
SHARE = False

# ========== 多轮对话配置 ==========
# 最大保留历史轮数（防止显存溢出）
MAX_HISTORY_ROUNDS = 10

# 是否在历史中保留图片（True=保留但耗显存，False=仅当前轮有图）
KEEP_HISTORY_IMAGES = False

# ========== 路径配置 ==========
# 项目根目录
PROJECT_ROOT = Path(__file__).parent.absolute()

# 模型缓存目录（用于 ModelScope 下载）
MODEL_CACHE_DIR = PROJECT_ROOT / "model_cache"

# 确保目录存在
MODEL_CACHE_DIR.mkdir(exist_ok=True)
