"""
模型工具函数
封装模型加载和推理逻辑
"""
import torch
import warnings
from typing import List, Dict, Any, Tuple
from PIL import Image

# 忽略不必要的警告
warnings.filterwarnings("ignore", message=".*flash attention.*")
warnings.filterwarnings("ignore", message=".*image processor.*fast processor.*")
warnings.filterwarnings("ignore", message=".*generation flags are not valid.*")


def load_model(model_path: str, dtype: str = "bfloat16", device: str = "auto"):
    """
    加载模型和处理器
    
    Args:
        model_path: 模型路径或 HuggingFace 模型名
        dtype: 数据类型
        device: 设备配置
    
    Returns:
        model, processor
    """
    # 延迟导入，避免在没有GPU的机器上直接报错
    from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
    
    print(f"正在加载模型: {model_path}")
    print(f"设备: {device}, 数据类型: {dtype}")
    
    # 解析数据类型
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype, torch.bfloat16)
    
    # 加载模型
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch_dtype,
        device_map=device,
        trust_remote_code=True,
        local_files_only=True,
        attn_implementation="eager",  # 避免 flash attention 警告
    )
    
    # 加载处理器
    processor = Qwen2VLProcessor.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    
    print(f"✅ 模型加载完成！设备: {model.device}")
    return model, processor


def build_messages(
    image: Image.Image,
    question: str,
    history: List[List[str]],
    keep_history_images: bool = False
) -> Tuple[List[Dict], List[Image.Image]]:
    """
    构建消息列表
    
    Args:
        image: 当前图片
        question: 当前问题
        history: 历史对话 [[user_text, assistant_text], ...]
        keep_history_images: 是否在历史中保留图片
    
    Returns:
        messages: 消息列表
        images_to_process: 需要处理的图片列表
    """
    messages = []
    images_to_process = []
    
    # 系统提示
    messages.append({
        "role": "system",
        "content": "你是一个工业质检助手，帮助分析设备图像，识别缺陷并提供专业建议。"
    })
    
    # 处理历史对话
    for round_idx, (user_text, assistant_text) in enumerate(history):
        if keep_history_images:
            # 方案：保留历史图片（耗显存，但更准确）
            # 注意：这里简化处理，假设历史图片就是当前图
            # 实际应该保存每轮的图片
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": user_text}
                ]
            })
            images_to_process.append(image)
        else:
            # 方案：仅保留文本（省显存，适合单图多轮对话）
            messages.append({
                "role": "user",
                "content": user_text
            })
        
        # Assistant 回复
        messages.append({
            "role": "assistant",
            "content": assistant_text
        })
    
    # 当前轮次（必须带图片）
    messages.append({
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": question}
        ]
    })
    images_to_process.append(image)
    
    return messages, images_to_process


def predict_with_history(
    model,
    processor,
    image: Image.Image,
    question: str,
    history: List[List[str]],
    max_new_tokens: int = 512,
    do_sample: bool = False,
    keep_history_images: bool = False
) -> Tuple[str, List[List[str]], List[Dict]]:
    """
    带历史记录的推理
    
    Args:
        model: 加载的模型
        processor: 处理器
        image: 当前图片
        question: 当前问题
        history: 历史对话
        max_new_tokens: 最大生成 token 数
        do_sample: 是否采样
        keep_history_images: 是否保留历史图片
    
    Returns:
        answer: 模型回答
        new_history: 更新后的历史
        chat_display: 用于 Gradio Chatbot 显示的数据
    """
    # 防御性检查
    if image is None:
        return "请先上传图片", history, []
    
    if not question or not question.strip():
        question = "描述这张图片"
    
    try:
        # 构建消息
        messages, images_to_process = build_messages(
            image, question, history, keep_history_images
        )
        
        # 应用聊天模板
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # 处理输入
        # 注意：如果有多张图，需要全部传入
        inputs = processor(
            text=[text],
            images=images_to_process if len(images_to_process) > 1 else image,
            return_tensors="pt"
        ).to(model.device)
        
        # 生成
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                use_cache=True
            )
        
        # 解码
        response = processor.batch_decode(
            outputs, 
            skip_special_tokens=True
        )[0]
        
        # 提取 assistant 部分
        if "assistant" in response:
            answer = response.split("assistant")[-1].strip()
        else:
            answer = response.strip()
        
        # 更新历史
        new_history = history + [[question, answer]]
        
        # 生成 Chatbot 显示格式（Gradio 6.x messages 格式）
        chat_display = []
        for user_text, assistant_text in new_history:
            chat_display.append({"role": "user", "content": str(user_text)})
            chat_display.append({"role": "assistant", "content": str(assistant_text)})
        
        return answer, new_history, chat_display
        
    except Exception as e:
        error_msg = f"推理错误: {str(e)}"
        print(error_msg)
        return error_msg, history, []


def predict_single(
    model,
    processor,
    image: Image.Image,
    question: str,
    max_new_tokens: int = 512,
    do_sample: bool = False
) -> str:
    """
    单轮推理（无历史）
    用于快速测试
    """
    answer, _, _ = predict_with_history(
        model=model,
        processor=processor,
        image=image,
        question=question,
        history=[],
        max_new_tokens=max_new_tokens,
        do_sample=do_sample
    )
    return answer
