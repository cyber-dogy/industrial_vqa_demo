#!/usr/bin/env python3
"""
工业视觉问答系统 - 多轮对话版
Industrial Visual Question Answering with Multi-turn Dialogue

基于 Qwen2-VL-2B-Instruct
"""
import os
import sys
import gradio as gr
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    MODEL_PATH, PORT, HOST, SHARE,
    MAX_NEW_TOKENS, DO_SAMPLE,
    MAX_HISTORY_ROUNDS, KEEP_HISTORY_IMAGES
)
from utils.model_utils import load_model, predict_with_history


# ========== 全局变量（程序启动时加载模型）==========
print("=" * 60)
print("工业视觉问答系统启动中...")
print("=" * 60)

# 检查模型是否存在
if not Path(MODEL_PATH).exists():
    print(f"⚠️ 警告: 本地模型不存在: {MODEL_PATH}")
    print("请确保已下载模型，或修改 config.py 使用 HuggingFace 在线模型")
    print("下载命令: python download_model.py")
    # 如果本地不存在，可以尝试在线（需要联网和代理）
    # MODEL_PATH = "Qwen/Qwen2-VL-2B-Instruct"

# 加载模型
model, processor = load_model(MODEL_PATH)
print("✅ 系统初始化完成！")
print("=" * 60)


# ========== Gradio 界面函数 ==========

def chat_with_image(image, question, history):
    """
    主对话函数（绑定到 Gradio）
    
    Args:
        image: 当前上传的图片 (PIL.Image)
        question: 用户问题 (str)
        history: Gradio State 保存的历史对话 (list)
    
    Returns:
        answer: 当前回答文本
        updated_history: 更新后的历史 (用于 State)
        chat_display: 用于 gr.Chatbot 显示的数据
    """
    # 防御性检查
    if history is None:
        history = []
    
    # 限制历史长度（防止显存溢出和上下文过长）
    if len(history) > MAX_HISTORY_ROUNDS:
        history = history[-MAX_HISTORY_ROUNDS:]
    
    # 调用模型推理
    answer, updated_history, chat_display = predict_with_history(
        model=model,
        processor=processor,
        image=image,
        question=question,
        history=history,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=DO_SAMPLE,
        keep_history_images=KEEP_HISTORY_IMAGES
    )
    
    return answer, updated_history, chat_display


def clear_chat():
    """清空对话"""
    return [], []  # 清空 history 和 chat_display


def new_conversation():
    """开始新对话（清空所有）"""
    return None, "", [], []  # 清空图片、问题、历史、显示


def load_example(image_path, question_text):
    """加载示例"""
    # 这里可以返回示例图片路径和问题
    return image_path, question_text


# ========== 创建 Gradio 界面 ==========

def create_ui():
    """创建 Gradio 界面"""
    
    with gr.Blocks(
        title="工业视觉问答系统",
        theme=gr.themes.Soft(),  # 使用柔和主题
    ) as demo:
        
        # 标题
        gr.Markdown("""
        # 🔧 工业视觉问答系统 v1.0
        基于 **Qwen2-VL-2B-Instruct**，支持多轮对话
        """)
        
        # 状态变量（用于保存对话历史）
        state_history = gr.State([])  # 内部历史数据
        
        with gr.Row():
            # ========== 左侧：输入区 ==========
            with gr.Column(scale=1, min_width=350):
                gr.Markdown("### 📤 输入区")
                
                # 图片上传
                image_input = gr.Image(
                    label="上传工业设备图片",
                    type="pil",
                    height=350,
                    sources=["upload", "clipboard"],  # 支持上传和粘贴
                )
                
                # 问题输入
                question_input = gr.Textbox(
                    label="问题",
                    placeholder="例如：这张图片中的设备是否正常？有什么缺陷？",
                    lines=3,
                    value="描述这张图片",
                )
                
                # 按钮组
                with gr.Row():
                    submit_btn = gr.Button("🔍 发送", variant="primary", size="lg")
                    clear_btn = gr.Button("🗑️ 清空", variant="secondary")
                
                new_chat_btn = gr.Button("🆕 新对话", variant="stop")
                
                # 快捷问题
                gr.Markdown("### ⚡ 快捷问题")
                with gr.Row():
                    btn_normal = gr.Button("设备是否正常？", size="sm")
                    btn_defect = gr.Button("有什么缺陷？", size="sm")
                    btn_desc = gr.Button("描述内容", size="sm")
            
            # ========== 右侧：对话区 ==========
            with gr.Column(scale=2):
                gr.Markdown("### 💬 对话历史")
                
                # 对话显示组件（Gradio 6.x messages 格式）
                chatbot = gr.Chatbot(
                    label="对话记录",
                    height=500,
                    show_label=False,
                    bubble_full_width=False,
                    avatar_images=(None, "🤖"),  # 用户无头像，助手用机器人
                )
                
                # 当前回答（单独显示，方便复制）
                with gr.Accordion("📋 当前回答（可复制）", open=False):
                    answer_output = gr.Textbox(
                        label="",
                        lines=5,
                        interactive=True,  # 允许复制
                        show_label=False,
                    )
        
        # ========== 事件绑定 ==========
        
        # 发送按钮：主逻辑
        submit_btn.click(
            fn=chat_with_image,
            inputs=[image_input, question_input, state_history],
            outputs=[answer_output, state_history, chatbot],
        ).then(
            # 发送后清空问题框，方便下次输入
            lambda: "",
            outputs=question_input,
        )
        
        # 清空对话（保留图片）
        clear_btn.click(
            fn=clear_chat,
            outputs=[state_history, chatbot],
        )
        
        # 新对话（全部清空）
        new_chat_btn.click(
            fn=new_conversation,
            outputs=[image_input, question_input, state_history, chatbot],
        )
        
        # 快捷问题按钮
        btn_normal.click(lambda: "设备是否正常？", outputs=question_input)
        btn_defect.click(lambda: "图片中有什么缺陷？", outputs=question_input)
        btn_desc.click(lambda: "详细描述这张图片的内容。", outputs=question_input)
        
        # 使用说明
        with gr.Accordion("📖 使用说明 & 常见问题", open=False):
            gr.Markdown("""
            ### 使用步骤
            1. **上传图片**：点击左侧上传区域选择图片，或复制图片后按 Ctrl+V 粘贴
            2. **输入问题**：在问题框中输入你想问的内容，或使用快捷按钮
            3. **发送**：点击"发送"按钮，等待模型回答
            4. **追问**：基于同一张图片继续提问（多轮对话）
            
            ### 功能特点
            - **多轮对话**：支持基于同一张图片连续提问，模型会记住上下文
            - **快捷问题**：点击快捷按钮快速填充常见问题
            - **新对话**：换图片分析时，点击"新对话"清空历史
            
            ### 注意事项
            - 首次加载模型需要几秒到几十秒（取决于硬件）
            - 建议上传清晰的工业设备图片（分辨率 448x448 以上）
            - 如果回答较慢，是正常现象（4070 12G 约 1-3 秒/轮）
            """)
    
    return demo


# ========== 主程序入口 ==========

if __name__ == "__main__":
    demo = create_ui()
    
    print(f"\n🚀 启动服务...")
    print(f"本地访问: http://localhost:{PORT}")
    print(f"局域网访问: http://{HOST}:{PORT}")
    
    demo.launch(
        server_name=HOST,
        server_port=PORT,
        share=SHARE,
        show_error=True,
        quiet=False,
    )
