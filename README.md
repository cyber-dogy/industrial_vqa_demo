# 🔧 工业视觉问答系统

基于 **Qwen2-VL-2B-Instruct** 的多模态视觉问答系统，支持多轮对话，用于工业设备图像的质检分析。

## 📋 项目简介

本项目是一个完整的 Visual Question Answering (VQA) Demo，展示如何：

- 使用多模态大模型（VLM）进行图像理解
- 实现多轮对话交互
- 构建可部署的 Gradio Web 界面

**适用场景**：工业缺陷检测、设备状态分析、图像内容理解

---

## 🚀 快速开始

### 环境要求

| 项目     | 最低要求 | 推荐配置 |
| -------- | -------- | -------- |
| Python   | 3.8+     | 3.10     |
| CUDA     | 11.6+    | 12.1     |
| GPU 显存 | 6GB      | 12GB+    |
| 内存     | 8GB      | 16GB     |

**支持 GPU**: NVIDIA RTX 4070 / 4080 / 4090, A100 等（需 CUDA 支持）

### 安装步骤

#### 1. 克隆/下载项目

```bash
cd industrial_vqa_demo
```

#### 2. 创建虚拟环境（推荐）

```bash
conda create -n vqa python=3.10 -y
conda activate vqa
```

#### 3. 安装依赖

```bash
pip install -r requirements.txt
```

**注意**：如果安装慢，可以使用国内镜像：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

#### 4. 下载模型（约 4GB）

**方式 A：使用 ModelScope（推荐，国内速度快）**

```bash
python download_model.py
# 选择选项 1
```

**方式 B：手动下载**
如果脚本下载失败，可以手动从 [ModelScope](https://modelscope.cn/models/qwen/Qwen2-VL-2B-Instruct) 下载，解压到 `./model_cache/qwen/Qwen2-VL-2B-Instruct`

#### 5. 运行

```bash
python app.py
```

打开浏览器访问：`http://localhost:7860`

---

## 📁 项目结构

```
industrial_vqa_demo/
├── README.md              # 本文档
├── requirements.txt       # 依赖列表
├── config.py              # 配置文件
├── app.py                 # 主程序（Gradio界面）
├── download_model.py      # 模型下载脚本
├── utils/
│   ├── __init__.py
│   └── model_utils.py     # 模型加载和推理封装
└── model_cache/           # 模型缓存目录（自动创建）
    └── qwen/
        └── Qwen2-VL-2B-Instruct/
```

---

## 🐛 常见问题与解决方案（FAQ）

### 问题 1：DLL 加载失败 / CUDA 错误

**错误信息**：

```
OSError: [WinError 1114] 动态链接库(DLL)初始化例程失败。
Error loading "cublas64_12.dll"
```

**原因**：

- Visual C++ Redistributable 未安装
- CUDA 版本与 PyTorch 不匹配

**解决方案**：

1. 安装 [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)
2. 重启电脑
3. 重新安装 PyTorch：

```bash
pip uninstall torch torchvision
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
```

---

### 问题 2：模型下载超时 / 网络错误

**错误信息**：

```
HTTPSConnectionPool: Max retries exceeded
Read timed out
```

**原因**：

- HuggingFace 在国内访问困难
- 网络不稳定

**解决方案**：

1. **使用 ModelScope 镜像**（推荐）：

```python
# 在代码开头添加
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
```

2. 使用本项目提供的 `download_model.py` 脚本选择 ModelScope
3. 或手动下载模型文件放到 `./model_cache/qwen/Qwen2-VL-2B-Instruct`

---

### 问题 3：Gradio 版本兼容性问题

**错误信息**：

```
TypeError: Chatbot.__init__() got an unexpected keyword argument 'type'
# 或
Data incompatible with messages format
```

**原因**：

- Gradio 3.x 和 4.x/6.x API 变化大
- `Chatbot` 组件的数据格式要求不同

**解决方案**：
本项目已适配 **Gradio 6.x**，使用 `messages` 格式：

```python
# 正确格式（Gradio 6.x）
chat_display = [
    {"role": "user", "content": "问题"},
    {"role": "assistant", "content": "回答"}
]
```

如需降级到 Gradio 3.x，修改 `requirements.txt`：

```
gradio==3.50.2
```

---

### 问题 4：显存不足（OOM）

**错误信息**：

```
RuntimeError: CUDA out of memory
```

**解决方案**：

1. 降低图片分辨率（在代码中设置 `max_pixels`）
2. 减少 `MAX_HISTORY_ROUNDS`（保留更少对话历史）
3. 关闭 `KEEP_HISTORY_IMAGES`（历史不保留图片）
4. 使用 4-bit 量化加载模型（修改 `config.py`）

---

### 问题 5：模型推理时出现 IndexError

**错误信息**：

```
IndexError: index 1 is out of bounds for dimension 0 with size 1
```

**原因**：

- `messages` 中图片引用数量与 `processor` 传入的图片数量不匹配

**解决方案**：
确保多轮对话中图片处理逻辑一致：

```python
# 错误：历史每轮都有图，但只传了一张图
# 正确：历史纯文本，只有当前轮带图（本项目采用的方式）
```

详见 `utils/model_utils.py` 中的 `build_messages` 函数实现。

---

### 问题 6：Flash Attention 警告

**警告信息**：

```
Torch was not compiled with flash attention
```

**说明**：
这是警告不是错误。模型可以正常运行，只是没有用 Flash Attention 优化。

**如需安装**（Windows 较复杂）：

```bash
pip install flash-attn --no-build-isolation
```

可能需要安装 Visual Studio Build Tools。

**建议**：学习阶段可忽略，生产部署时再优化。

---

## 💡 使用技巧

### 多轮对话提示

- **单图多轮**：上传一张图后可以连续追问（"有什么缺陷？" → "严重吗？" → "建议怎么处理？"）
- **换图分析**：点击"新对话"按钮清空历史，上传新图片

### Prompt 技巧

- 问题越具体，回答越准确
- 可以使用快捷按钮快速填充常见问题
- 支持中文和英文提问

### 性能优化

- 首次推理较慢（模型加载和编译），后续会快很多
- 如果显存紧张，可以关闭历史图片保留（修改 `config.py`）

---

## 🔧 配置说明

修改 `config.py` 调整行为：

```python
# 模型路径
MODEL_PATH = "./model_cache/qwen/Qwen2-VL-2B-Instruct"

# 推理参数
MAX_NEW_TOKENS = 512        # 最大生成长度
DO_SAMPLE = False           # False=确定性回答，True=创造性回答

# 对话参数
MAX_HISTORY_ROUNDS = 10     # 最大保留历史轮数
KEEP_HISTORY_IMAGES = False # 是否在历史中保留图片（省显存）

# 服务参数
PORT = 7860                 # 服务端口
HOST = "0.0.0.0"           # 0.0.0.0=允许局域网访问
SHARE = False              # True=生成公网链接（需联网）
```

---

## 📚 技术栈与学习资源

### 核心技术

- **模型**: Qwen2-VL-2B-Instruct（通义千问视觉语言模型）
- **框架**: Transformers, PyTorch
- **Web**: Gradio 6.x
- **硬件**: NVIDIA CUDA

### 学习资源

- [Qwen2-VL 官方文档](https://qwenlm.github.io/blog/qwen2-vl/)
- [Gradio 官方文档](https://www.gradio.app/docs)
- [Transformers 文档](https://huggingface.co/docs/transformers)

---

## 📝 开发日志 & 踩坑记录

### Week 1 开发记录

- **Day 1-2**: 环境配置，解决 CUDA 和 PyTorch 版本匹配问题
- **Day 3**: 模型下载，从 HuggingFace 超时切换到 ModelScope 镜像
- **Day 4**: 单轮对话跑通，理解 `apply_chat_template` 和 `split("assistant")` 的作用
- **Day 5**: 多轮对话实现，解决 Gradio 6.x 的 Chatbot 数据格式兼容性问题

### 关键设计决策

1. **历史图片处理**：采用"历史纯文本+当前轮带图"方案，平衡显存占用和上下文理解
2. **数据格式**：适配 Gradio 6.x 的 `messages` 格式（扁平列表）
3. **错误处理**：添加防御性编程，防止空输入和异常崩溃

---

## 🤝 贡献与反馈

如有问题或建议，欢迎通过以下方式联系：

- 提交 Issue
- 发送邮件: gjw1119@163.com

---

## 📄 许可证

本项目仅用于学习和研究目的。

模型权重遵循 [Qwen 许可协议](https://github.com/QwenLM/Qwen2-VL/blob/main/LICENSE)。

---

## 🙏 致谢

- [Qwen 团队](https://github.com/QwenLM) 提供的优秀模型
- [Hugging Face](https://huggingface.co) 提供的 Transformers 库
- [Gradio](https://gradio.app) 提供的 Web 界面工具

---

**祝你学习顺利！如有问题，请查看 FAQ 部分或搜索错误信息。**
