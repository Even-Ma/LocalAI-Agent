# Local Multimodal AI Agent (本地多模态 AI 智能助手)

## 1. 项目简介 (Project Introduction)

本项目是一个基于 Python 开发的本地化多模态智能文件管理助手。针对本地海量的文献（PDF）和图片素材，本项目摒弃了传统的文件名匹配搜索，转而采用**多模态神经网络技术**，实现了对内容的深度语义理解。

项目的核心优势在于**隐私与成本的平衡**：
1.  **本地向量化**：所有文件的语义向量计算（Embedding）均在本地完成，无需上传文件内容，保护隐私且速度极快。
2.  **云端逻辑决策**：仅将极少量的文本摘要发送给兼容 OpenAI 格式的大模型（如 DeepSeek、Moonshot 等）进行高精度的逻辑分类，大幅降低 API 调用成本。

### 核心功能列表
*   **📚 智能文献管理**
    *   **自动分类与归档**：支持**单文件**或**文件夹批量**导入。系统提取 PDF 内容，调用 LLM 智能分析其主题（如 CV, NLP, RL），自动创建文件夹并将文件移动归档。
    *   **语义搜索**：支持自然语言提问（例如：“Transformer 的核心架构是什么？”），系统根据向量相似度返回最相关的论文。
*   **🖼️ 智能图像管理**
    *   **以文搜图**：基于 CLIP 模型，支持通过自然语言描述（例如：“海边的日落”、“正在写代码的猫”）搜索本地图片库，无需依赖图片文件名。

---

## 2. 技术选型 (Technology Stack)

本项目采用了业界主流的开源模型与工具，确保了系统的轻量化与高性能：

| 模块 | 技术/模型 | 说明 |
| :--- | :--- | :--- |
| **编程语言** | Python 3.8+ | 核心开发语言 |
| **大语言模型 (LLM)** | OpenAI API 兼容接口 | 模型： **SiliconFlow** 的 ``Qwen/Qwen2.5-7B-Instruct`` (低成本，用于逻辑分类) |
| **文本向量化** | `sentence-transformers` | 模型：`all-MiniLM-L6-v2` (本地运行，速度快) |
| **图像向量化** | CLIP (OpenAI) | 模型：`clip-ViT-B-32` (本地运行，实现图文对齐) |
| **向量数据库** | **ChromaDB** | 本地轻量级向量数据库，无需安装服务器 |
| **PDF 处理** | `pypdf` | 用于提取文献文本内容 |

---

## 3. 环境配置与安装 (Setup & Installation)

### 3.1 基础环境
建议使用 Conda 创建独立的虚拟环境：

```bash
conda create -n ai_agent python=3.10
conda activate ai_agent
```
### 3.2 安装依赖
在项目根目录下运行：
```bash
pip install -r requirements.txt
```
### 3.3 配置文件设置

本项目需要配置一个 LLM 的 API Key 用于文档分类。 打开 config.py 文件，修改以下配置（以 SiliconFlow 为例）：

```python
# config.py
# 你的 API Key
API_KEY = os.getenv("LLM_API_KEY", "sk-xxxxxxxxxxxxxxxxxxxxxxxx")
# API 基础地址 (Base URL)
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.siliconflow.cn/v1/chat/completions") 
# 模型名称
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct" 
```

## 4. 详细使用说明 (Usage Guide)

所有功能均通过命令行工具 `main.py` 进行调用。

### 4.1 文献管理

#### A. 添加并自动分类论文

支持指定**单个文件**或**整个文件夹**。 系统会自动：提取文本 -> AI 判断分类 -> 移动文件 -> 建立索引。

场景 1：处理单个 PDF

```bash
python main.py add_paper ".assets/papers/attention_is_all_you_need.pdf" 
```

场景 2：批量处理文件夹（包含子目录） 将自动扫描目录下所有 PDF 并进行整理。

```bash
python main.py add_paper ".assets/papers" 
```

#### B. 语义搜索论文

使用自然语言搜索库中的论文。

```bash
python main.py search_paper "Self-attention mechanism details"
```

### 4.2 图像管理

#### A. 建立图片索引

指定一个包含图片的文件夹，系统将为其中的所有图片生成向量索引。

```bash
python main.py index_images "./library/images"
```

#### B. 以文搜图

使用自然语言描述查找图片。

```bash
python main.py search_image "A cute cat sleeping on the sofa"
```

## 5. 演示报告 (Demo Report)
### 5.1 自动分类与文件夹整理效果
下图展示了批量处理前混乱的文件夹，以及处理后自动归档的目录结构：

整理前：

![文件夹整理前后对比](./assets/images/整理前.png) 

整理后：

![文件夹整理前后对比](./assets/images/整理后.png) 

执行 add_paper 命令后，library/papers/ 下自动生成了 NLP, CV 等子文件夹，且 PDF 被正确移入。

### 5.2 论文语义搜索结果
背景：我们可能会记得看过一篇关于“通过人类反馈进行强化学习”的论文，但完全忘了标题里有没有 "RLHF" 这个词。下图展示了搜索"How to train models using human feedback?"时，系统返回的精确匹配结果：

![论文搜索截图](./assets/images/demo_paper_search.png) 

命令行输出 Search Results，显示了最为相关的论文标题和相关度分数。

### 5.3 以文搜图效果
演示的图片是MS COCO的[val2017](http://images.cocodataset.org/zips/val2017.zip)，下图展示了搜索有两个手办的披萨图"pizza and two figurines"时，系统检索到的本地图片：

![以文搜图截图](./assets/images//demo_image_search.png) 

命令行输出匹配的图片文件名。

### 5.4 演示视频

<video src="assets/images/redpandacompress_demo.mp4" autoplay="false" controls="controls" width="800" height="600"></video>

(assets/images/redpandacompress_demo.mp4)

## 6. 项目结构说明

```text
LocalAI-Agent/
├── main.py              # 程序主入口
├── config.py            # 全局配置文件 (API Key)
├── requirements.txt     # 依赖列表
├── chroma_db/           # 向量数据库存储目录 (自动生成)
├── library/             # 默认资料库
│   ├── papers/          # 归档后的论文
│   └── images/          # 图片库
├── core/                # 核心功能模块
│   ├── llm_client.py    # LLM 通信模块
│   ├── vector_store.py  # 向量数据库与 Embedding 模块
│   └── file_handler.py  # 文件读写操作
├── assets/              # 测试用的存放目录
│   ├── papers/          # 测试论文库
│   └── images/          # 测试图片库
└── README.md            # 项目说明文档
```