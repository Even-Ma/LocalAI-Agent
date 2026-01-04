import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from PIL import Image
import os
import config
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

class VectorEngine:
    def __init__(self):
        # 初始化 ChromaDB (持久化到本地)
        self.client = chromadb.PersistentClient(path=config.DB_PATH)
        
        # 集合: 论文 (文本)
        self.paper_collection = self.client.get_or_create_collection(name="papers")
        # 集合: 图片 (多模态)
        self.image_collection = self.client.get_or_create_collection(name="images")
        
        # 加载本地模型 (懒加载，第一次调用时会下载模型)
        print("Loading embedding models (this may take a while first time)...")
        self.text_model = SentenceTransformer('all-MiniLM-L6-v2') 
        self.clip_model = SentenceTransformer('clip-ViT-B-32')
        print("Models loaded.")

    def add_paper_index(self, file_path, category, text_content):
        """生成论文向量并存入数据库"""
        embedding = self.text_model.encode(text_content).tolist()
        filename = os.path.basename(file_path)
        
        self.paper_collection.upsert(
            ids=[file_path], # 使用路径作为唯一ID
            embeddings=[embedding],
            metadatas=[{"filename": filename, "category": category, "path": file_path}],
            documents=[text_content[:500]] # 仅存储开头用于预览
        )

    def search_papers(self, query, top_k=3):
        """语义搜索论文"""
        query_vec = self.text_model.encode(query).tolist()
        results = self.paper_collection.query(
            query_embeddings=[query_vec],
            n_results=top_k
        )
        return results

    def index_image(self, image_path):
        """生成图片向量并存入"""
        try:
            img = Image.open(image_path)
            # CLIP 既能编码图片也能编码文本，映射到同一空间
            embedding = self.clip_model.encode(img).tolist()
            
            self.image_collection.upsert(
                ids=[image_path],
                embeddings=[embedding],
                metadatas=[{"path": image_path, "filename": os.path.basename(image_path)}]
            )
            return True
        except Exception as e:
            print(f"Error indexing image {image_path}: {e}")
            return False

    def search_images_by_text(self, text_query, top_k=3):
        """以文搜图"""
        # 使用 CLIP 的文本编码器处理查询词
        query_vec = self.clip_model.encode(text_query).tolist()
        results = self.image_collection.query(
            query_embeddings=[query_vec],
            n_results=top_k
        )
        return results