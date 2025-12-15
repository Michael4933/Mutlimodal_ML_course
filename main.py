import os
import argparse
import fitz  # PyMuPDF
from PIL import Image
from sentence_transformers import SentenceTransformer, util
import chromadb
from chromadb.utils import embedding_functions
from tqdm import tqdm
import shutil

class LocalAIAgent:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="./my_vectordb")
        
        print('='*10, 'preparing models', '='*10)
        self.clip_model = SentenceTransformer('clip-ViT-L-14')
        self.text_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        print('='*10, 'preparing models finished', '='*10)
        
        self.paper_col = self.client.get_or_create_collection(name="papers")
        self.image_col = self.client.get_or_create_collection(name="images")

    # --- PDF/Text Processing ---
    def _extract_text_from_pdf(self, pdf_path):
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc[:8]: # 暂时不考虑参考文献和附录的部分
            text += page.get_text()
        return text

    def add_paper(self, path, topics=None):
        if not os.path.exists(path): return
        
        text = self._extract_text_from_pdf(path)
        embedding = self.text_model.encode(text).tolist()
        
        best_topic = "Uncategorized"
        if topics:
            topic_list = [t.strip() for t in topics.split(',')]
            topic_embeddings = self.text_model.encode(topic_list)
            cos_scores = util.cos_sim(embedding, topic_embeddings)[0]
            best_topic = topic_list[cos_scores.argmax()]
        
        # 存储到数据库
        filename = os.path.basename(path)
        self.paper_col.add(
            embeddings=[embedding],
            documents=[text[:500]], # 存储部分摘要供展示
            metadatas=[{"path": path, "topic": best_topic}],
            ids=[filename]
        )
        os.makedirs(f'/slow_share/liyou/course_project/papers/{best_topic}', exist_ok=True)
        shutil.move(path, f'/slow_share/liyou/course_project/papers/{best_topic}/{os.path.basename(path)}')
        print(f"已整理论文: {filename} -> 类别: {best_topic}")
        
    def classify_paper(self, path, topics=None):
        papers = [obj for obj in os.listdir(path) if obj.lower().endswith('pdf')]
        for paper in tqdm(papers):
            paper_path = os.path.join(path, paper)
            self.add_paper(paper_path, topics=topics)
    
    def search_paper(self, query):
        query_emb = self.text_model.encode(query).tolist()
        results = self.paper_col.query(query_embeddings=[query_emb], n_results=3)
        
        print(f"\n搜索 '{query}' 的相关论文结果:")
        for i in range(len(results['ids'][0])):
            print(f"- {results['ids'][0][i]} (主题: {results['metadatas'][0][i]['topic']})")

    # --- Image Processing ---
    def index_images(self, folder_path):
        for root, _, files in os.walk(folder_path):
            for file in tqdm(files):
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(root, file)
                    img = Image.open(img_path)
                    img_emb = self.clip_model.encode(img).tolist()
                    
                    self.image_col.add(
                        embeddings=[img_emb],
                        metadatas=[{"path": img_path}],
                        ids=[file]
                    )
        print("图片索引完成。")

    def search_image(self, query):
        """以文搜图"""
        query_emb = self.clip_model.encode(query).tolist()
        results = self.image_col.query(query_embeddings=[query_emb], n_results=10)
        print(results)
        
        if results['ids'][0]:
            print(f"\n最匹配 '{query}' 的图片是: {results['metadatas'][0][0]['path']}")
        else:
            print("未找到匹配图片。")

# 3. 命令行交互逻辑
if __name__ == "__main__":
    agent = LocalAIAgent()
    parser = argparse.ArgumentParser(description="Local AI Agent")
    subparsers = parser.add_subparsers(dest="command")

    # Add Paper
    p_add = subparsers.add_parser("add_paper")
    p_add.add_argument("path")
    p_add.add_argument("--topics", default="NLP (Natural Language Processing),CV (Computer Vision),Reinforcement Learning")
    
    p_cls = subparsers.add_parser("classify_paper")
    p_cls.add_argument("path")
    p_cls.add_argument("--topics", default="NLP (Natural Language Processing),CV (Computer Vision),Reinforcement Learning")

    # Search Paper
    p_search_p = subparsers.add_parser("search_paper")
    p_search_p.add_argument("query")

    # Index Image
    p_index_img = subparsers.add_parser("index_images")
    p_index_img.add_argument("path")

    # Search Image
    p_search_i = subparsers.add_parser("search_image")
    p_search_i.add_argument("query")

    args = parser.parse_args()

    if args.command == "add_paper":
        agent.add_paper(args.path, args.topics)
    elif args.command == "classify_paper":
        agent.classify_paper(args.path, args.topics)
    elif args.command == "search_paper":
        agent.search_paper(args.query)
    elif args.command == "index_images":
        agent.index_images(args.path)
    elif args.command == "search_image":
        agent.search_image(args.query)