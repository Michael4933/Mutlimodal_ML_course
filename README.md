## Experiment Setup
该实验中选取了`CLIP-L-ViT-14`来作为视觉编码器，`SentenceTransformer`的`paraphrase-multilingual-MiniLM-L12-v2`作为文本编码器，采用`chromadb`作为向量数据库，自动实现对图文的跨模态检索和匹配。  
实际实现后，发现paraphrase-multilingual-MiniLM-L12-v2对文本的表征欠佳，即使是NLP/CV/RL的三分类也存在较大问题，当然，**这样的topic可能需要一些知识在其中**，MiniLM-L12-v2是否具备充分的知识尚待深入分析，可能为其分类性能较弱的原因。  

## Paper Assistant
**论文归档和论文添加**：添加新论文时，根据指定的主题（如 "CV, NLP, RL"）自动分析内容，将其归类并移动到对应的子文件夹中；支持对现有的混乱文件夹进行“一键整理”，自动扫描所有 PDF，识别主题并归档到相应目录。  
Command `python main.py add_paper <query>` or  `python main.py classify_paper <query>` 
运行结果展示：  
<img width="1784" height="595" alt="屏幕截图 2025-12-15 174844" src="https://github.com/user-attachments/assets/70cc5bcd-09cb-4824-b9a6-b6154f44e9e2" />
<img width="1759" height="387" alt="屏幕截图 2025-12-15 180938" src="https://github.com/user-attachments/assets/72dac714-4b8b-4fe0-b1ea-c665528c584c" />

**语义搜索**: 支持使用自然语言提问（如“Transformer 的核心架构是什么？”）。系统需基于语义理解返回最相关的论文文件，进阶要求可返回具体的论文片段或页码。  
Command `python main.py search_paper <query>`  
运行结果展示：  
<img width="1267" height="248" alt="2ee2a041b402856b643100a2ee21c85" src="https://github.com/user-attachments/assets/b0b710e3-b7dd-4258-b3ac-0fab47a46ae4" />
<img width="1266" height="246" alt="屏幕截图 2025-12-15 181108" src="https://github.com/user-attachments/assets/9b25c563-9759-490b-b124-f9447c9baa34" />

## Image Assistant
**以文搜图**: 利用多模态图文匹配技术，支持通过自然语言描述（如“海边的日落”）来查找本地图片库中最匹配的图像。
Command `python main.py index_images <query>` then `python main.py search_image <query>`  
运行结果展示：  
<img width="1275" height="906" alt="屏幕截图 2025-12-15 182643" src="https://github.com/user-attachments/assets/bc429c27-858d-4a31-aafc-2940bbfb05c8" />
