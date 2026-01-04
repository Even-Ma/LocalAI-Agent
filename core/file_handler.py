import os
import shutil
import pypdf

def extract_text_from_pdf(file_path):
    """提取PDF前几页的文本用于索引和分类"""
    text = ""
    try:
        reader = pypdf.PdfReader(file_path)
        # 只读前3页通常足够获取摘要和引言
        max_pages = min(3, len(reader.pages))
        for i in range(max_pages):
            page_text = reader.pages[i].extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception as e:
        print(f"Error reading PDF {file_path}: {e}")
    return text

def move_file_to_category(file_path, base_dir, category):
    """将文件移动到分类文件夹"""
    target_dir = os.path.join(base_dir, category)
    os.makedirs(target_dir, exist_ok=True)
    
    filename = os.path.basename(file_path)
    destination = os.path.join(target_dir, filename)
    
    shutil.move(file_path, destination)
    return destination