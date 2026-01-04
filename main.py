import argparse
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
import glob
from tqdm import tqdm
import config
from core.llm_client import LLMClassifier
from core.file_handler import extract_text_from_pdf, move_file_to_category
from core.vector_store import VectorEngine

def process_single_paper(file_path, topics_list, classifier, engine):
    print(f"\nProcessing paper: {file_path}")

    text = extract_text_from_pdf(file_path)
    if not text:
        print("    Error: Could not extract text from PDF.")
        return

    print("    Analyzing content with AI...")
    category = classifier.classify_paper(text, topics_list)
    print(f"    --> Classified as: {category}")

    new_path = move_file_to_category(file_path, config.DEFAULT_PAPER_DIR, category)
    print(f"    --> Moved to: {new_path}")

    engine.add_paper_index(new_path, category, text)
    print("    --> Indexing complete.")

def cmd_add_paper(args):
    if not os.path.exists(args.path):
        print("Error: File or folder not found.")
        return

    topics_list = [t.strip() for t in args.topics.split(",")]
    classifier = LLMClassifier()
    engine = VectorEngine()

    if os.path.isfile(args.path):
        process_single_paper(args.path, topics_list, classifier, engine)
    elif os.path.isdir(args.path):
        # 递归查找所有pdf
        pdf_files = []
        for root, _, files in os.walk(args.path):
            for f in files:
                if f.lower().endswith(".pdf"):
                    pdf_files.append(os.path.join(root, f))
        if not pdf_files:
            print("Error: No PDF files found in this folder.")
            return
        print(f"Found {len(pdf_files)} PDF files, start processing...")
        for fpath in tqdm(pdf_files):
            process_single_paper(fpath, topics_list, classifier, engine)
        print("All PDFs processed.")
    else:
        print("Error: Path is not a file nor a directory.")

def cmd_search_paper(args):
    engine = VectorEngine()
    results = engine.search_papers(args.query, top_k=3)
    
    print(f"\nSearch Results for '{args.query}':")
    print("-" * 40)
    
    if not results['ids'][0]:
        print("No matches found.")
        return

    for i, _id in enumerate(results['ids'][0]):
        meta = results['metadatas'][0][i]
        distance = results['distances'][0][i]
        print(f"[{i+1}] {meta['filename']}")
        print(f"    Category: {meta['category']}")
        print(f"    Path: {meta['path']}")
        print(f"    Relevance Score: {1 - distance:.4f}")
        print("")

def cmd_index_images(args):
    engine = VectorEngine()
    folder = args.folder
    images = glob.glob(os.path.join(folder, "*.jpg")) + \
             glob.glob(os.path.join(folder, "*.png")) + \
             glob.glob(os.path.join(folder, "*.jpeg"))
    
    print(f"Found {len(images)} images in {folder}. Indexing...")
    for img_path in tqdm(images):
        engine.index_image(img_path)
    print("Image indexing complete.")

def cmd_search_image(args):
    engine = VectorEngine()
    results = engine.search_images_by_text(args.query, top_k=3)

    print(f"\nImage Search Results for '{args.query}':")
    print("-" * 40)
    
    if not results['ids'][0]:
        print("No matches found.")
        return

    for i, _id in enumerate(results['ids'][0]):
        meta = results['metadatas'][0][i]
        path = meta['path']
        print(f"[{i+1}] {os.path.basename(path)}")
        print(f"    Path: {path}")
        print("")

def main():
    parser = argparse.ArgumentParser(description="Local Multimodal AI Agent")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    parser_add = subparsers.add_parser("add_paper", help="Add and classify a new paper OR folder")
    parser_add.add_argument("path", help="Path to the PDF file OR folder")
    parser_add.add_argument("--topics", default="CV,NLP,RL,Systems", help="Comma separated list of topics")
    parser_add.set_defaults(func=cmd_add_paper)

    parser_search_p = subparsers.add_parser("search_paper", help="Semantic search for papers")
    parser_search_p.add_argument("query", help="Natural language query")
    parser_search_p.set_defaults(func=cmd_search_paper)

    parser_idx_img = subparsers.add_parser("index_images", help="Batch index images in a folder")
    parser_idx_img.add_argument("folder", help="Folder containing images")
    parser_idx_img.set_defaults(func=cmd_index_images)

    parser_search_i = subparsers.add_parser("search_image", help="Text-to-Image search")
    parser_search_i.add_argument("query", help="Description of the image")
    parser_search_i.set_defaults(func=cmd_search_image)

    args = parser.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()