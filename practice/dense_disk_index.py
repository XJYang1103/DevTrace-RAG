"""
练习 Dense 建库与查询分离：保存 FAISS 索引、语料顺序和编码配置。

文档向量生成一次并保存，以后查询只编码新问题。这与 BM25 保存、加载是相同思路。
"""

import argparse
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

project_root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["build", "search"])
parser.add_argument("--model-path", help="build 时指定本地 BGE-M3 目录")
parser.add_argument("--device", default="cpu")
parser.add_argument("--query", help="search 时指定一个问题")
parser.add_argument("--index-dir", type=Path,
                    default=project_root / "indexes/cuda_memory_bge_m3_flat") # 把建好的corpus向量库，保存的位置。
args = parser.parse_args()

# 0.加载分词模型
def load_model(model_path, max_length):
    model = SentenceTransformer(
        model_path, device=args.device,
        trust_remote_code=False, local_files_only=True,
    )
    model.max_seq_length = max_length
    return model
"""
命令行的两种模式： build 和  search

1.建库：包含三个文件，其中index.faiss是FAISS 索引（包含文档向量）；corpus.jsonl；config.json；
python -X utf8 practice/dense_disk_index.py build --model-path "D:\embedding_models\bge-m3" --device cuda

2.搜索：加载索引和语料 → 加载同一个模型 → 对问题用相同模型进行编码 → search → 找回文本
python -X utf8 practice/dense_disk_index.py search --device cuda --query "What do allocated and reserved GPU memory represent?"

"""

if args.mode == "build":
    if not args.model_path:
        parser.error("build 需要 --model-path")
    if args.index_dir.exists():
        parser.error("目标目录已经存在；请复用它查询，或选择新的 --index-dir")

    corpus_path = project_root / "data/corpus/cuda_memory_pytorch_2_14.jsonl"
    corpus_bytes = corpus_path.read_bytes()
    records = [json.loads(line) for line in corpus_bytes.decode("utf-8").splitlines()
                if line.strip()]
    model_path = str(Path(args.model_path).resolve())
    model = load_model(model_path, 512)
    documents = model.encode(
        [record["contents"] for record in records],
        batch_size=8, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )

# 建立索引
    documents = np.ascontiguousarray(documents, dtype=np.float32)
    index = faiss.IndexFlatIP(documents.shape[1])
    index.add(documents)

    args.index_dir.mkdir(parents=True)
    # 先把索引序列化为字节，再由 Path 写文件，以支持当前含中文的项目路径。
    (args.index_dir / "index.faiss").write_bytes(faiss.serialize_index(index).tobytes())
    # 保存相同顺序的完整语料：FAISS 的位置编号才能找回对应文本和来源。
    (args.index_dir / "corpus.jsonl").write_bytes(corpus_bytes)
    config = {
        "model_path": model_path,
        "max_seq_length": 512,
        "normalize_embeddings": True,
        "dimension": index.d,
        "count": index.ntotal,
        "corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
    }
    (args.index_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"Built: {index.ntotal} documents, dimension={index.d}")
    print(f"Saved: {args.index_dir}")

else:
    if not args.query or not args.query.strip():
        parser.error("search 需要非空的 --query")
    config = json.loads((args.index_dir / "config.json").read_text(encoding="utf-8"))
    corpus_bytes = (args.index_dir / "corpus.jsonl").read_bytes()
    if hashlib.sha256(corpus_bytes).hexdigest() != config["corpus_sha256"]:
        raise ValueError("保存的语料副本被改动，请使用匹配的索引与语料。")
    records = [json.loads(line) for line in corpus_bytes.decode("utf-8").splitlines()
                if line.strip()]
    index_bytes = np.frombuffer((args.index_dir / "index.faiss").read_bytes(), dtype=np.uint8)
    index = faiss.deserialize_index(index_bytes)
    if index.ntotal != len(records) or index.d != config["dimension"]:
        raise ValueError("索引数量或维度与保存的信息不匹配。")



    # 查询仍然需要相同的 Embedding 模型，但只编码新问题，不再编码文档。
    model = load_model(config["model_path"], config["max_seq_length"])
    
    queries = model.encode(
        [args.query], normalize_embeddings=config["normalize_embeddings"],
        convert_to_numpy=True, show_progress_bar=False,
    )


    queries = np.ascontiguousarray(queries, dtype=np.float32)
    scores, indices = index.search(queries, min(3, index.ntotal))
    print("加载内容：\n")
    print(f"Loaded: {index.ntotal} documents, dimension={index.d}")
    print(f"Query: {args.query}")
    print("检索到的top-3\n")
    for rank, (position, score) in enumerate(zip(indices[0], scores[0]), start=1):
        record = records[int(position)]
        print(f"{rank}. {record['id']}  score={float(score):.4f}")
        print(f"   source_id={record['source_id']}")
        print(f"   {record['contents']}")
