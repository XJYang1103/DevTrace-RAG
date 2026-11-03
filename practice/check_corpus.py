"""练习：检查来源清单与检索语料的 JSONL 格式和关联。"""

import json
from pathlib import Path


# __file__ 是py文件的位置

# DevTrace-RAG/                 ← parents[1]
# └─ practice/                  ← parents[0]
#    └─ check_corpus.py         ← __file__
project_root = Path(__file__).resolve().parents[1]
source_path = project_root / "data" / "sources" / "cuda_memory_sources.jsonl"
corpus_path = project_root / "data" / "corpus" / "cuda_memory_pytorch_2_14.jsonl"


def read_jsonl(path):
    """逐行读 JSONL；出错时指出文件和行号。"""
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error: #json语法错误
                raise ValueError(f"{path.name} 第 {line_number} 行不是有效 JSON") from error

# {"id": "001"} 叫 object，解析到 Python 后是 dict；
# ["001"]       叫 array，解析后是 list。
            if not isinstance(record, dict):
                raise ValueError(f"{path.name} 第 {line_number} 行应是 JSON 对象")
            records.append(record)
    return records

# 由字典组成的列表--> JSONL:[{..json..},
#                          {..json..}
#                               .... ]
sources = read_jsonl(source_path) 
corpus = read_jsonl(corpus_path)

#用字典累计来源文档被统计的次数
source_map={}
for chunk in corpus:
    #打印每个语料的来源文档
    sourceid=chunk["source_id"]
    print(sourceid)

    if sourceid not in source_map:
        source_map[sourceid]=0
    source_map[sourceid]+=1

print(source_map)

# 来源 ID 相当于来源清单的主键，不能空缺或重复。
source_ids = set()
for source in sources:
    source_id = source.get("source_id")
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("来源记录缺少非空的 source_id")
    if source_id in source_ids:
        raise ValueError(f"重复的来源 ID：{source_id}")
    source_ids.add(source_id)

# 每条语料都要有唯一 ID、可检索正文，并能找到对应来源。
chunk_ids = set()
for chunk in corpus:
    chunk_id = chunk.get("id")
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError("语料记录缺少非空的 id")
    if chunk_id in chunk_ids:
        raise ValueError(f"重复的片段 ID：{chunk_id}")
    chunk_ids.add(chunk_id)

    contents = chunk.get("contents")
    if not isinstance(contents, str) or not contents.strip():
        raise ValueError(f"{chunk_id} 缺少非空的 contents")
    if chunk.get("source_id") not in source_ids:
        raise ValueError(f"{chunk_id} 的 source_id 在来源清单中找不到")

print(f"检查通过：{len(sources)} 条来源，{len(corpus)} 条语料片段")
