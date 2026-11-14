"""从缓存原文生成固定token切片和开发证据锚点；不下载网页、不编码建索引。"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from ingest_pytorch_docs import extract_sections

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows),encoding="utf-8")


def normalize(text):
    return re.sub(r"\s+", " ",text.replace("```", " ")).strip()


def normalized_offsets(text):
    tokens = list(re.finditer(r"\S+", text.replace("```", "   ")))
    normalized, positions = [], []
    for token in tokens:
        if normalized:
            normalized.append(" ")
            positions.append(token.start())
        normalized.append(token.group())
        positions.extend(range(token.start(), token.end()))
    return "".join(normalized), positions


def main():
    from transformers import AutoTokenizer
    config = json.loads((ROOT / "configs/pytorch_docs_chunking_config_v1.json").read_text(encoding="utf-8"))
    local = json.loads((ROOT / "configs/local_models.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(local["embedding_model_path"],local_files_only=True,trust_remote_code=False)
    sources = read_jsonl(ROOT / config["sources"])
    corpus = {row["id"]:row for row in read_jsonl(ROOT/config["corpus"])}
    questions = read_jsonl(ROOT / config["evaluation"])
    cache = {}
    for path in (ROOT / "data/raw").rglob("*.html"):
        cache.setdefault(path.name,[]).append(path)
    pages, records, missing, page_manifest = {}, [], [], []
    for source in sources:
        paths = cache.get(source.get("cache_file", ""),[])
        path = next((p for p in paths if hashlib.sha256(p.read_bytes()).hexdigest()==source["sha256"]),None)
        if path is None:
            missing.append(source["source_id"])
            continue
        title, sections = extract_sections(path.read_text(encoding="utf-8"))
        parts, locations, cursor = [], [], 0
        for section in sections:
            heading = " > ".join(section["heading_path"])
            body = "\n\n".join(("```\n"+block["text"]+"\n```") if block["kind"]=="code" else block["text"] for block in section["blocks"])
            normalized_body, positions = normalized_offsets(body)
            text = heading+"\n"+body
            locations.append({"heading_path":section["heading_path"],"body_start":cursor+len(heading)+1,
                "body":normalized_body,"positions":positions,"anchor":section["anchor"]})
            parts.append(text)
            cursor += len(text)+2
        text = "\n\n".join(parts)
        offsets = tokenizer(text,add_special_tokens=False,truncation=False,return_offsets_mapping=True)["offset_mapping"]
        page_records=[]
        for position,start in enumerate(range(0,len(offsets),config["window_tokens"]-config["overlap_tokens"])):
            stop=min(start+config["window_tokens"],len(offsets))
            char_start,char_end=offsets[start][0],offsets[stop-1][1]
            body=text[char_start:char_end]
            chunk_id=source["source_id"]+"-fixed-"+hashlib.sha256(body.encode()).hexdigest()[:16]
            row={"id":chunk_id,"contents":body,"source_id":source["source_id"],"url":source["url"],
                "software":"PyTorch","software_version":source["version"],"document_title":title,
                "source_sha256":source["sha256"],"page_char_start":char_start,"page_char_end":char_end,
                "page_chunk_index":position,"window_token_count":stop-start,"content_kind":"fixed_token_window_from_cached_official_text",
                "license_status":source.get("license_status"),"strategy":"fixed_512_overlap_64"}
            records.append(row);page_records.append(row)
            if stop==len(offsets):
                break
        pages[source["source_id"]]={"text":text,"locations":locations,"records":page_records}
        page_manifest.append({"source_id":source["source_id"],"cache_path":path.relative_to(ROOT).as_posix(),
            "source_sha256":source["sha256"],"canonical_sha256":hashlib.sha256(text.encode()).hexdigest(),"chunks":len(page_records)})
    anchors=[]
    for question in questions:
        evidence=[]
        for chunk_id in question["gold_chunk_ids"]:
            chunk=corpus[chunk_id]; page=pages.get(chunk["source_id"])
            needle=normalize(chunk["contents"].split("\n",1)[-1])
            matches=[]
            if page:
                for location in page["locations"]:
                    if location["heading_path"]==chunk["heading_path"]:
                        index=location["body"].find(needle)
                        if index>=0:
                            a=location["body_start"]+location["positions"][index]
                            b=location["body_start"]+location["positions"][index+len(needle)-1]+1
                            matches.append({"start":a,"end":b,"overlapping_fixed_chunks":[row["id"] for row in page["records"]
                                if row["page_char_start"]<b and row["page_char_end"]>a]})
            evidence.append({"old_chunk_id":chunk_id,"source_id":chunk["source_id"],"heading_path":chunk["heading_path"],
                "original_body":needle,"matches":matches,"status":"located_requires_semantic_reassociation" if matches else "unresolved_requires_review"})
        anchors.append({"question_id":question["id"],"query":question["query"],"old_sufficient_evidence_sets":question.get("sufficient_evidence_sets"),
            "evidence":evidence,"annotation_status":"anchor_candidates_not_new_gold_labels"})
    write_jsonl(ROOT/config["output_corpus"],records)
    write_jsonl(ROOT/config["output_anchors"],anchors)
    out=ROOT/config["output_dir"];out.mkdir(parents=True,exist_ok=True)
    write_jsonl(out/"pages.jsonl",page_manifest)
    summary={"status":"prepared_not_indexed_or_retrieval_evaluated","pages":len(pages),"missing_cache_sources":missing,
        "fixed_chunks":len(records),"original_chunks":len(corpus),"development_questions":len(questions),
        "evidence_units":sum(len(row["evidence"]) for row in anchors),
        "anchor_status":dict(Counter(item["status"] for row in anchors for item in row["evidence"])),
        "config":config,"no_new_gold_labels":True,"test_used":False}
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({key:value for key,value in summary.items() if key!="config"},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
