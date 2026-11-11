"""固定来源采集 → 正文提取 → 标题分组 → 分块去重；不改变旧语料或评价集。"""

import argparse
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import requests


USER_AGENT = "DevTrace-RAG/0.1 (local documentation research)"
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
SKIP_TAGS = {"script", "style", "nav", "aside", "footer", "header"}
SKIP_CLASSES = {"headerlink", "date-info-last-verified", "date-info-last-updated", "copybtn", "feedback-container"}


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values), encoding="utf-8")


@dataclass
class Node:
    tag: str
    attrs: dict = field(default_factory=dict)
    children: list = field(default_factory=list)

    def text(self):
        if self.tag in SKIP_TAGS or SKIP_CLASSES & set(self.attrs.get("class", "").split()):
            return ""
        if self.tag == "br":
            return "\n"
        return "".join(child.text() if isinstance(child, Node) else child for child in self.children)


class DocumentParser(HTMLParser):
    """用标准库建立轻量 HTML 树，不依赖 BeautifulSoup。"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, dict(attrs))
        self.stack[-1].children.append(node)
        if tag not in VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                break

    def handle_data(self, value):
        self.stack[-1].children.append(value)


def descendants(node):
    yield node
    for child in node.children:
        if isinstance(child, Node):
            yield from descendants(child)


def clean_text(value):
    return re.sub(r"\s+", " ", value).strip()


def extract_sections(html):
    parser = DocumentParser()
    parser.feed(html)
    article = next((node for node in descendants(parser.root)
                    if node.tag == "article" and "bd-article" in node.attrs.get("class", "").split()), None)
    if article is None:
        raise ValueError("未找到 PyTorch 正文 article.bd-article，拒绝退回抓取整页导航")
    sections, headings = [], []
    current = None

    def visit(node, anchor=""):
        nonlocal current
        if node.tag in SKIP_TAGS or SKIP_CLASSES & set(node.attrs.get("class", "").split()):
            return
        if node.tag == "section":
            anchor = node.attrs.get("id", anchor)
        if re.fullmatch(r"h[1-6]", node.tag):
            title = clean_text(node.text())
            if title:
                level = int(node.tag[1])
                while headings and headings[-1][0] >= level:
                    headings.pop()
                headings.append((level, title))
                current = {"heading_path": [title for _, title in headings], "anchor": anchor, "blocks": []}
                sections.append(current)
            return
        if node.tag == "li" and any(child.tag == "pre" for child in descendants(node)):
            # 列表中嵌套代码时分别提取，避免把缩进代码压成一行。
            for child in node.children:
                if isinstance(child, Node):
                    visit(child, anchor)
                elif child.strip() and current is not None:
                    current["blocks"].append({"kind": "text", "text": clean_text(child)})
            return
        if node.tag in {"p", "pre", "li", "dt", "tr"}:
            value = node.text()
            value = value.strip("\n") if node.tag == "pre" else clean_text(value)
            if value.strip() and current is not None:
                current["blocks"].append({"kind": "code" if node.tag == "pre" else "text", "text": value})
            return
        for child in node.children:
            if isinstance(child, Node):
                visit(child, anchor)

    visit(article)
    title = next((section["heading_path"][0] for section in sections if section["heading_path"]), "")
    if not title:
        raise ValueError("正文缺少标题")
    return title, [section for section in sections if section["blocks"]]


def split_large_block(block, max_words):
    """优先保持代码行和句子完整；单个超长单元才按词切开，并记录切分状态。"""
    text = block["text"]
    if len(text.split()) <= max_words:
        return [{**block, "split": False}]
    units = text.splitlines() if block["kind"] == "code" else re.split(r"(?<=[.!?])\s+", text)
    pieces, pending = [], []
    separator = "\n" if block["kind"] == "code" else " "
    for unit in units:
        if len(unit.split()) > max_words:
            if pending:
                pieces.append(separator.join(pending))
                pending = []
            words = unit.split()
            pieces.extend(" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words))
        elif len(separator.join(pending + [unit]).split()) > max_words:
            pieces.append(separator.join(pending))
            pending = [unit]
        else:
            pending.append(unit)
    if pending:
        pieces.append(separator.join(pending))
    return [{"kind": block["kind"], "text": piece, "split": True} for piece in pieces if piece.strip()]


def chunk_section(section, max_words, overlap_words):
    chunks, pending = [], []
    for block in section["blocks"]:
        for piece in split_large_block(block, max_words):
            size = sum(len(p["text"].split()) for p in pending) + len(piece["text"].split())
            if pending and size > max_words:
                chunks.append(pending)
                # 只重叠完整的短正文块，不复制半段代码，也不跨标题重叠。
                overlap, used = [], 0
                for previous in reversed(pending):
                    count = len(previous["text"].split())
                    if previous["kind"] == "code" or used + count > overlap_words:
                        break
                    overlap.insert(0, previous)
                    used += count
                pending = overlap if used + len(piece["text"].split()) <= max_words else []
            pending.append(piece)
    if pending:
        chunks.append(pending)
    for index, blocks in enumerate(chunks):
        body = "\n\n".join(("```\n" + p["text"] + "\n```") if p["kind"] == "code" else p["text"] for p in blocks)
        yield {"body": body, "body_words": sum(len(p["text"].split()) for p in blocks),
               "section_chunk_index": index, "has_code": any(p["kind"] == "code" for p in blocks),
               "contains_split_block": any(p["split"] for p in blocks)}


def validate_url(url, version):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "docs.pytorch.org" or not parsed.path.startswith(f"/docs/{version}/"):
        raise ValueError(f"URL 不在固定版本的官方文档范围内：{url}")


def load_page(session, url, cache_dir, settings, offline):
    key = sha256(url.encode())[:24]
    html_path, meta_path = cache_dir / f"{key}.html", cache_dir / f"{key}.json"
    if html_path.exists() and meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        raw = html_path.read_bytes()
        if metadata["url"] != url or metadata["sha256"] != sha256(raw):
            raise ValueError("缓存 URL 或内容指纹不匹配")
        return raw.decode("utf-8"), metadata, "cache"
    if offline:
        raise FileNotFoundError(f"离线缓存缺失：{url}")
    with session.get(url, timeout=settings["request_timeout_seconds"], stream=True) as response:
        response.raise_for_status()
        validate_url(response.url, settings["version"])
        if "html" not in response.headers.get("Content-Type", "").lower():
            raise ValueError("响应不是 HTML")
        raw = bytearray()
        for part in response.iter_content(65536):
            raw.extend(part)
            if len(raw) > settings["max_page_bytes"]:
                raise ValueError("页面超过配置的下载上限")
        raw = bytes(raw)
        metadata = {"url": url, "final_url": response.url, "sha256": sha256(raw), "bytes": len(raw),
                    "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                    "etag": response.headers.get("ETag"), "last_modified": response.headers.get("Last-Modified"),
                    "cache_file": html_path.name}
    cache_dir.mkdir(parents=True, exist_ok=True)
    html_path.write_bytes(raw)
    write_json(meta_path, metadata)
    return raw.decode("utf-8"), metadata, "network"


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/ingest_pytorch_v1.json")
    parser.add_argument("--offline", action="store_true", help="只使用已有原始 HTML 缓存")

    
    args = parser.parse_args()
    settings = json.loads((root / args.config).read_text(encoding="utf-8"))
    if not 0 <= settings["overlap_words"] < settings["body_max_words"]:
        raise ValueError("重叠长度必须小于正文块长度")
    cache_dir = root / settings["cache_dir"]
    outputs = [root / settings[key] for key in ["output_corpus", "output_sources", "output_report"]]
    if any(path.exists() for path in outputs):
        parser.error("目标输出已存在，请阅读已有产物；另一次实验请使用新输出配置。原始缓存可复用。")
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    robot_path = cache_dir / "robots.txt"
    robots = RobotFileParser("https://docs.pytorch.org/robots.txt")
    if robot_path.exists():
        robots.parse(robot_path.read_text(encoding="utf-8").splitlines())
    elif not args.offline:
        response = session.get(robots.url, timeout=settings["request_timeout_seconds"])
        if response.status_code == 404:
            robot_text = "User-agent: *\nDisallow:\n"
        else:
            response.raise_for_status()
            robot_text = response.text
        cache_dir.mkdir(parents=True, exist_ok=True)
        robot_path.write_text(robot_text, encoding="utf-8")
        robots.parse(robot_text.splitlines())
    else:
        raise FileNotFoundError("离线模式缺少首次采集时的 robots 缓存")

    records, sources, failures, duplicates, counts = [], [], [], [], Counter()
    seen_bodies, seen_sources = {}, set()
    for page in settings["pages"]:
        url = f"https://docs.pytorch.org/docs/{settings['version']}/{page['path']}"
        source_id = page["source_id"]
        try:
            validate_url(url, settings["version"])
            if source_id in seen_sources:
                raise ValueError("重复 source_id")
            seen_sources.add(source_id)
            if not robots.can_fetch(USER_AGENT, url):
                raise ValueError("robots 禁止采集此页面")
            html, metadata, origin = load_page(session, url, cache_dir, settings, args.offline)
            title, sections = extract_sections(html)
            page_count = 0
            for section in sections:
                for chunk in chunk_section(section, settings["body_max_words"], settings["overlap_words"]):
                    if chunk["body_words"] < 5:
                        counts["tiny_chunks_skipped"] += 1
                        continue
                    normalized = clean_text(chunk["body"])
                    fingerprint = sha256(normalized.encode())
                    location = {"source_id": source_id, "url": url + ("#" + section["anchor"] if section["anchor"] else ""),
                                "heading_path": section["heading_path"], "section_chunk_index": chunk["section_chunk_index"]}
                    if fingerprint in seen_bodies:
                        original = seen_bodies[fingerprint]
                        original.setdefault("duplicate_locations", []).append(location)
                        duplicates.append({"kept_id": original["id"], **location})
                        continue
                    contents = " > ".join(section["heading_path"]) + "\n" + chunk["body"]
                    record = {"id": f"{source_id}-{sha256(contents.encode())[:16]}", "contents": contents,
                              **location, "software": "PyTorch", "software_version": settings["version"],
                              "document_title": title, "content_kind": "extracted_official_documentation",
                              "source_sha256": metadata["sha256"], "content_sha256": sha256(contents.encode()),
                              "body_words": chunk["body_words"], "has_code": chunk["has_code"],
                              "contains_split_block": chunk["contains_split_block"],
                              "license_status": "not_verified_local_use_no_public_export"}
                    records.append(record)
                    seen_bodies[fingerprint] = record
                    page_count += 1
            if page_count == 0 and not sections:
                raise ValueError("没有可用正文段落")
            sources.append({"source_id": source_id, "url": url, "title": title, "source_type": "official_documentation",
                            "version": settings["version"], "language": "en", "content_kind": "html_extraction",
                            "license_status": "not_verified_local_use_no_public_export", "chunk_count": page_count,
                            "section_count": len(sections), "cache_origin": origin, **metadata})
            counts[origin] += 1
            print(f"[{len(sources)}/{len(settings['pages'])}] {source_id}: sections={len(sections)}, chunks={page_count}, {origin}", flush=True)
            if origin == "network":
                time.sleep(settings["request_interval_seconds"])
        except (requests.RequestException, ValueError, OSError, UnicodeError) as error:
            failures.append({"source_id": source_id, "url": url, "error_type": type(error).__name__, "error": str(error)})
            print(f"FAILED {source_id}: {type(error).__name__}: {error}", flush=True)

    session.close()
    ids = {record["id"] for record in records}
    source_ids = {source["source_id"] for source in sources}
    if not records or len(ids) != len(records) or any(record["source_id"] not in source_ids for record in records):
        raise ValueError("语料为空、ID 冲突或来源关联失效，未写出语料")
    if any(record["body_words"] > settings["body_max_words"] for record in records):
        raise ValueError("正文块超过配置上限")
    write_jsonl(outputs[0], records)
    write_jsonl(outputs[1], sources)
    write_json(outputs[2], {"status": "complete" if not failures else "partial_with_failures",
               "requested_pages": len(settings["pages"]), "successful_pages": len(sources), "failed_pages": len(failures),
               "chunk_count": len(records), "duplicates_removed": len(duplicates), "duplicates": duplicates,
               "fetch_counts": dict(counts), "failures": failures,
               "chunk_words": {"min": min(r["body_words"] for r in records), "max": max(r["body_words"] for r in records),
                               "mean": round(sum(r["body_words"] for r in records) / len(records), 1)},
               "chunks_with_code": sum(r["has_code"] for r in records),
               "chunks_with_split_blocks": sum(r["contains_split_block"] for r in records),
               "config": settings, "offline": args.offline,
               "config_sha256": sha256((root / args.config).read_bytes()), "script_sha256": sha256(Path(__file__).read_bytes()),
               "output_sha256": {str(path.relative_to(root)): sha256(path.read_bytes()) for path in outputs[:2]},
               "review_status": "machine_checks_passed_not_query_evidence_annotation",
               "notes": ["word counts are whitespace words, not model tokens", "raw and extracted full text remains local",
                         "exact body deduplication only; no semantic deduplication", "old corpora, indexes and evaluation files are unchanged"]})
    print(f"Saved {len(records)} chunks from {len(sources)} pages; failures={len(failures)}, duplicates={len(duplicates)}")
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
