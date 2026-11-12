"""按主题采集公开 Issue 原始快照；缓存复用、限速与有限退避，不生成评价标签。"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import requests


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pytorch_docs_issue_collection_v3.json")
    args = parser.parse_args()
    config = json.loads((root / args.config).read_text(encoding="utf-8"))
    folder = root / config["cache_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "DevTrace-RAG/0.1", "Accept": "application/vnd.github+json"})
    catalog = []
    try:
        for topic, expression in config["topics"].items():
            path = folder / f"{topic}.json"
            query = f"repo:pytorch/pytorch is:issue created:<{config['created_before']} {expression}"
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("_collection", {}).get("query") != query:
                    raise ValueError(f"缓存查询与配置不同：{topic}")
            else:
                for attempt in range(3):
                    response = session.get("https://api.github.com/search/issues", params={
                        "q": query, "per_page": config["per_page"], "sort": "comments", "order": "desc",
                    }, timeout=40)
                    if response.status_code not in {403, 429}:
                        response.raise_for_status()
                        break
                    # 只对明确的限流响应退避；长等待留到下一次复用缓存续采。
                    limited = response.headers.get("X-RateLimit-Remaining") == "0" or "rate limit" in response.text.lower()
                    if not limited or attempt == 2:
                        response.raise_for_status()
                    wait = max(1, int(response.headers.get("Retry-After", "0")),
                               int(response.headers.get("X-RateLimit-Reset", "0")) - int(time.time()) + 1)
                    if wait > 55:
                        raise RuntimeError(f"GitHub 限流需等待 {wait} 秒；已保留成功缓存，稍后重运行续采。")
                    print(f"限流：{topic}，等待 {wait} 秒后重试。", flush=True)
                    time.sleep(wait)
                data = response.json()
                data["_collection"] = {"query": query, "endpoint": response.url,
                    "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                    "response_sha256": hashlib.sha256(response.content).hexdigest(),
                    "rate_limit_remaining": response.headers.get("X-RateLimit-Remaining")}
                path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                time.sleep(max(7, config["request_interval_seconds"]))
            items = [{"topic": topic, "number": row["number"], "title": row["title"],
                      "url": row["html_url"], "snapshot_file": path.relative_to(root).as_posix()}
                     for row in data["items"]]
            catalog.extend(items)
            print(topic, f"{len(items)} candidates", [(row["number"], row["title"]) for row in items[:3]], flush=True)
    finally:
        session.close()
        (folder / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
