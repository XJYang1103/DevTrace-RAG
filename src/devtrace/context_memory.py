"""有来源的有限排错状态与按ID回查；历史摘要不是官方证据。"""

from copy import deepcopy
import json
from pathlib import Path


def prompt_memory(memory):
    return {"turn_count":memory.get("turn_count",0),"facts":memory.get("facts",{}),
        "evidence_catalog":memory.get("evidence_catalog",[])}


def update_memory(previous, query, rewrite, output_path=None, documents=None):
    memory = {} if rewrite.get("reset_task") else deepcopy(previous or {})
    memory.setdefault("facts",{})
    memory.setdefault("records",[])
    memory.setdefault("evidence_catalog",[])
    turn = (previous or {}).get("turn_count",0)+1
    for observation in rewrite.get("task_updates",[]):
        kind,quote=observation["kind"],observation["quote"]
        if not quote.strip() or quote not in query:
            continue
        items=memory["facts"].setdefault(kind,[])
        if kind in {"goal","symptom","code"}:items.clear()
        if not any(item["quote"]==quote for item in items):items.append({"quote":quote,"turn":turn})
        memory["facts"][kind]=items[-(3 if kind in {"attempt","constraint"} else 1):]
    if output_path:
        memory["records"].append({"turn":turn,"path":str(Path(output_path).resolve())})
        memory["records"]=memory["records"][-20:]
    for document in documents or []:
        memory["evidence_catalog"]=[item for item in memory["evidence_catalog"] if item["id"]!=document["id"]]
        memory["evidence_catalog"].append({"id":document["id"],
            "title":" > ".join(document.get("heading_path",[])) or document.get("document_title", ""),
            "version":document.get("software_version","unknown"),"turn":turn})
    memory["evidence_catalog"]=memory["evidence_catalog"][-12:]
    memory["turn_count"]=turn
    memory["policy"]="bounded_user_quotes_and_evidence_ids_v1"
    return memory


def recall(memory, decision, corpus):
    allowed={item["id"] for item in memory.get("evidence_catalog",[])}
    documents=[corpus[item] for item in decision.get("recall_evidence_ids",[])[:2] if item in allowed and item in corpus]
    records={item["turn"]:item["path"] for item in memory.get("records",[])}
    excerpts=[]
    for turn in decision.get("recall_turns",[])[:2]:
        if turn not in records:continue
        path=Path(records[turn])
        if path.is_file():
            record=json.loads(path.read_text(encoding="utf-8"))
            excerpts.append({"turn":turn,"user_query":record["query"]})
    return documents,excerpts
