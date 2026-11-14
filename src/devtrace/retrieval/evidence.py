"""按正文显式参考与章节边界补充证据；不读取问题标签，不改写或截断正文。"""

from collections import defaultdict
import re


def normalized(value):
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


class EvidenceAssembler:
    def __init__(self, corpus, tokenizer):
        self.corpus = corpus
        self.tokenizer = tokenizer
        self.by_id = {document["id"]: document for document in corpus}
        self.headings = defaultdict(list)
        self.sections = defaultdict(list)
        self.positions = {document["id"]: index for index, document in enumerate(corpus)}
        self.lengths = {}
        for document in corpus:
            path = document.get("heading_path", [])
            if path:
                self.headings[normalized(path[-1])].append(document)
                self.headings[normalized(path[-1].split(".")[-1])].append(document)
            self.sections[(document["source_id"], tuple(path))].append(document)

    def length(self, document):
        chunk_id = document["id"]
        if chunk_id not in self.lengths:
            self.lengths[chunk_id] = len(self.tokenizer(document["contents"], truncation=False)["input_ids"])
        return self.lengths[chunk_id]

    def assemble(self, query, ranked, seed_count=3, max_documents=6, token_budget=4096,
                 use_references=True, use_neighbors=True, fill_ranked=True):
        selected, decisions, seen = [], [], set()
        used = 0

        def append(document, reason):
            nonlocal used
            if document["id"] in seen or len(selected) >= max_documents:
                return
            size = self.length(document)
            if used + size > token_budget:
                decisions.append({"id": document["id"], "reason": reason, "accepted": False, "tokens": size})
                return
            selected.append(document)
            seen.add(document["id"])
            used += size
            decisions.append({"id": document["id"], "reason": reason, "accepted": True, "tokens": size})

        seeds = [self.by_id[document["id"]] for document in ranked[:seed_count]]
        for document in seeds:
            append(document, "reranker_seed")
        references = []
        for seed in seeds:
            for match in re.finditer(r"\b[Ss]ee\s+([A-Za-z][A-Za-z0-9_(). /-]{2,70}?)(?:\s+for\b|\s+section\b|[\n.](?:\s|$))", seed["contents"]):
                for document in self.headings.get(normalized(match.group(1)), []):
                    if document.get("software_version") == seed.get("software_version"):
                        references.append(document)
        query_terms = set(re.findall(r"[a-z][a-z0-9_]+", query.lower()))
        references.sort(key=lambda doc: (-len(query_terms & set(re.findall(r"[a-z][a-z0-9_]+", doc["contents"].lower()))), self.positions[doc["id"]]))
        for document in references if use_references else []:
            append(document, "explicit_document_reference")
        for seed in seeds if use_neighbors else []:
            key = (seed["source_id"], tuple(seed.get("heading_path", [])))
            neighbors = sorted(self.sections[key], key=lambda doc: abs(self.positions[doc["id"]] - self.positions[seed["id"]]))
            for document in neighbors:
                if abs(document.get("section_chunk_index", 0) - seed.get("section_chunk_index", 0)) <= 1:
                    append(document, "adjacent_chunk_same_section")
        for document in ranked[seed_count:] if fill_ranked else []:
            append(self.by_id[document["id"]], "additional_ranked_candidate")
        return selected, {"seed_count": seed_count, "document_limit": max_documents,
            "token_budget": token_budget, "used_document_tokens": used, "document_count": len(selected),
            "policy": "seeds_then_ranked_candidates" if not use_references and not use_neighbors else "seeds_then_explicit_references_then_same_section_then_ranked_candidates",
            "decisions": decisions, "body_truncated": False,
            "enabled": {"references": use_references, "neighbors": use_neighbors, "fill_ranked": fill_ranked}}
