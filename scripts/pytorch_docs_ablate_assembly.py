"""复用开发候选与分数，对证据组装规则做消融；不重跑检索、模型或测试。"""

from collections import Counter
import json
from pathlib import Path
import sys

from pytorch_docs_prepare_chunking import normalize,read_jsonl,write_jsonl

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    from transformers import AutoTokenizer
    from devtrace.retrieval.evidence import EvidenceAssembler
    local=json.loads((ROOT/'configs/local_models.json').read_text(encoding='utf-8'))
    tokenizer=AutoTokenizer.from_pretrained(local['embedding_model_path'],local_files_only=True,trust_remote_code=False)
    corpus=read_jsonl(ROOT/'data/corpus/pytorch_docs_corpus_v4.jsonl')
    assembler=EvidenceAssembler(corpus,tokenizer)
    records=read_jsonl(ROOT/'results/pytorch_docs_release_v1/development/retrieval.jsonl')
    review=json.loads((ROOT/'data/eval/pytorch_docs_chunking_review_v1.json').read_text(encoding='utf-8'))
    reviewed={q['id']:q for q in review['cases']}
    policies={'seed3':dict(use_references=False,use_neighbors=False,fill_ranked=False),
        'ranked6':dict(use_references=False,use_neighbors=False,fill_ranked=True),
        'reference_then_ranked6':dict(use_references=True,use_neighbors=False,fill_ranked=True),
        'neighbor_then_ranked6':dict(use_references=False,use_neighbors=True,fill_ranked=True),
        'current6':dict(use_references=True,use_neighbors=True,fill_ranked=True)}
    rows=[]
    for record in records:
        q=record['question']
        if not q['gold_chunk_ids']:continue
        row={'question_id':q['id'],'query':q['query'],'policies':{}}
        groups=q.get('sufficient_evidence_sets') or [q['gold_chunk_ids']]
        for name,flags in policies.items():
            documents,decision=assembler.assemble(q['query'],record['reranking']['candidates'],**flags)
            ids={d['id'] for d in documents}
            facts=None
            if q['id'] in reviewed:
                texts=[normalize(d['contents']) for d in documents]
                facts=float(all(any(normalize(review['units'][unit]) in text for text in texts) for unit in reviewed[q['id']]['required']))
            row['policies'][name]={'document_ids':[d['id'] for d in documents],
                'complete_evidence':float(any(set(group)<=ids for group in groups)),
                'reviewed_fact_complete':facts,'tokens':decision['used_document_tokens'],'documents':len(documents),
                'decisions':decision['decisions']}
            if name=='current6':
                assert row['policies'][name]['document_ids']==[d['id'] for d in record['context_documents']], 'Default assembly changed unexpectedly'
        rows.append(row)
    out=ROOT/'results/pytorch_docs_assembly_ablation_v1';out.mkdir(parents=True,exist_ok=True)
    write_jsonl(out/'cases.jsonl',rows)
    summary={'scope':'existing development candidates only, labels assistant reviewed, no new models/test',
        'questions':len(rows),'fact_reviewed_queries':len(reviewed),'same_candidates_and_seed_order':True,'max_documents':6,'token_budget':4096,'policies':{}}
    for name in policies:
        values=[r['policies'][name] for r in rows];facts=[v['reviewed_fact_complete'] for v in values if v['reviewed_fact_complete'] is not None]
        summary['policies'][name]={'complete_evidence':sum(v['complete_evidence'] for v in values)/len(values),
            'complete_count':sum(v['complete_evidence'] for v in values),
            'reviewed_fact_complete':sum(facts)/len(facts),'mean_documents':sum(v['documents'] for v in values)/len(values),
            'mean_tokens':sum(v['tokens'] for v in values)/len(values)}
    paired=[]
    for row in rows:
        left=row['policies']['ranked6'];right=row['policies']['current6']
        if left['complete_evidence']!=right['complete_evidence']:
            paired.append({'question_id':row['question_id'],'query':row['query'],'ranked6':left,'current6':right})
    write_jsonl(out/'ranked_vs_current_changes.jsonl',paired)
    summary['ranked6_vs_current6']={'ranked6_better':sum(r['ranked6']['complete_evidence']>r['current6']['complete_evidence'] for r in paired),
        'current6_better':sum(r['current6']['complete_evidence']>r['ranked6']['complete_evidence'] for r in paired)}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
