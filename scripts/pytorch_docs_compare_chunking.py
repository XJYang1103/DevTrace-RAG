"""同源同预算切片对照：准备、证据关联、独立索引、检索和重排；不读取测试。"""

import argparse
from collections import Counter
import gc
import hashlib
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter

from ingest_pytorch_docs import extract_sections, split_large_block
from pytorch_docs_prepare_chunking import normalize, normalized_offsets, read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def token_length(tokenizer, text):
    return len(tokenizer(text,add_special_tokens=False,truncation=False,verbose=False)['input_ids'])


def structured(section, tokenizer, limit, overlap):
    prefix=' > '.join(section['heading_path'])+'\n'
    pending=[]
    for block in section['blocks']:
        for piece in split_large_block(block,180):
            text=('```\n'+piece['text']+'\n```') if piece['kind']=='code' else piece['text']
            if token_length(tokenizer,prefix+text)>limit:
                if pending:
                    yield prefix+'\n\n'.join(x[0] for x in pending)
                    pending=[]
                offsets=tokenizer(text,add_special_tokens=False,truncation=False,return_offsets_mapping=True,verbose=False)['offset_mapping']
                width=max(32,limit-token_length(tokenizer,prefix)-8)
                for start in range(0,len(offsets),width):
                    end=min(start+width,len(offsets))
                    yield prefix+text[offsets[start][0]:offsets[end-1][1]]
                continue
            if pending and token_length(tokenizer,prefix+'\n\n'.join(x[0] for x in pending+[ (text,piece['kind']) ]))>limit:
                yield prefix+'\n\n'.join(x[0] for x in pending)
                retained=[]
                for previous in reversed(pending):
                    if previous[1]=='code' or token_length(tokenizer,'\n\n'.join(x[0] for x in [previous]+retained))>overlap:
                        break
                    retained.insert(0,previous)
                pending=retained
                if token_length(tokenizer,prefix+'\n\n'.join(x[0] for x in pending+[(text,piece['kind'])]))>limit:
                    pending=[]
            pending.append((text,piece['kind']))
    if pending:
        yield prefix+'\n\n'.join(x[0] for x in pending)


def prepare(settings,tokenizer,out):
    pages={}; corpora={'fixed':[],'structured':[]}; seen={key:{} for key in corpora}; counts=Counter()
    sources={row['source_id']:row for row in read_jsonl(ROOT/settings['sources'])}
    for manifest in read_jsonl(ROOT/settings['pages']):
        sid=manifest['source_id'];source=sources[sid];path=ROOT/manifest['cache_path']
        raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==source['sha256']
        title,sections=extract_sections(raw.decode('utf-8'))
        parts=[]; locations=[]; cursor=0
        for section in sections:
            heading=' > '.join(section['heading_path'])+'\n'
            body='\n\n'.join(('```\n'+b['text']+'\n```') if b['kind']=='code' else b['text'] for b in section['blocks'])
            normal,positions=normalized_offsets(body)
            locations.append({'section':section,'start':cursor+len(heading),'normal':normal,'positions':positions})
            part=heading+body;parts.append(part);cursor+=len(part)+2
        text='\n\n'.join(parts);pages[sid]=text
        offsets=tokenizer(text,add_special_tokens=False,truncation=False,return_offsets_mapping=True,verbose=False)['offset_mapping']
        generated={'fixed':[],'structured':[]}
        for start in range(0,len(offsets),settings['window_tokens']-settings['overlap_tokens']):
            end=min(start+settings['window_tokens'],len(offsets));a=offsets[start][0];b=offsets[end-1][1]
            generated['fixed'].append((text[a:b],a,b))
            if end==len(offsets):break
        for location in locations:
            for content in structured(location['section'],tokenizer,settings['window_tokens'],settings['overlap_tokens']):
                needle=normalize(content.split('\n',1)[1]);index=location['normal'].find(needle)
                if index<0:raise ValueError(f'Cannot anchor generated structure: {sid}')
                a=location['start']+location['positions'][index];b=location['start']+location['positions'][index+len(needle)-1]+1
                generated['structured'].append((content,a,b))
        for strategy,items in generated.items():
            for content,a,b in items:
                if len(normalize(content).split())<settings['minimum_words']:
                    counts[strategy+'_tiny']+=1;continue
                origin={'source_id':sid,'start':a,'end':b}
                digest=hashlib.sha256(normalize(content).encode()).hexdigest()
                if digest in seen[strategy]:
                    seen[strategy][digest]['origins'].append(origin);counts[strategy+'_duplicates']+=1;continue
                row={'id':strategy+'-'+digest[:20],'contents':content,'source_id':sid,'origins':[origin],
                    'url':source['url'],'software_version':source['version'],'document_title':title,
                    'tokens':token_length(tokenizer,content),'strategy':strategy,'license_status':source.get('license_status')}
                seen[strategy][digest]=row;corpora[strategy].append(row)
    for strategy,records in corpora.items():
        write_jsonl(out/f'{strategy}_corpus.jsonl',records)
    questions={q['id']:q for q in read_jsonl(ROOT/settings['questions']) if q['gold_chunk_ids']}
    anchors={q['question_id']:q for q in read_jsonl(ROOT/settings['anchors'])}
    review=json.loads((ROOT/settings['review']).read_text(encoding='utf-8'))
    reviewed={}
    for case in review['cases']:
        qid=case['id'];units=[]
        for name in case['required']:
            quote=normalize(review['units'][name]);matches=[]
            for old in anchors[qid]['evidence']:
                if quote not in old['original_body']:continue
                sid=old['source_id'];normal,positions=normalized_offsets(pages[sid]);start=normal.find(quote)
                if start>=0:matches.append({'source_id':sid,'start':positions[start],'end':positions[start+len(quote)-1]+1})
            if not matches:raise ValueError(f'Unlocated reviewed quote: {qid}/{name}')
            units.append({'id':name,'quote':quote,'matches':matches})
        reviewed[qid]={'id':qid,'query':questions[qid]['query'],'units':units,'reviewer':'Codex',
            'annotation_status':'assistant_reviewed_necessary_fact_spans_not_exhaustive_relevance','boundary':case.get('boundary')}
    write_jsonl(out/'reviewed_references.jsonl',reviewed.values())
    diagnostics={}
    for qid,q in questions.items():
        diagnostics[qid]={'units':[{'id':e['old_chunk_id'],'matches':[dict(m,source_id=e['source_id']) for m in e['matches']]} for e in anchors[qid]['evidence']],
            'groups':q.get('sufficient_evidence_sets') or [q['gold_chunk_ids']]}
    summary={'pages':len(pages),'scored_development':len(questions),'reviewed_queries':len(reviewed),'policies':settings,
        'corpora':{key:{'chunks':len(rows),'max_tokens':max(r['tokens'] for r in rows),'mean_tokens':sum(r['tokens'] for r in rows)/len(rows)} for key,rows in corpora.items()},'filtered':dict(counts)}
    write_json(out/'preparation.json',summary)
    return corpora,list(questions.values()),reviewed,diagnostics,pages


def covers(documents,unit,pages):
    for target in unit['matches']:
        sid=target['source_id'];a=target['start'];b=target['end'];cursor=a
        ranges=sorted((max(a,o['start']),min(b,o['end'])) for doc in documents for o in doc['origins']
            if o['source_id']==sid and o['start']<b and o['end']>a)
        for left,right in ranges:
            if left>cursor and normalize(pages[sid][cursor:left]):break
            cursor=max(cursor,right)
        if cursor>=b or (cursor>a and not normalize(pages[sid][cursor:b])):return True
    return False


def metrics(documents,reference,pages,budget):
    def score(selected):
        covered={u['id'] for u in reference['units'] if covers(selected,u,pages)}
        groups=reference.get('groups') or [[u['id'] for u in reference['units']]]
        return len(covered)/len(reference['units']),float(any(set(group)<=covered for group in groups))
    result={}
    for k in [3,5,10,20]:
        recall,complete=score(documents[:k]);result[f'unit_coverage_{k}']=recall;result[f'complete_{k}']=complete
    selected=[];used=0
    for document in documents:
        if used+document['tokens']<=budget:
            selected.append(document);used+=document['tokens']
    result['unit_coverage_budget'],result['complete_budget']=score(selected)
    result['budget_documents']=len(selected);result['budget_tokens']=used
    result['first_complete_rr_10']=next((1/k for k in range(1,min(10,len(documents))+1) if score(documents[:k])[1]),0)
    return result


def run(settings,device):
    import numpy as np
    import torch
    import faiss
    import bm25s
    import Stemmer
    from sentence_transformers import SentenceTransformer,CrossEncoder
    from flashrag.retriever.retriever import MultiRetrieverRouter
    from devtrace.retrieval.reranker import rerank_documents
    local=json.loads((ROOT/'configs/local_models.json').read_text(encoding='utf-8'))
    out=ROOT/settings['output_dir'];out.mkdir(parents=True,exist_ok=True)
    model=SentenceTransformer(local['embedding_model_path'],device=device,local_files_only=True,trust_remote_code=False)
    if device=='cuda':model.half()
    model.max_seq_length=settings['encoding_limit']
    corpora,questions,reviewed,diagnostics,pages=prepare(settings,model.tokenizer,out)
    print('PREPARED',json.dumps({k:len(v) for k,v in corpora.items()}),flush=True)
    qvectors=model.encode([q['query'] for q in questions],batch_size=settings['batch_size'],normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
    rankings={};costs={}
    for strategy,records in corpora.items():
        started=perf_counter();folder=ROOT/settings['index_root']/strategy;folder.mkdir(parents=True,exist_ok=True)
        vectors_path=folder/'vectors.npy'
        if vectors_path.exists():vectors=np.load(vectors_path)
        else:
            vectors=model.encode([r['contents'] for r in records],batch_size=settings['batch_size'],normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True)
            np.save(vectors_path,vectors)
        index=faiss.IndexFlatIP(vectors.shape[1]);index.add(np.ascontiguousarray(vectors,dtype=np.float32))
        (folder/'dense.faiss').write_bytes(faiss.serialize_index(index).tobytes())
        write_jsonl(folder/'corpus.jsonl',records)
        write_json(folder/'config.json',{'model_path':local['embedding_model_path'],'count':len(records),'dimension':vectors.shape[1],
            'max_seq_length':settings['encoding_limit'],'normalize_embeddings':True,'corpus_sha256':hashlib.sha256((folder/'corpus.jsonl').read_bytes()).hexdigest()})
        tokenizer=bm25s.tokenization.Tokenizer(stopwords='en',stemmer=Stemmer.Stemmer('english'))
        tokens=tokenizer.tokenize([r['contents'] for r in records],return_as='tuple',show_progress=False)
        bm25=bm25s.BM25(**settings['bm25']);bm25.index(tokens,show_progress=False)
        bm25.save(folder/'bm25');tokenizer.save_vocab(folder/'bm25');tokenizer.save_stopwords(folder/'bm25')
        qtokens=tokenizer.tokenize([q['query'] for q in questions],update_vocab=False,return_as='tuple',show_progress=False)
        dense_scores,dense_ids=index.search(np.ascontiguousarray(qvectors,dtype=np.float32),settings['candidate_depth'])
        rows=[]
        for i,q in enumerate(questions):
            bm_docs=[];bm_scores=[]
            if qtokens[0][i]:
                result,score=bm25.retrieve([qtokens[0][i]],corpus=records,k=settings['candidate_depth'],show_progress=False)
                bm_docs=list(result[0]);bm_scores=[float(x) for x in score[0]]
            dense_docs=[records[int(j)] for j in dense_ids[i]]
            merged=[dict(r,source='bm25') for r in bm_docs]+[dict(r,source='m3') for r in dense_docs]
            fused,fused_scores=MultiRetrieverRouter.rrf_merge(None,[merged],topk=2*settings['candidate_depth'],k=settings['rrf_constant'])
            methods={'BM25':[(r['id'],s) for r,s in zip(bm_docs,bm_scores)],
                'Dense':[(r['id'],float(s)) for r,s in zip(dense_docs,dense_scores[i])],
                'RRF':[(r['id'],float(s)) for r,s in zip(fused[0],fused_scores[0])]}
            rows.append({'question_id':q['id'],'query':q['query'],'methods':methods})
        rankings[strategy]=rows;costs[strategy]={'encoding_index_retrieval_seconds':perf_counter()-started,'chunks':len(records)}
        write_jsonl(out/f'{strategy}_retrieval.jsonl',rows)
        print('RETRIEVED',strategy,flush=True)
    del model;gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    reranker=CrossEncoder(local['reranker_model_path'],device=device,max_length=1536,activation_fn=torch.nn.Identity(),
        local_files_only=True,trust_remote_code=False,model_kwargs={'torch_dtype':torch.float16 if device=='cuda' else torch.float32})
    for strategy,rows in rankings.items():
        by_id={r['id']:r for r in corpora[strategy]};checkpoint=out/f'{strategy}_reranked.jsonl'
        existing={r['question_id']:r for r in read_jsonl(checkpoint)} if checkpoint.exists() else {}
        started=perf_counter()
        with checkpoint.open('a',encoding='utf-8') as file:
            for i,row in enumerate(rows):
                if row['question_id'] in existing:
                    row['methods']['Reranker']=existing[row['question_id']]['ranking'];continue
                candidates=row['methods']['RRF']
                _,_,metadata=rerank_documents(row['query'],[by_id[x] for x,_ in candidates],[s for _,s in candidates],
                    local['reranker_model_path'],device,3,max_length=1536,model=reranker,batch_size=2)
                ranking=[(r['id'],r['rerank_score']) for r in metadata['candidates']]
                row['methods']['Reranker']=ranking
                file.write(json.dumps({'question_id':row['question_id'],'ranking':ranking,'seconds':metadata['seconds_for_call']},ensure_ascii=False)+'\n');file.flush()
                if (i+1)%10==0:print('RERANK',strategy,i+1,'/',len(rows),flush=True)
        costs[strategy]['reranking_seconds_this_run']=perf_counter()-started
    summary={'scope':'development only; facts reviewed by Codex; not independent human/test evaluation',
        'device':device,'reviewed_queries':len(reviewed),'diagnostic_queries':len(questions),'settings':settings,'strategies':{}}
    evaluated={}
    for strategy,rows in rankings.items():
        by_id={r['id']:r for r in corpora[strategy]};output=[]
        for row in rows:
            qid=row['question_id'];result={'question_id':qid,'query':row['query'],'methods':{}}
            for name,rank in row['methods'].items():
                documents=[by_id[x] for x,_ in rank]
                result['methods'][name]={'ranking':[{'rank':i+1,'id':x,'score':s} for i,(x,s) in enumerate(rank)],
                    'original_body_coverage':metrics(documents,diagnostics[qid],pages,settings['context_token_budget']),
                    'reviewed_facts':metrics(documents,reviewed[qid],pages,settings['context_token_budget']) if qid in reviewed else None}
            output.append(result)
        evaluated[strategy]=output;write_jsonl(out/f'{strategy}_evaluation.jsonl',output)
        aggregated={}
        for name in ['BM25','Dense','RRF','Reranker']:
            aggregated[name]={}
            for field in ['original_body_coverage','reviewed_facts']:
                values=[row['methods'][name][field] for row in output if row['methods'][name][field] is not None]
                aggregated[name][field]={key:sum(v[key] for v in values)/len(values) for key in values[0]}
        summary['strategies'][strategy]={'costs':costs[strategy],'metrics':aggregated}
    changes=[]
    for fixed,structured_row in zip(evaluated['fixed'],evaluated['structured']):
        old=fixed['methods']['Reranker']['reviewed_facts'];new=structured_row['methods']['Reranker']['reviewed_facts']
        if old is not None:
            changes.append({'question_id':fixed['question_id'],'query':fixed['query'],'fixed':old,'structured':new})
    write_jsonl(out/'reviewed_paired_changes.jsonl',changes)
    summary['paired_complete3']={'improved':sum(r['structured']['complete_3']>r['fixed']['complete_3'] for r in changes),
        'regressed':sum(r['structured']['complete_3']<r['fixed']['complete_3'] for r in changes)}
    summary['metric_note']='Coverage means exact source fact spans retained in retrieved union; first_complete_rr is reciprocal prefix depth to complete evidence, NOT standard MRR. No generated-answer accuracy measured.'
    write_json(out/'summary.json',summary)
    inputs=['scripts/pytorch_docs_compare_chunking.py','configs/pytorch_docs_chunking_comparison_v1.json',settings['review'],settings['questions'],settings['anchors'],settings['sources']]
    write_json(out/'manifest.json',{'inputs_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in inputs},
        'retriever_sha256':hashlib.sha256((ROOT.parent/'FlashRAG/flashrag/retriever/retriever.py').read_bytes()).hexdigest(),
        'existing_test_and_index_unchanged':True,'model_locations':local,'model_weight_hash':'not_recomputed_existing_local_weights'})
    print('FINISHED',json.dumps(summary['paired_complete3']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args()
    settings=json.loads((ROOT/'configs/pytorch_docs_chunking_comparison_v1.json').read_text(encoding='utf-8'))
    run(settings,args.device)
