"""复用切片对照结果，导出事实审核关联的充分证据组及报告，不重复运行模型。"""

import itertools
import json
from pathlib import Path

from ingest_pytorch_docs import extract_sections
from pytorch_docs_compare_chunking import covers,metrics
from pytorch_docs_prepare_chunking import read_jsonl,write_jsonl,normalize,normalized_offsets

ROOT=Path(__file__).resolve().parents[1]


def main():
    settings=json.loads((ROOT/'configs/pytorch_docs_chunking_comparison_v1.json').read_text(encoding='utf-8'))
    out=ROOT/settings['output_dir']
    summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    prep=json.loads((out/'preparation.json').read_text(encoding='utf-8'))
    references=read_jsonl(out/'reviewed_references.jsonl')
    needed={m['source_id'] for r in references for u in r['units'] for m in u['matches']}
    pages={}
    for manifest in read_jsonl(ROOT/settings['pages']):
        sid=manifest['source_id']
        _,sections=extract_sections((ROOT/manifest['cache_path']).read_text(encoding='utf-8'))
        pages[sid]='\n\n'.join(' > '.join(s['heading_path'])+'\n'+'\n\n'.join(
            ('```\n'+b['text']+'\n```') if b['kind']=='code' else b['text'] for b in s['blocks']) for s in sections)
    normal_pages={sid:normalize(text) for sid,text in pages.items()}
    position_cache={};match_cache={}
    for reference in references:
        for unit in reference['units']:
            quote=normalize(unit['quote'])
            if quote not in match_cache:
                locations=[]
                for sid,text in normal_pages.items():
                    if quote not in text:continue
                    if sid not in position_cache:position_cache[sid]=normalized_offsets(pages[sid])
                    normal,positions=position_cache[sid];start=normal.find(quote)
                    while start>=0:
                        locations.append({'source_id':sid,'start':positions[start],'end':positions[start+len(quote)-1]+1})
                        start=normal.find(quote,start+1)
                match_cache[quote]=locations
            unit['matches']=match_cache[quote]
    write_jsonl(out/'reviewed_references_all_sources.jsonl',references)
    archived=out/'anchor_only_summary.json'
    if not archived.exists():archived.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    summary['label_correction']='Exact duplicate fact quotes at other source pages included. Old source-bound scores archived; facts unchanged. No model rerun.'
    reference_map={r['id']:r for r in references};evaluations={}
    for strategy in ['fixed','structured']:
        corpus=read_jsonl(out/f'{strategy}_corpus.jsonl');labels=[]
        corpus_map={r['id']:r for r in corpus}
        for reference in references:
            alternatives=[]
            for unit in reference['units']:
                candidates=[doc for doc in corpus if any(o['source_id']==m['source_id'] and o['start']<m['end'] and o['end']>m['start']
                    for o in doc['origins'] for m in unit['matches'])]
                choices=[]
                for size in range(1,min(4,len(candidates))+1):
                    for subset in itertools.combinations(candidates,size):
                        ids={doc['id'] for doc in subset}
                        if any(set(choice)<=ids for choice in choices):continue
                        if covers(subset,unit,pages):choices.append(sorted(ids))
                if not choices:raise ValueError(f'Uncoverable reviewed unit: {strategy}/{reference["id"]}/{unit["id"]}')
                alternatives.append(choices)
            groups=[]
            all_candidates={x for choices in alternatives for choice in choices for x in choice}
            for chunk_id in all_candidates:
                if all(covers([corpus_map[chunk_id]],unit,pages) for unit in reference['units']):groups.append([chunk_id])
            if groups:alternatives=[]
            for selected in itertools.product(*alternatives):
                if not selected:continue
                ids=set().union(*map(set,selected))
                if any(set(group)<=ids for group in groups):continue
                groups=[group for group in groups if not ids<set(group)];groups.append(sorted(ids))
            labels.append({'id':reference['id'],'query':reference['query'],'gold_chunk_ids':sorted(set().union(*map(set,groups))),
                'sufficient_evidence_sets':groups,'reviewed_fact_units':reference['units'],
                'annotation_status':'assistant_reviewed_fact_requirements_with_derived_minimal_span_cover_sets',
                'label_policy':'Sets jointly retain all reviewed necessary fact quotes. Not exhaustive semantic relevance; arbitrary overlap is not accepted.',
                'split':'development','human_confirmation':False})
        write_jsonl(out/f'{strategy}_eval_reviewed.jsonl',labels)
        evaluations[strategy]=read_jsonl(out/f'{strategy}_evaluation.jsonl')
        archive=out/f'{strategy}_anchor_only_evaluation.jsonl'
        if not archive.exists():write_jsonl(archive,evaluations[strategy])
        for row in evaluations[strategy]:
            if row['question_id'] not in reference_map:continue
            for method in row['methods'].values():
                documents=[corpus_map[item['id']] for item in method['ranking']]
                method['reviewed_facts']=metrics(documents,reference_map[row['question_id']],pages,settings['context_token_budget'])
        write_jsonl(out/f'{strategy}_evaluation.jsonl',evaluations[strategy])
        for name in ['BM25','Dense','RRF','Reranker']:
            values=[r['methods'][name]['reviewed_facts'] for r in evaluations[strategy] if r['question_id'] in reference_map]
            summary['strategies'][strategy]['metrics'][name]['reviewed_facts']={k:sum(v[k] for v in values)/len(values) for k in values[0]}
        label_map={q['id']:q for q in labels};standard={}
        for method in ['BM25','Dense','RRF','Reranker']:
            values=[]
            for row in read_jsonl(out/f'{strategy}_evaluation.jsonl'):
                if row['question_id'] not in label_map:continue
                label=label_map[row['question_id']];ids=[r['id'] for r in row['methods'][method]['ranking']];gold=set(label['gold_chunk_ids'])
                first=next((rank for rank,x in enumerate(ids[:10],1) if x in gold),None)
                values.append({'recall_3':len(gold&set(ids[:3]))/len(gold),'mrr_10':1/first if first else 0,
                    'complete_3':float(any(set(group)<=set(ids[:3]) for group in label['sufficient_evidence_sets']))})
            standard[method]={k:sum(v[k] for v in values)/len(values) for k in values[0]}
        summary['strategies'][strategy]['derived_chunk_label_metrics']=standard
    changes=[]
    for left,right in zip(evaluations['fixed'],evaluations['structured']):
        if left['question_id'] in reference_map:
            changes.append({'question_id':left['question_id'],'query':left['query'],
                'fixed':left['methods']['Reranker']['reviewed_facts'],'structured':right['methods']['Reranker']['reviewed_facts']})
    write_jsonl(out/'reviewed_paired_changes.jsonl',changes)
    summary['paired_complete3']={'improved':sum(r['structured']['complete_3']>r['fixed']['complete_3'] for r in changes),
        'regressed':sum(r['structured']['complete_3']<r['fixed']['complete_3'] for r in changes)}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 同源同预算切片开发对照','',
        '本轮连续完成：统一数据规则→审核关键事实→关联新证据集合→两套独立索引→四路检索/重排→逐题改善与退步。没有生成回答、没有消费新测试，也没有切换网页索引。','',
        '## 输入、调用与输出','',
        '- 输入：411页原始缓存、100道已有开发题中的78道有证据题、预先选定20道题的关键事实审核。',
        '- configs/pytorch_docs_chunking_comparison_v1.json → scripts/pytorch_docs_compare_chunking.py → results/pytorch_docs_chunking_comparison_v1/与indexes/pytorch_docs_chunking_comparison_v1/{fixed,structured}/。',
        '- data/eval/pytorch_docs_chunking_review_v1.json → reviewed_references_all_sources.jsonl → scripts/pytorch_docs_summarize_chunking.py → fixed_eval_reviewed.jsonl、structured_eval_reviewed.jsonl与本报告。',
        '- 旧anchors只用于回到原文；新标签保留充分证据组合，不直接复制旧ID，不把所有相交chunk当标准证据。','',
        '## 控制条件与语料','',
        '两组同源、统一全局规范正文精确去重及至少5词过滤；512-token目标和64-token重叠预算，BGE-M3、编码上限1024、候选各20、RRF常数60、同一重排模型和FP16。关闭证据组装与生成；结构方案仅重复能完整保留的短正文块，遇代码不强行复制，因此实际overlap不同，这是结构策略的一部分。',
        '这是新的受控结构512方案，不等于旧混合批次2,451条；固定方案也经统一去重，从准备版1,882条变为本轮数量。不是与旧封存成绩直接对比。','',
        '| 策略 | chunk数 | 平均tokens | 最长tokens |','| --- | ---: | ---: | ---: |']
    for s in ['fixed','structured']:
        c=prep['corpora'][s];lines.append(f'| {s} | {c["chunks"]} | {c["mean_tokens"]:.1f} | {c["max_tokens"]} |')
    lines+=['','## 20题关键事实评价','',
        '初版仅把事实定位在原来源，漏计其他页面中完全相同的定义。现已扩展到全部缓存页面中的相同原文，引用内容及知识要求不变，仅重算已保存排名；初版保留为anchor_only_summary.json及*_anchor_only_evaluation.jsonl。这个变化属于标注修正，不是算法提升。相同事实的不同语义改写仍未穷尽。',
        '按原开发顺序预先选定20道有证据题，集中在CUDA内存、autograd、数据加载与AMP。必要事实由Codex核对原文后冻结，不是独立人工或未见测试，也不代表全主题泛化。',
        '主要指标：固定Top-3的必要事实覆盖率、完整事实命中率；同一4096文档token预算下完整事实率。一个事实可以由多个片段共同保留，重叠部分不能重复计数。','',
        '| 策略 | 方法 | 事实覆盖@3 | 完整事实@3 | 完整事实@10 | 完整事实/4096tokens |','| --- | --- | ---: | ---: | ---: | ---: |']
    for s in ['fixed','structured']:
        for name,m in summary['strategies'][s]['metrics'].items():
            v=m['reviewed_facts'];lines.append(f'| {s} | {name} | {v["unit_coverage_3"]:.3f} | {v["complete_3"]:.3f} | {v["complete_10"]:.3f} | {v["complete_budget"]:.3f} |')
    lines+=['','标准chunk标签Recall@3、MRR@10见summary.json的derived_chunk_label_metrics；不同切片的相关chunk数量不同，不能只比chunk Recall判胜负。first_complete_rr_10是凑齐事实所需前缀深度的倒数，不是标准MRR。','',
        '## 78题原正文覆盖诊断','',
        '对应原有105个证据单元，检查原chunk正文是否被检索结果保留；原标签单元含额外内容且承袭旧边界，所以这是保守的正文保留诊断，不是78题重新语义审核后的正确率。不能与20题关键事实指标混为一谈。','',
        '| 策略 | 方法 | 完整原文@3 | 完整原文/4096tokens |','| --- | --- | ---: | ---: |']
    for s in ['fixed','structured']:
        for name,m in summary['strategies'][s]['metrics'].items():
            v=m['original_body_coverage'];lines.append(f'| {s} | {name} | {v["complete_3"]:.3f} | {v["complete_budget"]:.3f} |')
    lines+=['','## 成本、改善与退步','',
        '编码/建索引/召回时间与重排时间见summary.json各策略costs；仅本机一次运行，不是SLA。相同token上限不代表相同总token成本，结构方案短块更多，需同时看向量数、正文token量和重排成本。',
        f'20题重排Top-3完整事实：结构相对固定改善{summary["paired_complete3"]["improved"]}题，退步{summary["paired_complete3"]["regressed"]}题。逐题看reviewed_paired_changes.jsonl。','',
        '## 本轮需要掌握什么','',
        '1. 先读本报告两张结果表，再看summary.json：区分固定K和同token预算；同一方法下比较策略，不能把Reranker收益算成切片收益。掌握标准是能说清哪一组在哪个口径更好、代价是什么。',
        '2. 看reviewed_references_all_sources.jsonl的units.quote与matches，再看两个eval_reviewed文件的sufficient_evidence_sets：标准是必要知识被完整保留，不是相交就相关；多个片段可能共同需要。能解释为什么旧ID不能复制、为什么多组证据可替代即算掌握。',
        '3. 在reviewed_paired_changes.jsonl找一条改善和一条退步，去fixed_evaluation.jsonl与structured_evaluation.jsonl检查methods.Reranker.ranking，并在对应corpus找正文。判断是边界割裂、标题/代码混入、候选缺失还是排序，不凭分数猜根因。',
        '4. 需要改代码时只看compare_chunking.py的structured()、prepare()、covers()/metrics()，以及配置里的window_tokens/overlap_tokens；无需逐行研究索引保存等辅助代码。掌握到能修改一个变量、保持来源/标签/模型/预算不变，并解释结果即可。','',
        '## 限制与下一步','',
        '没有证明任意引用都正确，没有生成语义准确率，没有证明跨版本兼容。20题是开发子集，原文引用审核由助手完成。新标签不是穷尽相关性；不得按观察结果悄悄改参考事实抬分。',
        '本轮已继续完成逐题复盘与下文证据组装消融；选择暂不切换切片，采用更简单的ranked6组装。后续进入多轮上下文对照，不因单一Top-3数字切换网页或反复重跑测试。']
    ablation_path=ROOT/'results/pytorch_docs_assembly_ablation_v1/summary.json'
    if ablation_path.exists():
        ablation=json.loads(ablation_path.read_text(encoding='utf-8'))
        lines+=['','## 继续推进：证据组装消融与实际选择','',
            '输入原2,451条语料与release_v1开发集已保存深候选 → pytorch_docs_ablate_assembly.py → results/pytorch_docs_assembly_ablation_v1/。这是另一项实验，使用旧语料，不能与上面的新切片结果混算。未重新检索或运行模型。',
            '固定相同候选、种子顺序、最多6条和4096-token上限；seed3作为小上下文参照，其他四组预算相同。78题依据原充分证据集合，20题补查相同事实原文。','',
            '| 组装策略 | 完整证据/78 | 20题完整事实 | 平均文档tokens |','| --- | ---: | ---: | ---: |']
        for name,value in ablation['policies'].items():
            lines.append(f'| {name} | {int(value["complete_count"])}/78 | {value["reviewed_fact_complete"]:.3f} | {value["mean_tokens"]:.1f} |')
        lines+=['',
            'ranked6相对原current6改善7题、退步1题；唯一退步为issue174763。完整差异见ranked_vs_current_changes.jsonl，不能说所有问题都改善。邻接/参考规则会挤占重排证据的名额，说明“能补上下文”不等于“优先补邻居一定更好”。',
            '当前选择：保留原网页索引，在configs/devtrace_runtime.json设置assembly_policy=ranked6，按重排顺序在预算内补足最多6条；参考/邻接能力及旧配置回退仍保留。EvidenceAssembler默认开关不变，历史冻结源码和结果不回填。配置驱动的代表开发题组装与消融结果一致；未追加网页HTTP或生成质量验收，需重启服务加载配置。',
            '原用户注释未改。pytorch_docs_query.py顶部流程建议更新为：每路20候选→RRF→重排→按重排顺序最多6条/4096文档tokens→生成；正文参考与邻接为可选对照规则，不再是当前默认补充顺序。',
            '学习时先比较ranked6与current6，不能只比较seed3与current6。前者才能区分“加更多证据”和“按邻接/参考补证据”的贡献；可独立解释7题改善与1题退步、指出哪些因果仍需逐题核对，即达到本轮掌握要求。']
    (ROOT/'reports/pytorch_docs_chunking_comparison_v1.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(summary['paired_complete3']))


if __name__=='__main__':main()
