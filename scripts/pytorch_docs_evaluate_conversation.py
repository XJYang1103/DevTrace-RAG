"""构造开发对话→固定回放→四种上下文对照，记录真实API用量与检索效果。"""

import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys
from threading import Lock
import tempfile
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from devtrace.context_memory import update_memory,prompt_memory,recall
from devtrace.conversation import rewrite_question,merge_environment
from pytorch_docs_generate import generate_answer,load_api_settings
from pytorch_docs_prepare_chunking import read_jsonl,write_jsonl,normalize


def prepare(settings):
    review=json.loads((ROOT/'data/eval/pytorch_docs_chunking_review_v1.json').read_text(encoding='utf-8'))
    questions={q['id']:q for q in read_jsonl(ROOT/'data/eval/pytorch_docs_eval_dev_v4.jsonl')}
    followups=[
        '这两个计数分别代表什么，为什么后者可能更大？',
        '那它为什么释放不了生成后还被引用的存储？',
        '那我应该在什么地方把累计的值转成数值或分离？',
        '每轮都调用它，为什么反而可能变慢？',
        '尝试这个设置前，应该看哪些证据和限制？',
        '这个设置可能帮上忙吗，代价和适用条件是什么？',
        '那为什么切到评估模式还有自动求导内存，不反向传播时该怎么关？',
        '那如何记录反向传播的峰值，并在下一次测量前重置？',
        '那怎样释放梯度而不是填零，优化器行为有区别吗？',
        '它是怎样用计算换内存的，反向时多做什么？',
        '为什么在异常处理里面重试仍有内存引用，恢复代码应放哪？',
        '为什么小张量也显示很大占用，而关梯度后看起来变化不明显？',
        '那真正比较张量占用应该看哪个计数，而不是只看外部工具？',
        '我已经切了评估模式，但保存预测输出仍然OOM，怎么避免记录反向信息？',
        '连续调用它会一直保留图吗，最后一次怎样释放？',
        '那验证时这两种操作是同一个东西吗，不需要梯度时怎么搭配？',
        '那这种子进程应选哪种启动方式，为什么不能沿用原方式？',
        '那这种多进程数据加载应该返回什么，并怎样加快后续传输？',
        '那为什么子进程会失败，初始化顺序需要满足什么条件？',
        '那在裁剪之前应该先做什么，为什么？']
    fillers=[
        '先不要假设我更换过框架版本，仍沿用上面明确提供的环境。',
        '暂时只解释文档支持的行为，不要直接推断具体故障根因。',
        '没有完整模型定义，不要猜测模型参数量。',
        '我还没有执行你提出的操作，不能把建议记成已解决。',
        '我不需要安装命令，优先解释Python代码层面的问题。',
        '请保留当前排查目标，我会继续问同一问题。',
        '接下来仍是同一个程序，没有新的实测结果。']
    long_cases={0,2,6,13,15,19};episodes=[]
    for i,selected in enumerate(review['cases']):
        q=questions[selected['id']]
        first='当前排查目标：'+q['query']
        if i==2:
            first+='\n实际代码：\n```python\ntotal_loss = 0\nfor batch in loader:\n    optimizer.zero_grad()\n    output = model(batch)\n    loss = criterion(output)\n    loss.backward()\n    optimizer.step()\n    total_loss += loss\n```'
        turns=[{'user':first},{'user':'补充环境：PyTorch 2.5.1，CUDA 12.1，Linux。仅为构造场景，不代表真实故障复现。'}]
        if i==8:turns[1]['user']='环境改为PyTorch 2.6.0，CUDA 12.1，Linux；仅为构造场景。'
        if i in {16,18}:
            turns[0]['user']='先讨论memory_allocated和memory_reserved的区别，原程序使用PyTorch 2.5.1、CUDA 12.1和Windows。'
            turns[1]['user']='换一个排查对象，以下是新任务：'+q['query']+' 新任务只确认Linux，PyTorch和CUDA版本未知。'
        if i in long_cases:turns.extend({'user':text} for text in fillers)
        turns.append({'user':followups[i]})
        answer_path=ROOT/f'results/pytorch_docs_release_v1/development/answers/{q["id"]}.json'
        prerecorded=json.loads(answer_path.read_text(encoding='utf-8')).get('generation',{}).get('answer','') if answer_path.exists() else ''
        for j,turn in enumerate(turns):
            turn['assistant_fixture']=prerecorded[:2000] if j==0 and prerecorded else '已收到本轮补充；没有新增实测证据，不确认具体根因。'
        expected={'pytorch_version':'2.6.0' if i==8 else '2.5.1','cuda_version':'12.1','os':'Linux'}
        if i in {16,18}:expected={'pytorch_version':'unknown','cuda_version':'unknown','os':'Linux'}
        episodes.append({'id':f'conversation-{i+1:02d}','origin':'constructed_multiturn_replay_from_public_source_development_query',
            'source_question_id':q['id'],'source_group_id':q.get('source_group_id'),'source_url':q.get('query_source_url'),
            'turns':turns,'gold_chunk_ids':q['gold_chunk_ids'],'sufficient_evidence_sets':q['sufficient_evidence_sets'],
            'required_facts':selected['required'],'expected_final_environment':expected,
            'tags':['long_10_turn' if i in long_cases else 'short_3_turn','topic_switch' if i in {16,18} else 'followup'],
            'assistant_fixture_policy':'existing recorded answer excerpt at turn1, constructed acknowledgements afterwards; fixed across policies; not live generated history',
            'reviewer':'Codex','human_confirmation':False,'split':'development'})
    write_jsonl(ROOT/settings['dataset'],episodes)
    print('PREPARED',len(episodes),'episodes',sum(len(e['turns']) for e in episodes),'turns',flush=True)


def token_usage(result):
    usage=result.get('usage') or {}
    return {'input':usage.get('input_tokens',usage.get('prompt_tokens',0)) or 0,
        'output':usage.get('output_tokens',usage.get('completion_tokens',0)) or 0}


def run(settings):
    from devtrace.retrieval.runtime import ResidentRetriever
    from devtrace.retrieval.reranker import rerank_documents
    from pytorch_docs_query import build_messages,assess_environment
    episodes=read_jsonl(ROOT/settings['dataset']);out=ROOT/settings['output_dir'];out.mkdir(parents=True,exist_ok=True)
    review=json.loads((ROOT/'data/eval/pytorch_docs_chunking_review_v1.json').read_text(encoding='utf-8'))
    api=load_api_settings(ROOT)
    runtime=ResidentRetriever(ROOT,settings['device'],reranker_device=settings['reranker_device'])
    lock=Lock();fingerprint=hashlib.sha256((ROOT/settings['dataset']).read_bytes()).hexdigest()
    manifest={'scope':settings['scope'],'dataset_sha256':fingerprint,'settings':settings,
        'corpus_sha256':runtime.settings['corpus_sha256'],'history_is_fixed_replay':True,
        'generation_replay_is_one_episode_not_all_conversations':True}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')

    def retrieve(query, recalled):
        with lock:
            router=runtime.prepare(20,40)
            documents,scores=router.batch_search([query],return_score=True)
            documents=list(documents[0]);scores=[float(s) for s in scores[0]];ids={d['id'] for d in documents}
            for document in recalled:
                if document['id'] not in ids:documents.append(document);scores.append(0.0)
            _,_,reranking=rerank_documents(query,documents,scores,runtime.reranker_path,settings['reranker_device'],3,
                max_length=1536,model=runtime.reranker,batch_size=1)
            chosen,assembly=runtime.assembler.assemble(query,reranking['candidates'],use_references=False,use_neighbors=False)
            return chosen,assembly,reranking

    def episode_policy(episode,policy):
        directory=out/policy/episode['id'];directory.mkdir(parents=True,exist_ok=True)
        history=[];environment={};memory={};records=[]
        for turn_index,turn in enumerate(episode['turns'],1):
            path=directory/f'{turn_index:02d}.json';query=turn['user']
            if path.exists():
                record=json.loads(path.read_text(encoding='utf-8'))
                if record['dataset_sha256']!=fingerprint:raise ValueError('Stored replay belongs to a different dataset')
                environment=record['environment'];memory=record.get('task_memory',{});records.append(record)
                history.append({'query':query,'assistant':turn['assistant_fixture']});continue
            started=perf_counter()
            try:
                selected_history=history if policy=='full' else history[-settings['window_turns']:]
                if policy=='current':
                    decision={'standalone_query':query,'needs_clarification':False,'environment_updates':{},'generation':{}}
                else:
                    def call_rewrite(messages):
                        response=generate_answer(messages,api,max_tokens=settings['rewrite_max_tokens'],trace=False,json_mode=True)
                        with path.with_suffix('.rewrite_attempts.jsonl').open('a',encoding='utf-8') as file:
                            file.write(json.dumps(response,ensure_ascii=False)+'\n')
                        return response
                    decision=rewrite_question(query,selected_history,environment,
                        call_rewrite,
                        extract_environment=True,task_memory=memory if policy=='layered' else None)
                    environment=merge_environment({} if decision.get('reset_task') else environment,{},decision['environment_updates'])
                recalled,raw_turns=recall(memory,decision,runtime.assembler.by_id) if policy=='layered' and not decision.get('reset_task') else ([],[])
                documents=[];assembly=None;reranking=None
                if not decision['needs_clarification']:
                    documents,assembly,reranking=retrieve(decision['standalone_query'],recalled)
                if policy=='layered':memory=update_memory(memory,query,decision,path,documents)
                generation=None
                if episode['id']==settings['generation_replay_episode'] and policy!='current' and documents:
                    version=assess_environment(documents,environment)
                    messages=build_messages(query,documents,environment,version)
                    messages[1]['content']+='\n独立问题（仅理解意图）：'+decision['standalone_query']
                    if policy=='layered':
                        messages[1]['content']+='\n用户任务状态（非知识证据）：'+json.dumps(prompt_memory(memory),ensure_ascii=False)
                        if raw_turns:messages[1]['content']+='\n回查用户原话：'+json.dumps(raw_turns,ensure_ascii=False)
                    elif selected_history:
                        messages[1]['content']+='\n历史回放（助手结论不作为证据）：'+json.dumps(selected_history,ensure_ascii=False)
                    generation=generate_answer(messages,api,max_tokens=settings['generation_max_tokens'],trace=False,
                        structured=True,document_count=len(documents))
                record={'dataset_sha256':fingerprint,'query':query,'episode_id':episode['id'],'policy':policy,'turn':turn_index,
                    'rewrite':decision,'environment':environment,'task_memory':deepcopy(memory),
                    'documents':[{'id':d['id'],'contents':d['contents'],'url':d.get('url')} for d in documents],
                    'assembly':assembly,'reranking':reranking,'recalled_evidence_ids':[d['id'] for d in recalled],
                    'recalled_turns':[t['turn'] for t in raw_turns],
                    'rewrite_usage':token_usage(decision.get('generation',{})),
                    'generation_usage':token_usage(generation or {}),'generation':generation,
                    'seconds':perf_counter()-started,'status':'completed'}
                path.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
            except Exception as error:
                path.with_suffix('.error.json').write_text(json.dumps({'query':query,'error':str(error),'policy':policy,'episode':episode['id'],'turn':turn_index},ensure_ascii=False,indent=2),encoding='utf-8')
                raise
            records.append(record);history.append({'query':query,'assistant':turn['assistant_fixture']})
        final=records[-1];ids={d['id'] for d in final['documents']}
        complete=any(set(group)<=ids for group in episode['sufficient_evidence_sets'])
        texts=[normalize(d['contents']) for d in final['documents']]
        facts=all(any(normalize(review['units'][unit]) in text for text in texts) for unit in episode['required_facts'])
        env_ok=all(final['environment'].get(k,'unknown')==v for k,v in episode['expected_final_environment'].items()) if policy!='current' else None
        result={'episode_id':episode['id'],'policy':policy,'turns':len(records),'complete_evidence':complete,
            'complete_fact_quotes':facts,'environment_correct':env_ok,
            'rewrite_input_tokens':sum(r['rewrite_usage']['input'] for r in records),
            'rewrite_output_tokens':sum(r['rewrite_usage']['output'] for r in records),
            'generation_input_tokens':sum(r['generation_usage']['input'] for r in records),
            'generation_output_tokens':sum(r['generation_usage']['output'] for r in records),
            'actual_generation_calls':sum(r['generation'] is not None for r in records),
            'generation_schema_valid':sum(bool(r['generation'] and r['generation'].get('schema_valid')) for r in records),
            'memory_recall_calls':sum(bool(r['recalled_evidence_ids'] or r['recalled_turns']) for r in records),
            'rewrite_clarifications':sum(r['rewrite']['needs_clarification'] for r in records),
            'rewrite_fallbacks':sum(r['rewrite'].get('status')=='fallback_original_query' for r in records),
            'seconds':sum(r['seconds'] for r in records)}
        print('DONE',episode['id'],policy,'evidence',int(complete),'facts',int(facts),flush=True)
        return result

    results=[];errors=[]
    try:
        with ThreadPoolExecutor(max_workers=settings['concurrency']) as executor:
            futures={executor.submit(episode_policy,episode,policy):(episode['id'],policy) for episode in episodes for policy in settings['policies']}
            for future in as_completed(futures):
                try:results.append(future.result())
                except Exception as error:
                    errors.append({'job':futures[future],'error':str(error)});print('ERROR',futures[future],str(error),flush=True)
                    if 'HTTP 401' in str(error):
                        for pending in futures:pending.cancel()
                        break
        acceptance_path=out/'entry_acceptance.json'
        if not errors and not acceptance_path.exists():
            from pytorch_docs_query import main as query_main
            with tempfile.TemporaryDirectory(prefix='devtrace-layered-entry-') as folder:
                temporary=Path(folder);session=temporary/'session.json'
                common=['--device',settings['device'],'--reranker-device',settings['reranker_device'],
                    '--context-policy','layered','--extract-environment','--rerank','--session',str(session)]
                with redirect_stdout(io.StringIO()):
                    first=query_main(common+['--query','Compare memory_allocated() and memory_reserved(). My environment is PyTorch 2.5.1, CUDA 12.1, Linux.',
                        '--output',str(temporary/'first.json')],resident=runtime)
                    evidence_id=first['documents'][0]['id']
                    second=query_main(common+['--query',f'Please retrieve the original evidence with chunk ID {evidence_id} from the previous turn, then explain those two memory counters.',
                        '--generate','--output',str(temporary/'second.json')],resident=runtime)
                saved=json.loads(session.read_text(encoding='utf-8'))
                acceptance={'mode':'real_two_turn_cli_layered_with_generation_not_http',
                    'session_turns':len(saved['turns']),'has_task_memory':bool(saved.get('task_memory')),
                    'environment':second['user_environment'],'memory_recall':second.get('memory_recall'),
                    'generation_schema_valid':second.get('generation',{}).get('schema_valid'),
                    'answer_status':second.get('generation',{}).get('structured_output',{}).get('status'),
                    'pipeline_status':second['status'],'temporary_files':'automatically_cleaned',
                    'separate_from_benchmark_tokens':True}
                acceptance_path.write_text(json.dumps(acceptance,ensure_ascii=False,indent=2),encoding='utf-8')
                assert acceptance['session_turns']==2 and acceptance['has_task_memory'] and acceptance['generation_schema_valid']
    finally:runtime.close()
    write_jsonl(out/'episode_results.jsonl',sorted(results,key=lambda r:(r['episode_id'],r['policy'])))
    summary={'status':'complete' if not errors else 'completed_with_errors','episodes':len(episodes),'user_turns':sum(len(e['turns']) for e in episodes),
        'scope':settings['scope'],'cost_scope':settings['cost_scope'],'errors':errors,'policies':{}}
    for policy in settings['policies']:
        selected=[r for r in results if r['policy']==policy]
        if not selected:continue
        summary['policies'][policy]={'completed_episodes':len(selected),
            'complete_evidence':sum(r['complete_evidence'] for r in selected)/len(selected),
            'complete_fact_quotes':sum(r['complete_fact_quotes'] for r in selected)/len(selected),
            'environment_correct':None if policy=='current' else sum(r['environment_correct'] for r in selected)/len(selected),
            'rewrite_input_tokens':sum(r['rewrite_input_tokens'] for r in selected),
            'rewrite_output_tokens':sum(r['rewrite_output_tokens'] for r in selected),
            'memory_recall_calls':sum(r['memory_recall_calls'] for r in selected),
            'rewrite_clarifications':sum(r['rewrite_clarifications'] for r in selected)}
        summary['policies'][policy]['rewrite_fallbacks']=sum(r.get('rewrite_fallbacks',0) for r in selected)
    summary['ten_turn_generation_replay']=[r for r in results if r['episode_id']==settings['generation_replay_episode'] and r['policy']!='current']
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('SUMMARY',json.dumps(summary['policies']),flush=True)


def report(settings):
    out=ROOT/settings['output_dir']
    summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    episodes=read_jsonl(ROOT/settings['dataset'])
    rows=read_jsonl(out/'episode_results.jsonl')
    errors=[json.loads(p.read_text(encoding='utf-8')) for p in out.glob('*/*/*.error.json')]
    missing=[];violations=[];ignored=[]
    for policy in settings['policies']:
        for episode in episodes:
            path=out/policy/episode['id']/f'{len(episode["turns"]):02d}.json'
            if not path.exists():missing.append([episode['id'],policy])
    for path in out.glob('*/*/[0-9][0-9].json'):
        record=json.loads(path.read_text(encoding='utf-8'))
        for key,value in record.get('rewrite',{}).get('ignored_environment_updates',{}).items():
            ignored.append({'record':path.relative_to(ROOT).as_posix(),'field':key,**value})
    write_jsonl(out/'ignored_environment_updates.jsonl',ignored)
    paired=[]
    by={(r['episode_id'],r['policy']):r for r in rows}
    for episode in episodes:
        values={policy:by[(episode['id'],policy)] for policy in settings['policies'] if (episode['id'],policy) in by}
        paired.append({'episode_id':episode['id'],'source_question_id':episode['source_question_id'],'tags':episode['tags'],
            'policies':values})
    write_jsonl(out/'paired_cases.jsonl',paired)
    lines=['# 多轮分层上下文开发对照','',
        f'20个已有来源问题派生的构造场景，共{summary["user_turns"]}个用户轮次，其中6个10轮、14个3轮。不是新增独立测试、真实用户对话或已复现故障。',
        '本轮完成任务状态、证据ID目录、按允许ID取原文、按轮次回查用户原话、会话保存与四种上下文对照。默认策略是否切换需看效果与成本，不因功能已实现就强行启用。','',
        '## 输入、调用与输出','',
        '- configs/pytorch_docs_conversation_v1.json＋data/eval/pytorch_docs_conversation_dev_v1.jsonl → scripts/pytorch_docs_evaluate_conversation.py → results/pytorch_docs_conversation_dev_v1/。',
        '- 原100道开发题提供来源和标准证据；实际模型只接收本轮问题、历史/状态/环境，不接收目标题ID、gold标签或预期环境。',
        '- 生产入口：pytorch_docs_query.py --context-policy layered → conversation.rewrite_question() → context_memory.recall() → 原混合检索/重排/ranked6 → build_messages()/生成 → update_memory()/save_session()。',
        '- summary.json看汇总，episode_results.jsonl看各场景成本与结果，paired_cases.jsonl按场景比四组；policy/episode/轮次.json保存实际Prompt、用量、查询、证据与任务状态。','',
        '## 设计及公平性','',
        'full使用完整历史；window只用最近3轮；layered使用最近3轮加有限用户摘录、环境与证据目录；current只用本轮原话、不额外调用改写API。前三组都有环境继承，不能把所有收益归为新环境提取。',
        '历史回复固定：首轮复用已有回答摘录，之后使用构造确认消息；各方案看到相同历史回复，不用本轮实时生成结果改变下一轮条件。这是固定回放，不是自由对话实测。',
        '任务摘要为有原文来源的摘录式状态，随现有改写调用提取，未额外调用自由摘要模型。完整代码留在运行记录；有需要时按记录轮次查回。只有目录内chunk ID可回查；旧证据仍经过本轮重排，不保证直接选中。长期偏好记忆没有实现。',
        '当前三种理解方案的输入长度自然不同，这是成本对照的变量；语料、模型、候选深度、重排、6条/4096文档token预算保持一致。','',
        '## 20场景最终轮效果','',
        '| 策略 | 完成场景 | 完整标签证据 | 完整事实原文 |','| --- | ---: | ---: | ---: |']
    for name,value in summary['policies'].items():
        lines.append(f'| {name} | {value["completed_episodes"]} | {value["complete_evidence"]:.3f} | {value["complete_fact_quotes"]:.3f} |')
    lines+=['','完整标签证据依赖原sufficient_evidence_sets；完整事实原文检查冻结必要引用是否出现在最终文档，非穷尽语义支持，也不是答案正确率。',
        '环境评价发现设计冲突：大部分场景在用户环境句中写了“仅为构造场景”，而提取规则要求不把假设当实际环境。模型保留unknown也有合理性。因此summary.json的environment_correct只是原字面预设匹配率，本报告不将其作为正确率或方案收益。后续新数据应把构造属性放在元数据而非业务文本；本轮保留原数据，不事后悄改输入抬分。','',
        '## 改写/状态管理成本','',
        '| 策略 | 输入tokens | 输出tokens | 请求回查轮次 | 改写澄清次数 |','| --- | ---: | ---: | ---: | ---: |']
    for name,value in summary['policies'].items():
        lines.append(f'| {name} | {value["rewrite_input_tokens"]} | {value["rewrite_output_tokens"]} | {value["memory_recall_calls"]} | {value["rewrite_clarifications"]} |')
    lines+=['','这是正常完成回放的实际API usage；不是全部RAG生成成本。current没有改写调用，所以输入为0不表示整个查询免费。模型本地推理与API token分别看；共享GPU步骤串行、请求I/O并发，单场景seconds含排队，不是生产响应SLA。','',
        '## 一个10轮场景的含生成成本回放','',
        '| 策略 | 改写＋生成输入tokens | 改写＋生成输出tokens | 实际生成调用 | 生成字段合法 |','| --- | ---: | ---: | ---: | ---: |']
    for value in summary['ten_turn_generation_replay']:
        lines.append(f'| {value["policy"]} | {value["rewrite_input_tokens"]+value["generation_input_tokens"]} | {value["rewrite_output_tokens"]+value["generation_output_tokens"]} | {value["actual_generation_calls"]} | {value["generation_schema_valid"]} |')
    lines+=['','仅conversation-01有实际生成回放，不能推广成20场景或所有10轮会话的端到端节省；其余生成阶段未运行。字段合法不等于引用正文支持结论。','',
        '## 真实失败与修复','',
        f'初跑留下{len(errors)}条错误记录，最终仍缺{len(missing)}个场景/策略结果；辅助环境提取曾抄回历史值，缺本轮原文时旧校验直接终止。现改为跳过该可选更新并记录原因，保留已有环境，继续检索，不编造值。当前记录中有{len(ignored)}条被跳过的字段更新，见ignored_environment_updates.jsonl。',
        '续跑只复用已成功落盘轮次并补缺失部分，原error文件保留。首次本地校验失败前已调用API，但当时未保存其usage，故上表是正常回放用量，不含未落盘失败尝试，不能当作供应商完整账单；后续调用先留rewrite_attempts日志。',
        '环境提取忽略不合法字段并不证明改写其他语义都正确；句义/指代仍需按paired_cases逐题分析。模型返回非对象或字段不合法时，记录原始输出与validation_error，使用当前原问题继续检索；这是明确降级，不是改写成功，rewrite_fallbacks单独统计。','',
        '## 你需要学什么、怎样掌握','',
        '1. 看context_memory.py的update_memory()：找facts中的quote/turn和records/evidence_catalog；对照某轮JSON的query验证出处。掌握到能区别用户事实、助手建议、摘要和原始证据，不把未执行建议记成成功操作。',
        '2. 看recall()及查询入口的recalled_documents/recalled_turns：ID先来自历史目录，原文从现有语料/运行记录读取，回查证据进入本轮重排；用户原话只说明条件，不算官方知识。掌握到能追踪一个ID/代码片段从存储到生成输入。',
        '3. 看paired_cases.jsonl，同一场景比full/window/layered的最终证据和成本，再看相应最后一轮JSON的rewrite.standalone_query。判断是历史被丢弃、旧主题污染、状态未提取还是本来就召回不到，不能只见成本低就判更好。',
        '4. 看summary.json的policies与ten_turn_generation_replay：分别算输入、输出和额外调用；先确认是否保住证据/环境，再谈节省比例。能解释为什么只测改写不能声称整个RAG省同样比例，为什么本轮不能代表独立测试，即达标。','',
        '## 当前使用','',
        'CLI可用 --context-policy layered --session指定会话 --extract-environment --rerank --generate；API可传context_policy=layered，网页未新增控件，默认仍由运行配置决定。旧服务需要重启加载代码。没有建立新索引、没有改动旧封存结果。']
    (ROOT/'reports/pytorch_docs_conversation_v1.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    audit={'initial_error_records':len(errors),'remaining_missing_jobs':missing,'ignored_environment_updates':len(ignored)}
    audit['environment_metric_valid_for_quality_claim']=False
    audit['environment_metric_reason']='Synthetic caveat in user environment sentence conflicts with actual-environment extraction contract; raw literal matching retained only for diagnosis.'
    (out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print('REPORT',json.dumps(audit),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    settings=json.loads((ROOT/'configs/pytorch_docs_conversation_v1.json').read_text(encoding='utf-8'))
    if not (ROOT/settings['dataset']).exists():prepare(settings)
    if args.report_only:report(settings)
    elif not args.prepare_only:
        run(settings)
        report(settings)
