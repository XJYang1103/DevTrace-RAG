# 开发失败归因与切片对照准备

本轮完成阶段1的开发检索失败归因、必要链路记录，以及阶段2的离线切片基线与证据锚点准备。没有执行新切片的向量编码、建索引和检索对照，不能给出新策略提升结论；没有读取或重跑旧封存题。

## 结果与入口

| 事务 | 输入 → 代码 → 输出 | 已完成结果 |
| --- | --- | --- |
| 失败归因 | results/pytorch_docs_release_v1/development/retrieval.jsonl → scripts/pytorch_docs_analyze_failures.py → results/pytorch_docs_failure_analysis_v1/cases.jsonl、summary.json及Bad case.md的DEV表 | 24个最终证据不完整的逐题案例，7个候选池缺完整证据、17个候选齐全但最终缺失 |
| 查询追踪 | 网页/CLI → FlashRAG MultiRetrieverRouter → pytorch_docs_query.py → 每轮JSON的retrieval_trace、stage_timings_seconds | 两路候选ID、名次、原始分数、耗时及融合候选；原有reranking与assembly继续保留 |
| 固定切片 | 411页缓存HTML＋本地BGE-M3 Tokenizer → scripts/pytorch_docs_prepare_chunking.py → data/corpus/pytorch_docs_chunking_fixed_v1.jsonl | 512-token窗口、64-token overlap，共1,882条；保留原文代码缩进/换行，跨章节窗口允许混合标题 |
| 证据定位 | 100道开发题及原始chunk → 同一准备脚本 → data/eval/pytorch_docs_chunking_anchors_v1.jsonl | 105个原证据单元全部定位到缓存原文，并列出与其重叠的新片段候选；不是新的gold标注 |

准备配置在configs/pytorch_docs_chunking_config_v1.json；原文路径和SHA256在results/pytorch_docs_chunking_v1/pages.jsonl；准备统计在同目录summary.json。旧2,451条语料、索引、问题及封存结果均保留，不切换网页索引。

## 本轮归因能说明什么

主失败阶段依赖当前已审核的sufficient_evidence_sets：一组内证据需同时命中，多组之间可替代。先检查深候选池是否包含任意完整集合，再检查最终上下文。案例文件保存问题、来源、各路历史排名与分数、缺失证据、组装记录和原JSON行号，便于复核。

- **7个Recall Failure**：候选池没有任何完整集合，但所需chunk在当前语料中。历史深候选是融合后的池，未保留深召回两路的全部原始日志，所以尚不能分清原始召回漏掉还是融合截取；新追踪为后续补上这个区分。
- **17个Ranking Failure**：候选池有完整集合，最终最多6条却没有保住。这里是粗粒度“找到了但最后丢失”，可能涉及重排种子、补充顺序或预算；不等于已经证明17次都是Reranker语义误判。
- 证据组装补齐了forum19615、issue174763两道开发题；这是已有结果的重读，不是本轮新增效果。原78道可计分开发题最终54道完整、24道不完整。
- 本轮没有直接把失败标成Chunk/Generation/Abstention，必须进一步看原文或回答。六类覆盖不足明确保留，不靠机械分类凑齐。

## 切片对照为什么不能直接沿用旧gold ID

旧chunk变成固定窗口后，ID、边界和包含的知识都会变。锚点输出的old_chunk_id对应原正文在规范页面里的字符范围；overlapping_fixed_chunks只表示文本范围相交，绝不意味着相交的一小块就足以回答问题。下一步需针对答案所需段落核验新证据集合，再运行对照。

当前原始方案是按标题、段落/代码块切片，参数使用词数，不是统一的token窗口；批量v4配置为180 words、30 words overlap，其他批次按各自配置。本轮基线用512 tokens/64 tokens overlap，故片段数不同不能单独说明优劣。

固定窗口当前保留411页内容，没有复刻旧语料的全局正文去重/小块过滤。准备量1,882与旧2,451还受边界、去重和过滤政策共同影响；正式对照前要统一这些政策，或明确把它们作为独立变量。新旧对比先关闭邻接/参考组装，固定问题、模型、检索参数，分别报告固定K和相同token预算下的证据覆盖，防止额外上下文掩盖切片差异。

## 最小验证

- 两个离线脚本成功跑完；411页缓存SHA256匹配，无缺页；105个证据单元全部找到原文位置。
- 真实CPU CLI检索一次：BM25、Dense各20条原始候选，最终3条，JSON含两路分数和阶段耗时；结果在results/pytorch_docs_failure_analysis_v1/trace_acceptance.json。没有调用生成API或Reranker，没有重跑HTTP；临时查询JSON及临时模型索引副本自动清理。
- 路由并行执行，两路耗时会重叠，不能相加当请求延迟；rewrite_and_environment、retrieval_and_fusion、reranking、evidence_assembly、generation_and_checks按实际执行阶段记录，不是全链路SLA。耗时不含所有冷启动/初始化。
- 准备脚本对整页分词时可能提示超过模型8192上限；这里只取得偏移后切成窗口，没有把整页送入模型，不表示发生了模型编码超限。本轮没有向量编码或检索效果验证。

## 你需要学什么、怎样掌握

1. **先会归因，再调参。** 打开Bad case.md的DEV表，任选一题在cases.jsonl找到candidate_complete、missing_from_context.deep_rank、final_context_ids与assembly。名次不存在先查召回/融合；名次存在但最后缺失再查排序、组装或预算。掌握标准：能解释为什么增加深度不一定解决那17题，而不是一律换Embedding。
2. **理解“定位成功”与“证据标注正确”的差别。** 看anchors文件的evidence.matches与overlapping_fixed_chunks，回到对应正文核对：是否只有一小段重叠，是否缺了条件或代码解释。掌握标准：能重新建立一个充分证据集合，不把旧ID复制到新语料，也不把所有重叠chunk自动算相关。
3. **理解词数、token长度与结构边界。** 看ingest_pytorch_docs.py的split_large_block()/chunk_section()，再看新准备脚本的窗口与offsets。原方案尽量保留句子和代码行，但长代码仍可能拆开；固定窗口也可能切断代码与解释。掌握标准：能据实际失败说明需要保留什么结构，能修改窗口/overlap配置而不改问题标准。
4. **会读链路记录。** 新查询JSON按retrieval_trace.routes → fused_candidates → reranking.candidates → assembly.decisions → documents/answer检查。BM25分数、Dense相似度和Reranker logit不属于同一标尺。掌握标准：能追踪某条证据在哪一步消失，不把不同模型的分数直接比较大小。

下一步由Codex继续完成：统一正式对照的去重/过滤条件，审核新证据关联，然后编码建独立索引并运行同口径开发对照。用户无需重新收集、手工录入或逐行通读脚本。

## 原注释提醒

保留用户注释。pytorch_docs_query.py顶部“各取5条、融合取3条”是历史说明，实际每路20、开启重排和组装时最多6条；还应补充“输出包含两路原始候选、融合/重排名次、组装原因与阶段耗时”。原启动命令仍有效，不需要重建当前服务索引；要观察新增追踪字段需重启旧服务。
