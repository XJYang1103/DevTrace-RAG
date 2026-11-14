# DevTrace-RAG 第一版交付、复现与学习指南

## 当前交付内容

项目已经具有可使用的本地网页和API入口：2,451条官方片段，FlashRAG BM25/Dense混合检索、RRF、本地BGE重排、有预算的证据组装、Qwen API三状态回答、多轮与环境维护、版本提示、字段和编号校验、记录下载。LangChain用于生成调用，LangSmith仍为可选追踪。没有训练或微调模型。

正式结果见`reports/pytorch_docs_release_report_v1.md`；冻结方案见`results/pytorch_docs_release_v1/frozen_plan.json`。50道来源/主题隔离测试已运行，旧测试子集也已消耗，不能再次作为未见测试调参。它是本地求职演示与可追溯评价版本，不等于生产SLA或经过独立人工验证的故障自动修复系统。

## 运行与配置

当前开发代码已在后续消融后将assembly_policy设为ranked6，按重排顺序补至最多6条；原参考/邻接优先策略仍可对照。下文release_v1封存结果与架构描述保留历史含义，不代表这一新策略已完成独立测试。新开发对照见reports/pytorch_docs_chunking_comparison_v1.md。

在DevTrace-RAG根目录、已有devtrace-rag_312环境中运行；已有旧服务先Ctrl+C停止，不需要重新下载模型或建立索引：

```powershell
conda activate devtrace-rag_312
python -B -X utf8 scripts/serve_devtrace.py --device cpu --reranker-device cuda --port 8000
```

模型加载完成后打开`http://127.0.0.1:8000`，应显示2,451条语料；正式链路默认勾选重排。此命令与本轮验收设备一致：CPU编码问题，GPU FP16重排。显存充足时可将--device改为cuda让两模型都在GPU，但那不是本次性能记录的设备配置。无GPU时两个设备都设cpu；运行效果与耗时需重新记录。

输入配置：

- `configs/devtrace_runtime.json`：每路20候选，重排3条种子，最多6条正文，4096文档token预算；单片段不静默截断。
- `configs/local_models.json`：现有BGE-M3、bge-reranker-v2-m3模型目录。
- `.env`：PARATERA_API_KEY、PARATERA_BASE_URL、PARATERA_CHAT_MODEL；密钥不放入代码、报告或运行日志。
- `--index-dir`可以覆盖索引；修改模型/索引后须重启服务。冻结结果不能沿用到不同数据或模型上。

正常请求不重新编码文档，不重新建立索引。输出保存到`results/devtrace_service/runs/`与`sessions/`；页面可下载本轮记录。单进程串行请求，当前没有验收多用户负载或对外鉴权。

## 架构与数据流

```mermaid
flowchart TD
    A[网页或CLI：问题与环境] --> B[历史改写与环境合并]
    B --> C[FlashRAG：BM25与BGE-M3各召回20]
    C --> D[RRF候选并集]
    D --> E[BGE Reranker：3条种子]
    E --> F[显式参考与同章节补充：最多6条]
    F --> G[带编号messages]
    G --> H[LangChain调用Qwen API]
    H --> I[回答 / 澄清 / 知识证据不足]
    I --> J[Pydantic字段与引用编号校验]
    J --> K[网页展示与可追溯记录]
```

源码调用路线：`serve_devtrace.py` → `server.py` → `ResidentRetriever` → `pytorch_docs_query.main()` → `rerank_documents()` → `EvidenceAssembler.assemble()` → `complete_context()` → 保存和展示。直接关闭重排属于可选对照路径，不是本轮冻结的新方案。

## 如何复现与核查

### 核查已完成结果，不重复调用API

```powershell
python -B -X utf8 scripts/pytorch_docs_release_report.py
```

输入是冻结的development/test记录，不加载模型、不调用API；输出正式报告、`test/verified_summary.json`及`test/judge_contract_audit.jsonl`。优先读verified_summary：原始summary中的裁判自身verdict曾把部分拒答计入answered，原始记录保留供核对，不能直接当作事实正确率。

### 同一次冻结验收的断点恢复

```powershell
python -B -u -X utf8 scripts/pytorch_docs_evaluate_release.py --retry-failed
python -B -X utf8 scripts/pytorch_docs_release_report.py
```

只接受原代码和原配置的执行身份；已保存成功记录直接复用。--retry-failed是显式恢复保存的API失败，旧失败保留在previous_attempts，格式失败不会被自动修正或反复重试。该命令是同一次验收的续跑，不是第二批独立测试；全部完成后不需要再次运行。

### 新环境准备

保留DevTrace-RAG与所使用的FlashRAG fork同级；Python为3.12。`requirements-release.txt`记录本机已安装的直接依赖，`frozen_plan.json`保存主要包版本与模型权重SHA。以下是新环境安装入口，当前环境不用重复执行：

```powershell
python -m pip install -r requirements-release.txt
python -m pip install --no-deps --no-build-isolation -e ..\FlashRAG
```

模型放到本机模型目录，再配置local_models.json。索引与语料使用对应冻结输入；从网页重新采集可能得到不同内容，应记录为新数据版本，不能冒充同一输入的逐字复算。`source_snapshot/`可核对或恢复实际执行代码，但它不包含全部模型、原文缓存及完整外部仓库。

本轮未重新创建全新环境，也未验证Linux部署或跨路径一键复现；冻结记录有本机路径映射。迁移后需记录路径差异并建立复算身份，不能把迁移复算重新宣称为未见测试。索引、模型和原文缓存不放入公开代码包，来源再分发条款仍需单独核对。

## 演示顺序

1. 展示概念问答和本轮六条证据，打开运行记录，说明引用编号只对应本轮正文。
2. 在同一会话继续问empty_cache，展示历史如何补全指代；换排查对象时开始新会话。
3. 给出缺少模型、输入或完整报错的OOM描述，展示具体澄清问题。
4. 询问证据未提供的历史修复版本，展示知识缺口，说明不能从当前文档推断旧故障已修好。

演示用于展示处理流程；即时模型输出可能变化，固定效果结论以冻结记录为准。没有制作虚构截图或把未运行结果写成已验收。

## 简历可以怎样写

### 当前开发进展与旧冻结成绩分开表述

下方原封存数字仍对应release_v1的参考/邻接组装，当前默认已改ranked6，不能把27/35直接贴到新默认上。切片、组装和多轮有新开发对照；本轮审核见reports/pytorch_docs_quality_audit_v1.md，未重跑生成或改变冻结成绩。

建议简历压缩为四项核心贡献，详细口径留项目说明：

- 数据与评价：2,451条可追溯官方片段，开发/测试按来源和主题隔离，记录版本、充分证据集合、输入指纹与测试使用状态。
- 混合检索与重排：FlashRAG、BM25、BGE-M3、RRF、本地CrossEncoder；引用下方旧封存同批对照指标，保留35题分母。
- 算法对照：固定窗口/结构切片在相同来源与token预算下比较；同候选、最多6条/4096文档tokens的开发组装消融中，原54/78到ranked6的60/78，7题改善、1题退步。是开发上下文完整率，不是回答准确率。
- 可追溯问答链路：FastAPI模型常驻、环境来源、结构化回答、编号检查、多轮用户摘录与按ID回查；通过案例区分召回、排序、上下文和生成问题。分层记忆可选，实测未降本，不写Token节省或生产级可靠性。

案例索引为results/pytorch_docs_quality_audit_v1/portfolio.jsonl：29个阶段定位条目、27个不同问题ID，其中24条是旧标签机械归因。面试可据此找到原始记录，简历不需要把29写成独立专家审核样本数。

以下数字来自本轮来源/主题隔离测试，口径必须一起保留：

- 构建面向PyTorch/CUDA问题的证据型RAG系统，组织2,451条官方片段和150道公开Issue/论坛派生评价题，保留来源、版本、分区及内容指纹。
- 基于FlashRAG实现BM25＋BGE-M3混合检索、RRF与本地CrossEncoder重排；在35道可计检索指标的封存题上，将候选召回由0.800提升到0.929，完整证据@3由0.600提升到0.657。
- 实现有预算的章节/参考证据组装，最多6条正文、4096文档tokens，最终上下文完整证据命中27/35；明确其预算高于Top-3，不能写成Top-3达到77.1%。
- 以FastAPI提供模型常驻的网页/API，接入多轮环境维护、三状态结构化回答与可追溯记录；完成50题生成和辅助裁判，并发现和记录澄清不足、裁判合同冲突等失败。

不要写“回答准确率100%”“彻底消除幻觉”“自动修复CUDA故障”“企业生产级高并发”。50/50字段通过、模型裁判supported计数和真实事实正确率不是同一个指标。

## 面试应能解释什么，以及怎样准备

### 先讲清问题与方法

从正式报告的两张检索表开始，解释为什么扩大候选能增加可用证据，却不保证前三条改善。再沿`evidence.py`的assemble()读一遍，指出种子、参考补充、相邻块、去重和预算分别起什么作用。能根据一条assembly.decisions解释正文进入原因即可，不需要背实现细节。

### 再讲清评价纪律

按开发summary → frozen_plan → test_freeze_before_evaluation → 当前test_freeze的顺序核对。需要能证明方案是在看测试前选择，原来7题、16题测试是当前50题的子集，观察后不可重新包装为未见题。开发分数与测试分数不能相减宣称算法提升；同一测试批次内的基线与新方案才是直接对照。

### 最后讲清失败与边界

选test/assistant_audit.jsonl中的一条澄清问题，再核对对应answers和judgments。说明为什么“没有编造原因”仍可能“没有问到用户需要补的信息”，以及为什么裁判可能把空answer说成完整回答。能指出证据、模型输出和裁判三处的具体差异，才算掌握，不用把supported当作权威。

掌握标准：能够独立解释一个收益发生在哪个阶段、一个失败该改哪个组件，以及某个指标不能证明什么。RRF和Recall已经学过，不需要重写全套评测脚本；本轮新增重点是证据预算、封存验收和评价器自身的审计。

## 原有注释需要更新

会误导操作的旧注释已按用户授权修正。当前默认流程为：每路20候选 → RRF并集 → 重排3条种子 → ranked6按重排顺序补齐 → 最多6条、4096文档tokens。--topk控制种子条数，最终正文数还受context_limit限制。参考/同章节规则保留对照，不再是默认优先补充方式。

原启动命令仍有效，默认索引、候选与组装预算由运行配置指定；回答合同已有三种状态。历史冻结源码与报告保持原样，当前默认和历史成绩须分开解释，不因修正文档而声称重跑验收。
