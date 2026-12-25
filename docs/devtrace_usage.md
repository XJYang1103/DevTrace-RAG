> 历史学习说明：正式入口已改为 Final_ 命名，当前启动、配置和阅读顺序请看 [Final项目指南](Final_项目指南.md)。下文的旧命令与未使用测试表述不代表当前状态。

# DevTrace 当前使用与学习说明

更新：第一版已完成开发改进与封存测试，当前候选/证据预算与启动方式以`docs/pytorch_docs_release_guide_v1.md`为准，正式结果见`reports/pytorch_docs_release_report_v1.md`。下文保留三状态接入阶段的学习说明；当时未运行的测试现已使用，不得再称为未见题。

## 当前已经接通什么

网页和命令行均默认使用`indexes/pytorch_docs_v4/`的2,451条片段；模型路径仍从`configs/local_models.json`读取。统一入口支持检索、可选重排、API回答、三类输出、历史续问、环境字段、文档版本提示及运行记录下载。

一次真实HTTP主链路验收已完成：三类输出均通过，模型在服务生命周期内复用，记录可下载、会话可恢复。验收使用CPU，不是GPU性能测试，也不是回答正确率评价。记录见`results/devtrace_service_acceptance_v2.json`。50道保留测试未使用。

## 启动与配置

在项目根目录运行；原有服务需要先Ctrl+C退出，再启动新代码：

```powershell
conda activate devtrace-rag_312
python -B -X utf8 scripts/serve_devtrace.py --device cuda --port 8000
```

出现`Application startup complete`后打开`http://127.0.0.1:8000`，页面应显示2,451条语料。已有模型、依赖和API配置可直接复用。CPU运行可将设备参数改为cpu。

- `configs/devtrace_runtime.json`：默认索引、GPU FP16、批量大小、重排长度和生成长度。
- `configs/local_models.json`：两个本地模型目录；GPU用FP16，CPU用FP32。
- `.env`：生成API配置；不会写入运行结果，LangSmith默认关闭。
- `--index-dir`：覆盖默认索引，可用于读取历史索引；不需要修改历史实验配置。

## 输入、调用、输出

输入：网页问题、会话ID与可选环境字段；文档来自现有v4索引，不把评价标签发送给模型。

```text
scripts/serve_devtrace.py
  → src/devtrace/server.py：lifespan加载、query处理请求
  → src/devtrace/retrieval/runtime.py：统一配置、常驻模型
  → scripts/pytorch_docs_query.py：历史/环境 → 检索 → 可选重排 → messages
  → scripts/pytorch_docs_generate.py：JSON Object生成 → 本地Schema → 引用编号
  → 网页显示回答、澄清问题或知识缺口
```

输出：`results/devtrace_service/runs/<run_id>.json`保存本轮完整记录；`results/devtrace_service/sessions/<session_id>.json`保存有限历史与环境。同一会话文件会更新，本轮记录不覆盖。页面可下载本轮记录。

## 本轮学到了什么

### 1. 实验结果必须接到实际入口才形成产品能力

知道哪个方法得分高还不够；网页必须加载同一批知识库、使用同一套组件。需要掌握配置的流向，避免修改实验配置后误以为服务自动升级。

阅读顺序：先看`configs/devtrace_runtime.json`的index_dir，再看`runtime.py`的load_runtime_settings()和ResidentRetriever.__init__()，最后看`pytorch_docs_query.py`的args.index_dir与resident.prepare()。做到能够指出网页和CLI从哪里选索引、何时需要重启服务即可，不必逐行阅读模型加载代码。

### 2. 缺用户信息与缺知识资料需要不同处理

- `answered`：核心问题能够由本轮正文支持，给出带引用的回答。
- `needs_clarification`：定位故障需要用户尚未提供的代码、完整错误或必要环境；向用户提出1至3个具体问题。
- `insufficient_evidence`：用户问题已明确，但当前资料不能支持核心结论；说明缺少的知识资料，不能猜测。

阅读顺序：看`pytorch_docs_answer_schema.py`的AnswerDecision.status和check_branch()，再看prepare_messages()如何约束模型；最后看`web/index.html`的decisionText()如何展示。需要能根据缺失信息的来源选择处理分支，且知道字段约束只能排除结构矛盾，不能证明模型分支选择正确。

### 3. 结构化输出有不同保障层次

当前API接受JSON Object模式，程序再用Pydantic检查字段、状态与引用。JSON模式只约束JSON输出，不是服务端强制Schema，也不证明事实正确。原始输出与校验错误继续保存，不自动补字段、改编号或重试。

v5完整批次发现JSON模式下仍可能回显Schema。现已从生成Prompt移除完整Schema定义，只保留字段说明；完整类型和分支校验仍在本地执行。两条真实失败的定向回归通过，尚未进行修复后的全量效果评价。学习时看`prepare_messages()`与`parse_decision()`，区分“发给模型的格式说明”和“程序真正执行的约束”。

阅读顺序：看`pytorch_docs_generate.py`的ChatOpenAI response_format、generate_answer()中的parse_decision()调用，再看`pytorch_docs_check_citations.py`的numeric_citation_required。需要能解释为什么澄清/证据不足可以没有引用，而正常回答需要引用；也要知道编号合法与引用支持结论是两回事。

### 4. 功能验收与效果验收分开

本轮真实请求覆盖了新版检索、重排、生成、多轮与下载，说明组件能够连接运行；它不说明所有问题都能正确解决。原v4批量回答结果保留为旧输出约定的基线，没有混入新提示词结果。

看`results/devtrace_service_acceptance_v2.json`的verified和not_verified，再看`results/pytorch_docs_answer_dev_v4/semantic_reviews.jsonl`的groundedness、task_completion和citation_support。需要能分清“链路正常”“字段合法”“结论有据”“问题解决”四层结论，不能把三条功能检查当作效果分数。

## 仍需推进的重点

下一阶段集中做统一效果收敛与交付：在固定开发集上评价新约定的回答行为，处理主要证据缺口和无据补充；固定方案后运行保留测试，再整理复现与投递材料。继续复用正式入口，不增加分散的教学实验脚本。

版本提示仅提示差异，不证明兼容。当前模型仍可能添加未经证据核实的跨版本表述，见`Bad case.md`的015；该限制尚未解决。

## 原注释需要更新

保留了用户注释。`scripts/pytorch_docs_answer_schema.py`中status旁的`# 两种模式`已与当前实现不一致，建议改为`# 三种状态：回答、澄清、证据不足`。原启动命令仍可用，但不传--index-dir时现在默认v4，而不是旧v1。
