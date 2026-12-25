const $ = id => document.getElementById(id);
const labels = {
  managed: '归档与自动压缩', recent: '最近三轮', layered: '旧分层状态',
  off: '单查询', multi_union: 'Multi-Query 去重', multi_rrf: 'Multi-Query ＋ RAG-Fusion',
  stepback_routed: '条件 Step-Back', stepback_all: '全量 Step-Back', multi_rrf_stepback: '多查询 ＋ 条件 Step-Back',
  reranker: 'Reranker 排序', rank_fusion: '检索与重排名次融合',
  answered: '基于证据回答', needs_clarification: '需要补充信息', insufficient_evidence: '知识证据不足'
};
let sessionId = localStorage.getItem('devtrace-session') || crypto.randomUUID();
localStorage.setItem('devtrace-session', sessionId);
let busy = false, health = null, lastMemory = null, archivedTurns = 0, messageNumber = 0;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function scrollChat() { $('chat').scrollTop = $('chat').scrollHeight; }
function resizeInput() {
  $('question').style.height = 'auto';
  $('question').style.height = Math.min($('question').scrollHeight, 180) + 'px';
}
function environment(env = {}) {
  $('known').textContent = ['PyTorch: ' + (env.pytorch_version || 'unknown'), 'CUDA: ' + (env.cuda_version || 'unknown'),
    '系统: ' + (env.os || 'unknown'), 'GPU: ' + (env.gpu || 'unknown')].join('\n');
}
function showMemory(stats = null) {
  if (stats) { lastMemory = stats; archivedTurns = stats.archived_turn_count ?? archivedTurns; }
  const policy = $('context-policy').value, s = lastMemory;
  $('policy-help').textContent = policy === 'managed'
    ? '完整原文归档，按预算选择历史。达到阈值后自动整理摘录。'
    : policy === 'recent' ? '只向模型提供最近三轮问答。切换策略不会补回从未保存的旧原文。'
      : '兼容旧版近期问答与任务状态，未使用 managed 的完整归档压缩流程。';
  const settings = health?.context_settings;
  $('compression-rule').textContent = policy === 'managed' && settings
    ? `较早历史 ≥ ${settings.compact_threshold} UTF-8 字节时自动整理；摘录上限 ${settings.summary_budget} 字节。压缩步骤不额外调用模型。` : '';
  if (policy !== 'managed') {
    $('memory-status').textContent = '已选择 ' + labels[policy] + '\n自动压缩未启用';
    return;
  }
  const lines = [`已归档 ${archivedTurns} 轮`];
  if (s) {
    lines.push('本轮近期窗口 ' + (s.recent_turns?.join('、') || '无'));
    lines.push(s.compaction_triggered ? '本轮已触发压缩' : '本轮未触发压缩');
    lines.push('已整理至第 ' + (s.compacted_through || 0) + ' 轮 · 摘录 ' + (s.summary_units || 0) + ' 字节');
    lines.push('本轮回查 ' + (s.recalled_turns?.map(n => '第 ' + n + ' 轮').join('、') || '无'));
  } else lines.push('发送问题后显示本轮窗口、压缩与回查情况');
  $('memory-status').textContent = lines.join('\n');
}
function availability() {
  $('controls').disabled = busy || !health;
  $('send').disabled = busy || !health;
  $('new').disabled = busy || !health;
  $('rerank').disabled = !health?.reranker_ready;
  $('evidence-ranking').disabled = !$('rerank').checked;
  if (!$('rerank').checked) $('evidence-ranking').value = 'reranker';
  $('trace').disabled = !$('generate').checked;
  if (!$('generate').checked) $('trace').checked = false;
  document.querySelectorAll('[data-question]').forEach(b => b.disabled = busy);
}
function addInline(parent, text, sourcePrefix) {
  const pattern = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\[\d+\])/g;
  let start = 0;
  for (const match of text.matchAll(pattern)) {
    parent.append(document.createTextNode(text.slice(start, match.index)));
    const token = match[0];
    if (token.startsWith('`')) parent.append(el('code', token.slice(1, -1)));
    else if (token.startsWith('**')) parent.append(el('strong', token.slice(2, -2)));
    else if (sourcePrefix) {
      const link = el('a', token);
      link.href = '#' + sourcePrefix + '-' + token.slice(1, -1);
      link.onclick = event => {
        const target = document.getElementById(link.hash.slice(1));
        if (target) { event.preventDefault(); target.closest('details').open = true; target.scrollIntoView({block: 'nearest'}); }
      };
      parent.append(link);
    } else parent.append(document.createTextNode(token));
    start = match.index + token.length;
  }
  parent.append(document.createTextNode(text.slice(start)));
}
function answerBody(text, sourcePrefix) {
  const body = el('div', undefined, 'answer-body');
  const parts = text.split(/```[^\n]*\n([\s\S]*?)```/g);
  parts.forEach((part, i) => {
    if (i % 2) { const pre = el('pre'); pre.append(el('code', part.trimEnd())); body.append(pre); }
    else part.split(/\n\s*\n/).filter(Boolean).forEach(paragraph => {
      const heading = /^#{1,6}\s/.test(paragraph);
      const p = el('p', undefined, heading ? 'answer-heading' : '');
      addInline(p, heading ? paragraph.replace(/^#{1,6}\s+/, '') : paragraph, sourcePrefix);
      body.append(p);
    });
  });
  return body;
}
function message(role, text, sourcePrefix) {
  const box = el('article', undefined, 'message ' + role);
  box.append(el('div', role === 'user' ? '你' : 'DevTrace', 'tag'));
  box.append(role === 'user' ? el('p', text) : answerBody(text, sourcePrefix));
  $('chat').append(box);
  return box;
}
function detail(parent, title) {
  const node = el('details'); node.append(el('summary', title)); parent.append(node); return node;
}
function table(parent, rows) {
  const node = el('table', undefined, 'run-table');
  rows.forEach(([key, value]) => {
    const tr = el('tr'); tr.append(el('td', key), el('td', String(value ?? '未记录'))); node.append(tr);
  });
  parent.append(node);
}
function sources(box, record, prefix) {
  if (!record.documents?.length) return;
  const section = detail(box, '查看本轮依据（' + record.documents.length + ' 条）');
  record.documents.forEach((doc, i) => {
    const item = el('div', undefined, 'source'); item.id = prefix + '-' + (i + 1);
    const link = el('a', '[' + (i + 1) + '] ' + (doc.document_title || doc.id) + ' · ' + (doc.software_version || '版本未知'));
    if (/^https?:\/\//i.test(doc.url || '')) { link.href = doc.url; link.target = '_blank'; link.rel = 'noopener noreferrer'; }
    item.append(link);
    const score = record.reranking?.candidates.find(c => c.id === doc.id);
    const decision = record.assembly?.decisions.find(c => c.id === doc.id && c.accepted);
    const reasons = {reranker_seed: '重排种子', rank_fusion_seed: '名次融合种子', additional_ranked_candidate: '按排名补齐',
      explicit_document_reference: '正文参考', adjacent_chunk_same_section: '同章节相邻片段'};
    const meta = [doc.id, doc.heading_path?.join(' > ')];
    if (score) meta.push('重排名次 ' + score.rerank_rank + ' · 原始相关分 ' + Number(score.rerank_score).toFixed(3));
    if (decision) meta.push((reasons[decision.reason] || decision.reason) + ' · ' + decision.tokens + ' 文档 tokens');
    item.append(el('p', meta.filter(Boolean).join('\n'), 'source-meta'), el('p', doc.contents));
    section.append(item);
  });
}
function diagnostics(box, r) {
  const section = detail(box, '查看本轮链路与上下文');
  if (r.retrieval_query) section.append(el('p', '独立检索问题\n' + r.retrieval_query, 'run-query'));
  const queries = r.retrieval_trace?.queries || [];
  if (queries.length > 1) section.append(el('p', '实际检索查询\n' + queries.map((q, i) => `${i + 1}. ${q}`).join('\n'), 'run-query'));
  if (r.retrieval_trace) table(section, [
    ['实际查询数', queries.length], ['每查询每路候选上限', r.candidate_depth],
    ['融合候选数', r.retrieval_trace.fused_candidates.length],
    ['重排候选数', r.reranking?.candidate_count ?? '未开启'],
    ['最终证据数', r.documents?.length || 0],
    ['证据顺序', r.evidence_selection ? '原查询检索与重排名次融合' : r.reranking ? 'Reranker 排序' : '检索排序'],
    ['文档 tokens', r.assembly ? `${r.assembly.used_document_tokens} / ${r.assembly.token_budget}` : '未执行重排组装']
  ]);
  const s = r.context_management;
  if (s) table(section, [
    ['历史策略', s.policy], ['归档轮数', s.archived_turn_count], ['当前任务', s.task_id],
    ['近期轮次', s.recent_turns?.join('、') || '无'], ['本轮触发压缩', s.compaction_triggered ? '是' : '否'],
    ['已整理至', '第 ' + (s.compacted_through || 0) + ' 轮'], ['摘录长度', (s.summary_units || 0) + ' UTF-8 字节'],
    ['回查旧轮次', s.recalled_turns?.join('、') || '无'],
    ['压缩额外模型调用', s.compaction_model_calls ?? 0]
  ]);
  if (r.generation) {
    table(section, [['字段校验', r.generation.schema_valid === true ? '通过' : r.generation.schema_valid === false ? '失败' : '未记录'],
      ['运行状态', r.status], ['回答调用输入 tokens', r.generation.usage?.input_tokens ?? r.generation.usage?.prompt_tokens],
      ['回答调用输出 tokens', r.generation.usage?.output_tokens ?? r.generation.usage?.completion_tokens]]);
    section.append(el('p', '字段与引用编号检查不证明结论有依据。结论级证据核验在离线评测中执行，本轮未自动进行语义审核。', 'muted'));
  }
  if (r.stage_timings_seconds) table(section, Object.entries(r.stage_timings_seconds).map(([key, value]) => [key, Number(value).toFixed(2) + ' 秒']));
}
function renderRun(data, ok) {
  const r = data.result, prefix = 'evidence-' + (++messageNumber);
  const d = r.generation?.structured_output;
  const failed = ['schema_validation_failed', 'citation_validation_failed', 'generation_failed'].includes(r.status);
  let text = r.clarification || r.generation_error || '检索已完成，可展开本轮依据查看。';
  if (d) {
    const items = (d.missing_information || []).map(s => '• ' + s).join('\n');
    text = d.status === 'answered' ? d.answer + (items ? '\n\n进一步定位需要\n' + items : '')
      : (d.status === 'needs_clarification' ? '请补充以下信息' : '现有知识证据不足，需要补充资料') + '\n' + items;
  }
  if (failed) text = r.generation_error || '本轮生成或校验未通过。原始结果已保留，请下载运行记录查看。';
  const box = message('assistant', text, failed ? null : prefix);
  const badge = el('span', failed ? '本轮未通过' : labels[d?.status || r.status] || '检索完成', 'badge' + (failed || d?.status !== 'answered' ? ' warn' : ''));
  box.insertBefore(badge, box.children[1]);
  environment(r.user_environment);
  showMemory(r.context_management);
  if (r.version_check?.has_version_mismatch) box.append(el('div', '用户 PyTorch ' + r.user_environment.pytorch_version + ' 与本轮文档版本不一致，跨版本适用性尚未验证。', 'notice'));
  sources(box, r, prefix); diagnostics(box, r);
  const foot = el('div', undefined, 'tag');
  const tokens = r.generation?.usage?.total_tokens;
  foot.append(document.createTextNode(Number(data.seconds).toFixed(1) + ' 秒' + (tokens ? ' · 回答调用 ' + tokens + ' tokens' : '') + ' · '));
  const link = el('a', '下载本轮记录'); link.href = data.record_url; foot.append(link); box.append(foot);
  if (!ok) $('error').textContent = '本轮处理未通过，原始记录已保留。';
}
async function restore() {
  const response = await fetch('/api/sessions/' + sessionId);
  if (!response.ok) throw new Error('历史恢复失败，请稍后刷新页面。');
  const session = await response.json();
  environment(session.user_environment);
  $('chat').replaceChildren();
  archivedTurns = session.total_turns || 0; lastMemory = null;
  if (session.context_policy) $('context-policy').value = session.context_policy;
  (session.turns || []).forEach(t => { message('user', t.query); if (t.assistant) message('assistant', t.assistant); });
  if (session.total_turns > session.turns.length) $('hint').textContent = `页面恢复最近 ${session.turns.length} 轮，完整历史仍在归档中`;
  showMemory(); scrollChat();
}
function setBusy(value) {
  busy = value; document.body.classList.toggle('is-busy', value);
  $('chat').setAttribute('aria-busy', String(value)); availability();
}
$('question').addEventListener('input', resizeInput);
$('question').addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault(); if (!$('send').disabled) $('form').requestSubmit();
  }
});
$('settings-toggle').onclick = () => {
  const open = document.body.classList.toggle('settings-open'); $('settings-toggle').setAttribute('aria-expanded', String(open));
};
$('context-policy').onchange = () => showMemory();
$('rerank').onchange = availability;
$('generate').onchange = availability;
$('new').onclick = () => {
  if (busy) return;
  sessionId = crypto.randomUUID(); localStorage.setItem('devtrace-session', sessionId);
  archivedTurns = 0; lastMemory = null; $('chat').replaceChildren(); environment(); showMemory();
  ['pytorch', 'cuda', 'os', 'gpu'].forEach(key => $(key).value = '');
  $('error').replaceChildren(); $('question').value = ''; $('hint').textContent = '本轮引用仅对应本轮证据';
  resizeInput(); $('question').focus();
};
document.querySelectorAll('[data-question]').forEach(b => b.onclick = () => { $('question').value = b.dataset.question; resizeInput(); $('question').focus(); });
$('form').onsubmit = async event => {
  event.preventDefault(); if (busy || !health) return;
  const query = $('question').value.trim(); if (!query) return;
  const payload = {query, session_id: sessionId, context_policy: $('context-policy').value,
    query_expansion: $('query-expansion').value, evidence_ranking: $('evidence-ranking').value,
    rerank: $('rerank').checked, extract_environment: $('extract').checked, generate: $('generate').checked, trace: $('trace').checked};
  [['pytorch', 'pytorch_version'], ['cuda', 'cuda_version'], ['os', 'target_os'], ['gpu', 'target_gpu']].forEach(([id, key]) => {
    if ($(id).value.trim()) payload[key] = $(id).value.trim();
  });
  setBusy(true); $('error').replaceChildren(); message('user', query); scrollChat();
  $('hint').textContent = '正在分析问题、检索证据与处理上下文…';
  try {
    const response = await fetch('/api/query', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
    const data = await response.json();
    if (!data.result) {
      $('error').textContent = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail || data);
      if (data.record_url) { const link = el('a', ' 下载失败记录'); link.href = data.record_url; $('error').append(link); }
      return;
    }
    renderRun(data, response.ok); $('question').value = '';
    ['pytorch', 'cuda', 'os', 'gpu'].forEach(key => $(key).value = '');
  } catch (error) { $('error').textContent = error.message; }
  finally { setBusy(false); resizeInput(); scrollChat(); $('hint').textContent = '本轮引用仅对应本轮证据'; }
};
async function init() {
  try {
    const response = await fetch('/health'); if (!response.ok) throw new Error('服务未就绪');
    health = await response.json();
    $('state').textContent = '已就绪 · ' + health.corpus_count + ' 条语料';
    for (const [id, key] of [['context-policy', 'context_policy'], ['query-expansion', 'query_expansion'], ['evidence-ranking', 'evidence_ranking']]) {
      $(id).value = health.web_defaults[key];
    }
    $('rerank').checked = health.reranker_ready;
    const p = health.pipeline;
    $('pipeline').textContent = `BM25 ＋ BGE-M3 → RRF\n每路 ${p.candidate_depth} 条候选\n${p.assembly_policy} · 最多 ${p.context_limit} 条证据\n文档预算 ${p.context_token_budget} tokens`;
    await restore(); availability();
  } catch (error) { $('state').textContent = '连接失败'; $('error').textContent = error.message; }
}
init();
