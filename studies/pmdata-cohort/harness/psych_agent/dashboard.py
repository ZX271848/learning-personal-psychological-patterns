"""Read-only loopback dashboard. Private raw cases and conversations are not served."""
import json
import math
import re
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>个人解释学习 · SENTIP</title><style>
:root{color-scheme:light;font-family:Inter,"Microsoft YaHei",system-ui,sans-serif;color:#233038;background:#f3f5f3}*{box-sizing:border-box}body{margin:0}header{padding:30px max(24px,calc((100vw - 1160px)/2));background:#193d36;color:#edf5ed}h1{font-size:26px;font-weight:600;margin:0 0 10px}header p{margin:0;color:#c2d5cb;line-height:1.6}main{max-width:1208px;margin:auto;padding:24px}button{font:inherit;cursor:pointer;border:1px solid #ccd8d0;border-radius:9px;padding:9px 14px;background:white;color:#244e42}button.selected{background:#245448;color:white}.page-link{display:inline-block;text-decoration:none;color:#244e42;background:white;border:1px solid #ccd8d0;border-radius:9px;padding:9px 14px}.page-link:focus{outline:2px solid #245448}.tabs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:20px}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.stat,.card{border:1px solid #dae2dc;background:#fff;border-radius:12px;padding:18px}.stat strong{display:block;font-size:27px;margin-top:8px}.muted{color:#687970;font-size:13px}.note{background:#e7eee8;border-left:3px solid #587963;padding:13px 16px;line-height:1.7;margin:18px 0}.cards{display:grid;grid-template-columns:1fr 1fr;gap:14px}h2{font-size:18px;margin:24px 0 14px}h3{font-size:16px;margin:10px 0;line-height:1.6}p{line-height:1.75}.tag{display:inline-block;font-size:12px;border-radius:20px;padding:4px 9px;background:#e3eee8;color:#315c45;margin-right:6px}.phenomenon{background:#f2ebdc;color:#8a672c}.direction{background:#edf0f5;color:#425a83}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f4;padding:12px;border-radius:8px;font:12px/1.65 monospace;max-height:330px;overflow:auto}details{margin-top:12px}summary{cursor:pointer;color:#42624e}table{width:100%;border-collapse:collapse;font-size:13px}td,th{text-align:left;border-bottom:1px solid #e0e6e1;padding:10px 8px}th{color:#687970;font-weight:500}.empty{padding:30px;border:1px dashed #bdcdbf;border-radius:12px;color:#687970}.error{color:#9e463d}footer{font-size:12px;color:#78877c;margin:25px 0}@media(max-width:750px){.grid,.cards{grid-template-columns:1fr 1fr}.cards{grid-template-columns:1fr}main{padding:16px}header{padding:24px 16px}}
</style><header><h1>个人解释学习</h1><p>SENTIP · 瑞士孕妇队列 · 解释、画像与新特征共同演化</p></header><main>
<div class="tabs" id="tabs"></div><div id="content" class="empty">正在读取本地学习记录…</div><footer id="foot"></footer></main>
<script>
let selected=null;const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=x=>typeof x==='number'?(100*x).toFixed(1)+'%':'—';const num=x=>typeof x==='number'?x.toLocaleString():'—';
function stackingPanel(r){
 const s=r.stacking;if(!s)return '';const d=s.diagnostics||{},a=d.stacking||{},b=d.background||{};
 const f=x=>typeof x==='number'?x.toFixed(3):'—';
 return '<h2>最终预测组合 · Stacking</h2><div class="card"><p>开发样本 '+num(s.n_fit)+' · 组合层分折检验 '+num(a.n_labeled)+' 个样本</p><p>组合准确率 '+pct(a.accuracy)+' · 只选个人背景最多类 '+pct(b.accuracy)+'<br>对数损失 '+f(a.log_loss)+' · 背景对数损失 '+f(b.log_loss)+'</p><p class="muted">这些分折只检验组合层。解释已经看过开发数据，不是整个 agent 的独立泛化结果。权重表示联合预测贡献，不是解释为真的概率。</p><table><thead><tr><th>假设</th><th>主张</th><th>匹配次数</th><th>预测权重</th></tr></thead><tbody>'+(d.weights||[]).map(w=>'<tr><td>'+esc(w.id)+'</td><td>'+esc(claimName(w))+'</td><td>'+num(w.n_matched)+'</td><td>'+f(w.weight)+'</td></tr>').join('')+'</tbody></table></div>';
}
function claimName(h){const d=['up','down','flat'].includes(h?.direction)?h.direction:null;if(!d)return '主张方向未记录';return h.polarity==='exclude'?'通常不意味着 '+d:h.polarity==='support'?'支持 '+d:d+'（旧记录未标注主张极性）'}
function acceptanceName(row){if(!row)return '该轮尚无已保存的结束记录';const names={accepted_informative_claim:'接受新的有效关联主张',no_qualified_candidate:'没有候选通过统计准入',final_claim_gate_failed:'最终集合未通过统计准入',quality_cleanup:'清退不再符合统计准入的画像',quality_cleanup_empty_fallback:'清退后保留空模型'};const reason=names[row.acceptance_reason]||(row.model_changed===true?'个人模型已更新':row.model_changed===false?'保留原模型':'模型是否变化未记录');return (row.accepted_id?'接受 '+row.accepted_id+' · ': '未记录新增接受 · ')+reason}
function statisticalName(value){if(!value)return '此快照未记录';if(value.complete===false)return '验证未完成';return value.passed===true?'通过统计准入（不等于已被接受）':value.passed===false?'未通过统计准入':'状态未记录'}
function empiricalPanel(f){const s=f.empirical_support;if(!s)return '<p class="muted">此记录未保存三类分布及基础比例反馈，不从旧准确率补造。旧方向口径：匹配后落在声明方向的比例 '+pct(f.fit_precision)+' · 该方向召回率 '+pct(f.fit_recall)+'；这不是排除主张的准确率。</p>';const messages={above_base_rate:'该主张比其基础比例更常成立：开发期正向关联。',at_or_below_base_rate:typeof s.claim_excess==='number'&&s.claim_excess<0?'相对当前主张呈反向线索；不能据此自动改成另一单标签。':'该主张未超过其基础比例。',no_matches:'没有匹配的有标签观察，尚无支持或反对结论。',no_labeled_rows:'没有可用标签，尚无支持或反对结论。',degenerate_base_rate:'基础比例全有或全无，无法形成可比较的富集结论。',incomplete:'验证不完整，不作支持或反对结论。'};let html='<p><strong>主张：</strong>'+esc(claimName(s))+'</p>'+(s.polarity==='exclude'?'<p class="muted">排除 '+esc(s.direction)+' 仍可能是 '+['up','down','flat'].filter(x=>x!==s.direction).join(' 或 ')+'，不自动确定为其中一类。</p>':'')+'<p>同一开发表有标签观察 '+num(s.n_labeled)+' · 本画像匹配 '+num(s.n_matched)+'</p><table><thead><tr><th>类别</th><th>开发基础比例</th><th>匹配后的比例</th></tr></thead><tbody>'+['up','down','flat'].map(label=>'<tr><td>'+label+'</td><td>'+pct(s.base_rates?.[label])+' ('+num(s.base_counts?.[label])+')</td><td>'+pct(s.matched_rates?.[label])+' ('+num(s.matched_counts?.[label])+')</td></tr>').join('')+'</tbody></table><p><strong>'+esc(messages[s.status]||'支持状态未记录。')+'</strong></p>';if(!['incomplete','no_labeled_rows','no_matches'].includes(s.status))html+='<p>匹配后主张成立 '+pct(s.claim_rate)+' · 主张基础比例 '+pct(s.claim_base_rate)+' · 差值 '+(typeof s.claim_excess==='number'?(s.claim_excess>=0?'+':'')+(100*s.claim_excess).toFixed(1)+' 个百分点':'—')+'<br>支持 / 反对该主张：'+num(s.claim_support_count)+' / '+num(s.claim_oppose_count)+'</p><details><summary>基率校正指标</summary><p>校正支持率 '+pct(s.balanced_support_rate)+' · 相对基础比例倍数 '+(typeof s.claim_lift==='number'?s.claim_lift.toFixed(2):'—')+'<br>有符号互信息 '+(typeof s.signed_mi==='number'?s.signed_mi.toFixed(4)+' bits':'—')+'</p></details>';return html+'<p class="muted">这些是该画像在开发数据上的关联，不证明心理机制，也不等于已进入个人模型。</p>'}
function featureChecks(f){const n=f.known_answer_check_count;if(typeof n!=='number')return '已知答案检查：未记录';if(n===0)return '已知答案检查：未声明';return f.known_answer_check_status==='passed_at_save'?`保存时通过 ${n} 项已知答案检查`:`已声明 ${n} 项已知答案检查，结果未记录`}
function featureParents(f){return Array.isArray(f.parent_feature_ids)?(f.parent_feature_ids.length?`来源版本：${f.parent_feature_ids.length} 个`:'来源版本：未声明'):'来源版本：未记录'}
function featureTask(task,index,features){const status={running:'处理中',complete:'已交付',incomplete:'未完成',interrupted:'已中断',unknown:'状态未记录'}[task.status]||'状态未记录',counts=task.tool_counts||{},tools={catalog:'查方法/说明',read_cases:'读开发资料',develop_feature:'开发方法',inspect_feature:'检查取值',compare_features:'比较方法',finish:'交付',invalid_envelope:'解析动作',other:'其他工具'},outcomes={success:'成功',error:'失败',new:'保存新版本',reused:'复用已有版本',unknown:'结果未确认'},known=new Set(features.map(f=>f.id));return `<article class="card"><span class="tag">特征任务 ${index+1} · ${esc(status)}${task.role?' · '+esc(aimName(task.role)):''}</span><h3>${esc(task.question||'测量需求未记录')}</h3><p class="muted">决策 ${num(task.decision_calls)} / ${num(task.max_decision_calls)} · 实际模型请求 ${num(task.model_calls)}<br>生成 token ${num(task.generated_tokens)} · 预算记账 ${num(task.charged_generation_tokens)} / ${num(task.max_generation_tokens)}</p><p>开发成功 ${num(counts.develop_success)} 次：新版本 ${num(counts.develop_new_version)}，明确复用 ${num(counts.develop_reused_version)}，来源未记录 ${num(counts.develop_origin_unknown)}<br>比较成功 ${num(counts.compare_success)} 次 · 工具错误 ${num(counts.tool_errors)} 次</p>${task.limitation?'<p><strong>限制或未完成原因：</strong>'+esc(task.limitation)+'</p>':''}<p class="muted">输出方法：${(task.feature_ids||[]).length?(task.feature_ids||[]).map(id=>known.has(id)?'<a href="'+esc(featureHref(id))+'">'+esc(id)+'</a>':esc(id)).join('、'):'尚无输出或未记录'}</p>${(task.activity||[]).length?'<details><summary>最近工具动作</summary><p>'+task.activity.map(x=>esc((tools[x.tool]||'其他工具')+'：'+(outcomes[x.outcome]||'结果未确认'))).join(' → ')+'</p></details>':''}</article>`}
function hypothesis(h){return `<article class="card"><span class="tag ${h.kind==='phenomenon'?'phenomenon':''}">${h.kind==='natural'?'自然解释':'现象'}</span><span class="tag direction">${esc(claimName(h))}</span><h3>${esc(h.explanation)}</h3><p>${esc(h.portrait)}</p><div class="muted">${esc(h.id)} · 特征 ${(h.feature_ids||[]).length} 项</div><details><summary>查看引用与修订信息</summary><pre>${esc(JSON.stringify({feature_ids:h.feature_ids,replace_ids:h.replace_ids,evidence_refs:h.evidence_refs,aim:h.aim},null,2))}</pre></details></article>`}
const aimName=x=>({supplement:'补充',refine:'优化',replace:'替代',unify:'统一',main:'主流程',unclear:'无法明确归类'}[x]||x||'未记录');
const admissionName=x=>({admit:'语义通过，可验证',revise:'需要修订',skip:'换方向',pending:'等待审查',superseded:'已被新版本替代'}[x]||'未记录');
function admissionPanel(r){const policy=r.admission_policy,history=r.admission_history,b=r.exploration_budget;let html='<h2>语义准入与探索余量</h2>';if(!policy||policy.enabled!==true)return html+'<div class="empty">'+(policy?.enabled===false?'本次运行未启用语义准入审查。':'此记录未包含准入协议；不补写旧运行的审查结果。')+'</div>';html+='<p class="muted">每路最多 '+num(policy.lineages_per_aim)+' 个实质方向，每个方向允许 '+num(policy.revisions_per_lineage)+' 次修订。准入只判断候选是否值得验证，不代表已获得预测证据。</p>';if(b){html+='<div class="card"><p>当前路剩余调用 '+num(b.remaining_calls)+' 次 · 本轮剩余生成 token '+num(b.remaining_round_tokens)+'</p><table><thead><tr><th>探索任务</th><th>可新开方向</th><th>当前版本可修订</th><th>审查状态</th></tr></thead><tbody>'+Object.entries(b.by_aim||{}).map(([aim,x])=>'<tr><td>'+esc(aimName(aim))+'</td><td>'+num(x.lineages_remaining)+'</td><td>'+num(x.repair_remaining)+'</td><td>'+esc(admissionName(x.current_review))+'</td></tr>').join('')+'</tbody></table><p class="muted">余量是最近一次记录的工具预算；已准入或等待审查的候选会占用该路位置。</p></div>'}html+=(history||[]).length?'<div class="cards">'+history.slice().reverse().map(x=>'<article class="card"><span class="tag">'+esc(admissionName(x.decision))+'</span><span class="muted">本次第 '+num(x.round)+' 轮 · '+esc(aimName(x.aim))+'</span>'+(x.actual_aim&&x.actual_aim!==x.aim?'<p><strong>任务不符：</strong>本路是'+esc(aimName(x.aim))+'；审查认为实际是'+esc(aimName(x.actual_aim))+'。</p>':'')+'<p>'+esc(x.basis||'理由未记录')+'</p>'+(x.revision_request?'<p><strong>下一步：</strong>'+esc(x.revision_request)+'</p>':'')+'<div class="muted">'+esc(x.candidate_id||'候选编号未记录')+(typeof x.revision_index==='number'?' · '+(x.revision_index===0?'初次版本':'修订版本'):'')+'</div></article>').join('')+'</div>':'<div class="empty">尚无已记录的准入决定。</div>';return html}
function rolesPanel(r){if(!Array.isArray(r.search_roles))return '';const statuses={pending:'已分配，尚未交付',complete:'本轮已交付',incomplete:'需恢复',running:'探索中',unknown:'未记录'};return '<h2>'+(r.search_roles.length===1?'该角色最近的工作':'四路独立搜索')+'</h2><div class="cards">'+r.search_roles.map(x=>{const b=x.budget||{},own=(b.by_aim||{})[x.aim]||{},h=x.latest_proposal,v=x.latest_review;return '<article class="card"><h3>'+esc(aimName(x.aim))+' <span class="tag">'+esc(statuses[x.status]||'未记录')+'</span></h3><p class="muted">'+(x.checkpoint_exists?'独立上下文记录已建立':'独立上下文尚无记录')+(x.scheduled===false?' · 本轮未分配':'')+'<br>该路已完成 '+num(x.completed_rounds)+' 轮'+(typeof x.active_round==='number'?' · 正在第 '+num(x.active_round)+' 轮':'')+'<br>上下文消息 '+num(x.context_messages)+' 条 · 最近实际提示 '+num(x.last_prompt_tokens)+' token</p><p>最近记录的剩余调用 '+num(b.remaining_calls)+' 次 · 剩余生成 '+num(b.remaining_generation_tokens)+' token<br>可新开方向 '+num(own.lineages_remaining)+' · 当前可修订 '+num(own.repair_remaining)+'</p>'+(h?'<p><strong>最新提案：</strong>'+esc(h.explanation)+' <span class="tag direction">'+esc(claimName(h))+'</span></p>':'<p class="muted">尚无已记录提案。</p>')+(v?'<p><strong>'+esc(admissionName(v.decision))+'：</strong>'+esc(v.basis)+(v.revision_request?'<br>'+esc(v.revision_request):'')+'</p>':'')+((x.experience||[]).length?'<details open><summary>该路的短经验</summary>'+x.experience.map(e=>'<p>'+esc(e.text)+(e.revision_request?'<br>'+esc(e.revision_request):'')+'</p>').join('')+'</details>':'<p class="muted">尚未记录可展示的短经验。</p>')+'</article>'}).join('')+'</div><p class="muted">各路状态和上下文计数来自各自的独立检查点；余量是最近记录值。这里展示短产物，不展开完整对话。</p>'}
function piDirection(d){return d?'<p><strong>PI 研究方向 · '+esc(d.recipient==='all'?'全部角色':aimName(d.recipient))+'：</strong>'+esc(d.guidance)+'</p><p class="muted">研究方向建议，不是已验证的心理机制或经验事实。</p>':''}
function modelReviewPanel(r){const tasks=r.model_reviews||[];if(!tasks.length)return '';const names={pending:'待负责人核查',awaiting_review:'发现已提交，待独立审查',retain_checked:'审查支持保留，待本轮确认',retain_confirmed:'已复查保留',withdrawal_pending:'建议撤回，待剩余模型确认',withdrawn:'已撤回',revision_needed:'待正常优化／替代／合并',unresolved:'尚未查清',superseded:'已由新条目替代',inactive:'条目已不在当前模型'};return '<h2>旧模型复查</h2><p class="muted">会议提出疑问，负责人核查，独立审查复核。未解决不等于已修复；批评本身不删除条目。</p>'+tasks.map(t=>'<div class="card"><p><strong>'+esc(names[t.status]||t.status)+'</strong> · '+esc(aimName(t.owner))+' · 第 '+num(t.source_round)+' 轮提出</p><p>'+esc(t.target_id)+'：'+esc(t.question)+'</p>'+(t.finding?.reason?'<p>核查发现：'+esc(t.finding.reason)+'</p>':'')+(t.reviewer?.basis?'<p>独立审查：'+esc(t.reviewer.basis)+'</p>':'')+(t.reviewer?.revision_request?'<p>未决依据／处理要求：'+esc(t.reviewer.revision_request)+'</p>':'')+(t.replacement_id?'<p>替代条目：'+esc(t.replacement_id)+'</p>':'')+'</div>').join('')}
function councilPanel(r){return modelReviewPanel(r)+councilDiscussionPanel(r)}
function councilDiscussionPanel(r){const c=r.council;if(!c)return '';const statuses={complete:'已完成',completed:'已完成',deferred:'本轮暂缓',not_needed:'本轮未触发',incomplete:'未完成'};let html='<h2>本次第 '+num(r.council_round)+' 轮会议</h2><div class="card"><p>状态：'+esc(statuses[c.status]||'未记录')+(c.reason?' · '+esc(c.reason):'')+'</p>';const voices=c.voices||{};for(const [aim,v] of Object.entries(voices))html+='<p><strong>'+esc(aimName(aim))+'：</strong>'+esc(v.critical_point)+'<br><span class="muted">经验：'+esc(v.lesson)+'</span><br>'+(v.vote?'复议票：'+esc(v.vote.candidate_id)+' → '+esc(aimName(v.vote.correct_aim))+'；'+esc(v.vote.reason):'未投复议票')+'</p>';if(c.pi){html+=piDirection(c.pi.research_direction);html+='<p><strong>保留的分歧：</strong>'+((c.pi.disagreements||[]).map(esc).join('；')||'未记录分歧')+'</p>';const n=c.pi.reconsideration;html+='<p><strong>PI 提名：</strong>'+(n?esc(n.candidate_id)+' → '+esc(aimName(n.correct_aim))+'<br>'+esc(n.appeal)+(n.revision_request?'<br>修改要求：'+esc(n.revision_request):''):'没有提名')+'</p>'}const a=c.reconsideration;if(a)html+='<p><strong>复议后处理：</strong>'+esc(a.status)+(a.reason?' · '+esc(a.reason):'')+(a.review?'<br>'+esc(admissionName(a.review.decision))+'：'+esc(a.review.basis)+(a.review.revision_request?'<br>'+esc(a.review.revision_request):''):'')+'</p>';return html+'<p class="muted">投票和 PI 提名只是复议建议。候选仍需通过独立准入审查及原有统计验证，会议不增加修订额度。</p></div>'}
let latestData=null;
const routeAims=['supplement','refine','replace','unify'];
const statusName=x=>({pending:'等待探索',complete:'已交付',incomplete:'需恢复',running:'探索中'}[x]||'未记录');
function routeState(){const raw=typeof location==='undefined'?'':location.hash.slice(1);if(raw.startsWith('feature-'))return {page:'features',feature:raw.slice(8)};const q=Object.fromEntries(raw.split('&').filter(Boolean).map(part=>{const i=part.indexOf('=');try{return [decodeURIComponent(i<0?part:part.slice(0,i)),decodeURIComponent(i<0?'':part.slice(i+1))]}catch{return ['','']}}));return {page:q.page||'overview',run:q.run,aim:routeAims.includes(q.aim)?q.aim:null,source:q.source,feature:q.feature}}
function href(r,page='overview',aim=null,feature=null){return '#'+Object.entries({run:r.key,source:r.source_experiment,page,aim,feature}).filter(([,v])=>v).map(([k,v])=>k+'='+encodeURIComponent(v)).join('&')}
function link(r,page,label,aim=null,feature=null){return '<a class="page-link" href="'+esc(href(r,page,aim,feature))+'">'+esc(label)+'</a>'}
function featureHref(id){const r=latestData?.runs?.find(x=>x.key===selected);return r?href(r,'features',null,id):'#feature-'+encodeURIComponent(id)}
function subnav(r){return '<nav class="tabs" aria-label="学习页面">'+link(r,'overview','总览')+(r.search_roles||[]).map(x=>link(r,'role',aimName(x.aim),x.aim)).join('')+link(r,'council','会议')+link(r,'model','个人模型')+link(r,'features','特征与工具')+link(r,'admission','审查')+link(r,'validation','验证记录')+'</nav>'}
function sourceLine(r){return '<p class="muted">当前运行：'+esc(r.source_experiment||'来源未记录')+(typeof r.prior_attempted_rounds==='number'?' · 历史已尝试 '+num(r.prior_attempted_rounds)+' 轮':'')+(r.start_mode==='empty_restart'?' · 本次从空模型第 1 轮重新开始':'')+((r.superseded_experiments||[]).length?'<br>保留的旧运行：'+r.superseded_experiments.map(esc).join('、')+'；此页未混入它们的模型和分数。':'')+'</p>'+(r.status==='paused'?'<p class="note">此运行已暂停，下方为暂停时保存的指令、经验与产物。</p>':'')}
function usageStats(r){const u=r.inference||{},m=r.model||[];return '<div class="grid"><div class="stat"><span class="muted">本次已完成轮次 / '+num(r.round_limit)+'</span><strong>'+num(r.completed_rounds)+'</strong></div><div class="stat"><span class="muted">自然解释 / 现象</span><strong>'+m.filter(x=>x.kind==='natural').length+' / '+m.filter(x=>x.kind==='phenomenon').length+'</strong></div><div class="stat"><span class="muted">可复用特征</span><strong>'+num(r.feature_count)+'</strong></div><div class="stat"><span class="muted">'+(r.inference_source==='global_ledger'?'实际生成 token（已完成）':'记录的累计生成 token')+'</span><strong>'+num(u.completion_tokens??r.generated_tokens)+'</strong>'+(r.inference_source==='global_ledger'?'<span class="muted">进行中 '+num(u.pending_calls)+' 次不计入；仅累计已返回的用量'+(u.completed_without_usage?'，另有 '+num(u.completed_without_usage)+' 次结束请求未返回用量':'')+'</span>':'')+'</div></div>'}
function councilSummary(r){const c=r.council;if(!c)return '<div class="empty">尚无会议记录。</div>';const n=c.pi?.reconsideration;return '<div class="card"><p>本次第 '+num(r.council_round)+' 轮 · '+esc(({complete:'会议已完成',completed:'会议已完成',not_needed:'本轮未触发',deferred:'本轮暂缓',incomplete:'会议未完成'})[c.status]||'状态未记录')+'</p>'+piDirection(c.pi?.research_direction)+(n?'<p>PI 提名：'+esc(n.candidate_id)+' → '+esc(aimName(n.correct_aim))+'</p>':'')+link(r,'council','查看四路意见与 PI 处理')+'</div>'}
function overview(r){let html=usageStats(r)+'<div class="note">状态：'+esc(r.status)+(r.error?'<br><span class="error">'+esc(r.error)+'</span>':'')+'</div>';if(Array.isArray(r.search_roles)){html+='<h2>四路独立搜索</h2><div class="cards">'+r.search_roles.map(x=>'<article class="card"><h3>'+esc(aimName(x.aim))+' · '+esc(statusName(x.status))+'</h3><p class="muted">已完成 '+num(x.completed_rounds)+' 轮'+(x.scheduled===false?' · 本轮未分配':'')+'</p><p>最近记录的本路剩余调用 '+num(x.budget?.remaining_calls)+' 次 · 剩余生成 '+num(x.budget?.remaining_generation_tokens)+' token</p>'+link(r,'role','查看'+aimName(x.aim)+'的工作摘要',x.aim)+'</article>').join('')+'</div>'}else html+='<div class="note">旧运行未记录四路独立上下文。其模型、工具和审查仍可从上方页面查看。</div>';return html+'<h2>会议摘要</h2>'+councilSummary(r)+'<p class="muted">各路的工作摘要、经验和候选位于各自页面。总计只读取根账本，不重复相加角色镜像。</p>'}
function roleBudget(x){const b=x.budget||{},independent=x.task_budget_protocol==='independent-task-budgets-v1'&&b.quota_scope==='role_round',u=x.inference||{};return '<h2>本路额度</h2><div class="card"><p>'+ (independent?'本路本轮独立额度：预算占用 '+num(b.charged_explorer_tokens)+' / '+num(b.generation_limit)+' token · 剩余 '+num(b.remaining_generation_tokens):'此记录未确认独立额度协议；以下为当时记录的余量。剩余生成 '+num(b.remaining_generation_tokens))+'</p><p>最近记录的剩余调用 '+num(b.remaining_calls)+' 次</p><p class="muted">'+(b.accounting_source==='explorer_ledger'?'余额来自本次快照读取的探索账本，含未结算请求的预留；子任务不扣此余额。':'余额为最近一次工具记录，可能早于在途或失败请求。')+'</p>'+(independent?'<p class="muted">特征、审查、验证任务分别计费，不从本路探索额度扣除。</p>':'')+Object.entries(b.delegated_usage||{}).map(([k,v])=>'<span class="tag">'+esc(({feature_agent:'特征任务',admission:'审查',matcher:'验证'})[k]||k)+' '+num(v)+'</span>').join('')+'<p class="muted">本路探索与直接子任务已返回的实际生成 '+num(u.completion_tokens)+' token · 已结束请求 '+num(u.calls)+' 次 · 进行中 '+num(u.pending_calls)+' 次。此处是角色镜像，不额外加到总计。</p></div>'}
function inboxPanel(x){const peers=x.inbox||[],directions=x.research_directions||[];return '<h2>收到的会议建议</h2>'+(peers.length||directions.length?'<div class="cards">'+directions.map(n=>'<article class="card"><span class="tag">PI 研究方向 · 第 '+num(n.round)+' 轮</span><p>'+esc(n.guidance)+'</p><p class="muted">已写入本角色收件箱的研究建议，不是经验事实或机制证明。</p></article>').join('')+peers.map(n=>'<article class="card"><span class="tag">来自 '+esc(aimName(n.source))+' · 第 '+num(n.round)+' 轮</span><p>'+esc(n.text)+'</p><p class="muted">'+esc(n.candidate_id||'角色职责建议')+' · 待判断建议，未验证事实</p></article>').join('')+'</div>':'<div class="empty">尚无已记录的定向会议建议。</div>')}
function rolePage(r,aim){const x=(r.search_roles||[]).find(x=>x.aim===aim);if(!x)return '<div class="empty">本次记录没有该角色的独立检查点页面。</div>';return '<h2>'+esc(aimName(aim))+' · 当前工作摘要</h2><p class="muted">这是该角色已保存的任务、状态和短产物，并非完整对话上下文。</p><div class="tabs">'+link(r,'features','该路特征子任务',aim)+link(r,'admission','该路审查',aim)+link(r,'validation','该路开发反馈',aim)+'</div><div class="card"><h3>任务与边界</h3>'+(x.task?'<p>'+esc(x.task)+'</p>':'<p class="muted">此快照未记录该路任务原文；不以当前代码补写旧运行指令。</p>')+'<p class="muted">上下文消息 '+num(x.context_messages)+' 条 · 最近实际提示 '+num(x.last_prompt_tokens)+' token · 已保存压缩 '+num(x.compactions)+' 次</p>'+(x.admission_policy?'<p>最多 '+num(x.admission_policy.lineages_per_aim)+' 个实质方向，每个方向最多修订 '+num(x.admission_policy.revisions_per_lineage)+' 次。</p>':'')+'</div>'+roleBudget(x)+rolesPanel({...r,search_roles:[x]})+inboxPanel(x)+'<h2>本路候选</h2><div class="cards">'+((x.proposals||[]).length?x.proposals.map(hypothesis).join(''):'<div class="empty">尚无已记录候选。</div>')+'</div><p>'+link(r,'validation','查看这一路收到的匹配理由与不足',aim)+'</p>'}
function learningPanel(x,r){const labels={support_refs:'原方向一致的旧口径理由',oppose_refs:'原方向不一致的旧口径理由',uncertain_refs:'无法确定是否匹配',not_fit_refs:'画像未匹配'};let html='<h2>'+esc(aimName(x.aim))+' · 已收到的开发反馈</h2>';if(!(x.learning_feedback||[]).length)return html+'<div class="empty">尚无已保存并送回该路的完整开发反馈；不据此推断候选已被证伪。</div>';for(const n of x.learning_feedback){const round=(r?.rounds||[]).find(row=>row.round===n.round);html+='<div class="card"><p>本次第 '+num(n.round)+' 轮 · <strong>个人模型接受记录：</strong>'+esc(acceptanceName(round))+'</p>';for(const f of n.development_feedback||[]){const review=(x.admission_history||[]).slice().reverse().find(v=>v.candidate_id===f.candidate_id);html+='<h3>'+esc(f.candidate_id)+'</h3><p class="muted">语义审查：'+esc(review?admissionName(review.decision):'该候选审查记录未包含在此快照')+'<br>本轮统计准入：'+esc(statisticalName(round?.statistical_gate?.candidates?.[f.candidate_id]))+'</p>'+empiricalPanel(f)+'<p class="muted">来源：'+esc(f.source?.phase)+' / '+esc(f.source?.evaluation)+'。保留原共享画像池的判断语境，不是最终独立确认。</p>';for(const key of Object.keys(labels))html+='<p><strong>'+labels[key]+' '+num(f.reference_counts?.[key])+'：</strong>'+((f.reasons?.[key]||[]).map(esc).join('；')||'未保存短理由')+'</p>'}html+='<p class="muted">'+esc(n.feedback_instruction||'开发反馈不证明心理机制；可以修订观察，也可以停止。')+'</p></div>'}return html}
function featurePage(r,route){const aim=route.aim,tasks=(r.feature_tasks||[]).filter(x=>!aim||x.role===aim),known=r.features||[];let features=known;if(aim){const ids=new Set(tasks.flatMap(t=>t.feature_ids||[]));for(const p of ((r.search_roles||[]).find(x=>x.aim===aim)?.proposals||[]))for(const id of p.feature_ids||[])ids.add(id);features=known.filter(f=>ids.has(f.id))}if(route.feature)features=known.filter(f=>f.id===route.feature);let html='<h2>'+(aim?esc(aimName(aim))+' · ':'')+'隔离特征子任务</h2><p class="muted">仅展示该页所属任务的测量需求、产物和动作计数；不引入子任务完整对话或原始数据。</p>';const counts=(r.feature_experiment_counts||[]).filter(x=>!aim||x.role===aim);if(counts.length)html+='<p class="muted">比较报告来源：'+counts.map(x=>esc(aimName(x.role))+' '+num(x.count)+' 份').join(' · ')+'</p>';html+=Array.isArray(r.feature_tasks)?(tasks.length?'<div class="cards">'+tasks.map((x,i)=>featureTask(x,i,known)).join('')+'</div>':'<div class="empty">此页尚无隔离特征任务。</div>'):'<div class="empty">此旧快照未包含特征任务。</div>';html+='<h2>特征处理方法</h2><div class="cards">'+(features.length?features.map(f=>'<article class="card" id="feature-'+esc(f.id)+'"><h3>'+esc(f.name)+'</h3><p>'+esc(f.description)+'</p><p class="muted">单位：'+esc(f.unit)+' · '+esc(f.technical_status)+'<br>'+esc(featureChecks(f))+'<br>'+esc(featureParents(f))+'</p><details><summary>查看计算方法</summary><pre>'+esc(f.code)+'</pre></details>'+link(r,'features','此方法的固定链接',null,f.id)+'</article>').join(''):'<div class="empty">尚无该页引用的方法记录。</div>')+'</div>';return html}
function validationPage(r,aim){if(aim){const x=(r.search_roles||[]).find(x=>x.aim===aim);return x?learningPanel(x,r):'<div class="empty">无该路记录。</div>'}const rows=r.rounds||[],hm=r.holdout?.metrics||{};let html=stackingPanel(r)+'<h2>学习过程</h2><div class="card"><table><thead><tr><th>轮次</th><th>当轮选择指标</th><th>个人模型接受记录</th></tr></thead><tbody>'+rows.map(x=>'<tr><td>'+num(x.round)+'</td><td>'+(x.ranking_metric==='signed_mi'?(typeof x.selected_signed_mi==='number'?'MI '+x.selected_signed_mi.toFixed(4)+' bits':'MI · 无新准入'):'旧版 F1 '+pct(x.selected_macro_f1))+'</td><td>'+esc(acceptanceName(x))+'</td></tr>').join('')+'</tbody></table></div><div class="tabs">'+(r.search_roles||[]).map(x=>link(r,'validation',aimName(x.aim)+'的开发反馈',x.aim)).join('')+'</div>';html+='<h2>独立检验记录</h2>'+(r.holdout?'<div class="card"><p>覆盖率 '+pct(hm.coverage)+' · 已覆盖样本正确率 '+pct(hm.accuracy_on_covered)+' · 宏平均 F1 '+pct(hm.macro_f1)+'</p></div>':'<div class="empty">'+(r.holdout_opened?'保留期已打开，评估尚未完成。':'保留期尚未打开。开发反馈不当作独立泛化结果。')+'</div>');const d=r.pi_protocol?.decisions||{};return html+'<p class="muted">已保存的开发时间块 '+num(d.temporal_blocks)+' · 连续无进展停止轮数 '+num(d.no_progress_patience)+'。up/down/flat 是相对个人参考的升高、降低、稳定。</p>'}
function researchPanel(r){const g=r.research||{},p=g.plan||{},reviews=g.reviews||[],knowledge=g.knowledge||[],experience=g.experience||[];if(!reviews.length&&!knowledge.length)return '';return '<h2>PI：研究方向与适用范围</h2><p class="muted">探索路线只使用训练集。PI在阶段边界查看反思验证汇总；这些反馈参与学习，不是最终测试。个人观察不自动成为预测规则。</p><div class="card"><p>'+esc(p.assessment)+'</p><p>当前决定：'+esc(p.decision==='deliver'?'结束探索并交付':'继续研究')+' · 最近检查：第 '+num(p.reviewed_round)+' 轮</p>'+((p.assignments||[]).map((a,i)=>'<p>'+(i+1)+' · '+esc(aimName(a.role))+'：'+esc(a.objective)+'</p>').join(''))+'</div><h3>PI的管理经验</h3>'+experience.map(x=>'<div class="card">第 '+num(x.round)+' 轮 · '+esc(x.lesson)+'</div>').join('')+'<h3>个人知识与适用性观察</h3>'+knowledge.map(x=>'<div class="card"><p>第 '+num(x.round)+' 轮 · '+esc({observed_shift:'阶段分布观察',applicability:'适用性判断',unresolved:'未决问题'}[x.kind]||x.kind)+'</p><p>'+esc(x.statement)+'</p><p class="muted">依据：'+esc((x.evidence_refs||[]).join('、'))+'。PI研究判断，保留当时的阶段范围。</p></div>').join('')+'<details><summary>阶段检查记录</summary>'+reviews.map(x=>'<p>第 '+num(x.round)+' 轮：'+esc(x.assessment)+'</p>').join('')+'</details>';}
function render(data){latestData=data;const route=routeState(),remote=data.source_mode==='remote_snapshot',stamp=typeof data.exported_at==='number'?new Date(data.exported_at*1000).toLocaleString():'时间未知';document.getElementById('foot').textContent='仅本机可访问 · '+(remote?'远端记录更新于 '+stamp+' · 本页刷新不会触发远端同步':'本地记录读取于 '+stamp+' · 每 10 秒重新读取本地文件');const runs=data.runs||[];if(!runs.length){document.getElementById('tabs').innerHTML='';document.getElementById('content').innerHTML='<div class="empty">尚无学习记录。</div>';return}if(route.run)selected=route.run;if(!runs.some(r=>r.key===selected))selected=runs[0].key;const r=runs.find(r=>r.key===selected);document.getElementById('tabs').innerHTML=runs.map(x=>link(x,'overview',x.participant+' · '+x.target)).join('');let html=sourceLine(r)+subnav(r);if(route.source&&route.source!==r.source_experiment)html+='<div class="empty">此链接来自另一运行版本，当前快照未包含该版本。请从总览重新选择，避免混看新旧模型。</div>';else{if(data.manifest?.dataset==='SYNTHETIC_UI_FIXTURE')html+='<div class="note">合成界面样例：所有人物、画像和数值均为虚构。</div>';if(route.page==='role')html+=rolePage(r,route.aim);else if(route.page==='council')html+=(researchPanel(r)+councilPanel(r))||'<div class="empty">尚无会议记录。</div>';else if(route.page==='features')html+=featurePage(r,route);else if(route.page==='admission'){const x=(r.search_roles||[]).find(x=>x.aim===route.aim);html+=route.aim&&!x?'<div class="empty">无该路审查记录。</div>':admissionPanel(x?{...r,admission_policy:x.admission_policy||r.admission_policy,admission_history:x.admission_history,exploration_budget:x.budget}:r)}else if(route.page==='validation')html+=validationPage(r,route.aim);else if(route.page==='model')html+=researchPanel(r)+'<h2>当前个人模型</h2><div class="cards">'+((r.model||[]).length?r.model.map(hypothesis).join(''):'<div class="empty">尚未接受解释。找不到规律也是正常结果。</div>')+'</div>';else html+=overview(r)}document.getElementById('content').className='';document.getElementById('content').innerHTML=html;}
if(typeof window!=='undefined')window.addEventListener('hashchange',()=>{if(latestData)render(latestData)});
async function refresh(){try{const d=await(await fetch('/api/state',{cache:'no-store'})).json();render(d)}catch(e){document.getElementById('foot').textContent='读取失败：'+e.message}}refresh();setInterval(refresh,10000);
</script></html>'''

def read(path,default=None):
    try:return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):return default


def _number(value):
    return value if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) else None


def _stacking_view(value):
    if not isinstance(value, dict):
        return None
    model = value.get('model') or value
    diagnostic = value.get('diagnostics') or {}
    if not isinstance(model, dict) or not isinstance(diagnostic, dict):
        return None
    def metrics(name):
        source = diagnostic.get(name) or {}
        return {k: _number(source.get(k)) for k in ('n_labeled', 'accuracy', 'log_loss', 'brier')} if isinstance(source, dict) else {}
    return {'version': _text(model.get('version')), 'n_fit': _number(model.get('n_fit')),
            'diagnostics': {'status': _text(diagnostic.get('status')),
                            'stacking': metrics('stacking'), 'background': metrics('background'),
                            'weights': [{**{k: _text(w.get(k)) for k in ('id', 'direction', 'polarity')},
                                         'weight': _number(w.get('weight')), 'n_matched': _number(w.get('n_matched'))}
                                        for w in _objects(diagnostic.get('weights'))][:100]}}


def _text(value):
    return value if isinstance(value,str) else None


def _objects(value):
    return [item for item in value if isinstance(item,dict)] if isinstance(value,list) else []


def _texts(value):
    return [item for item in value if isinstance(item,str)] if isinstance(value,list) else []


def _count(value, maximum=None):
    return value if type(value) is int and value >= 0 and (maximum is None or value <= maximum) else None


_FEATURE_TASK_TOOLS = ('catalog','read_cases','develop_feature','inspect_feature','compare_features','finish','invalid_envelope')
_FEATURE_TASK_COUNTS = ('develop_success','develop_new_version','develop_reused_version',
                        'develop_origin_unknown','compare_success','tool_errors')


def _short_text(value, maximum):
    if not isinstance(value,str):
        return None
    value=' '.join(value.split())
    return value if len(value)<=maximum else value[:maximum-1]+'…'


def _feature_ids(value):
    return list(dict.fromkeys(item for item in _texts(value) if re.fullmatch(r'f_[0-9a-f]{20}',item)))[:8]


def _feature_task_view(task):
    """Same strict projection for task traces and previously exported summaries.

    Read event shapes for counts only; never return arguments, results, errors,
    messages, check inputs, code, case values, or the task's identity digest.
    """
    request=task.get('request') if isinstance(task.get('request'),dict) else {}
    result=task.get('result') if isinstance(task.get('result'),dict) else {}
    usage=task.get('usage') if isinstance(task.get('usage'),dict) else {}
    limits=task.get('limits') if isinstance(task.get('limits'),dict) else {}
    counts={key:None for key in _FEATURE_TASK_COUNTS}
    activity=[]
    if isinstance(task.get('events'),list):
        counts={key:0 for key in _FEATURE_TASK_COUNTS}
        for event in _objects(task['events']):
            tool=event.get('tool') if event.get('tool') in _FEATURE_TASK_TOOLS else 'other'
            outcome='unknown'
            if event.get('status')=='error':
                counts['tool_errors']+=1
                outcome='error'
            elif 'result' in event:
                answer=event.get('result') if isinstance(event.get('result'),dict) else {}
                arguments=event.get('arguments') if isinstance(event.get('arguments'),dict) else {}
                if tool=='develop_feature':
                    if _feature_ids([answer.get('feature_id')]):
                        counts['develop_success']+=1
                        reused=answer.get('reused_existing_version')
                        key=('develop_reused_version' if reused is True else
                             'develop_new_version' if reused is False else 'develop_origin_unknown')
                        counts[key]+=1
                        outcome={'develop_reused_version':'reused','develop_new_version':'new',
                                 'develop_origin_unknown':'success'}[key]
                elif tool=='compare_features':
                    expected=_feature_ids(arguments.get('feature_ids'))
                    actual=_feature_ids(answer.get('feature_ids'))
                    # FeatureAgent logs the raw result before checking these IDs.
                    # An invalid comparison must not become a successful event.
                    if expected and all(fid in actual for fid in expected):
                        counts['compare_success']+=1
                        outcome='success'
                elif tool!='other':
                    outcome='success'
            activity.append({'tool':tool,'outcome':outcome})
    else:
        previous=task.get('tool_counts') if isinstance(task.get('tool_counts'),dict) else {}
        counts={key:_count(previous.get(key)) for key in _FEATURE_TASK_COUNTS}
        for event in _objects(task.get('activity')):
            activity.append({'tool':event.get('tool') if event.get('tool') in _FEATURE_TASK_TOOLS else 'other',
                             'outcome':event.get('outcome') if event.get('outcome') in
                             ('success','error','new','reused','unknown') else 'unknown'})
    reference=task.get('task_ref')
    reference=reference if isinstance(reference,str) and re.fullmatch(r'task-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\.json',reference) else None
    status=task.get('status')
    return {'task_ref':reference,'status':status if status in ('running','complete','incomplete','interrupted') else 'unknown',
            'role':task.get('role') if task.get('role') in ('main','supplement','refine','replace','unify') else None,
            'question':_short_text(request.get('question',task.get('question')),240),
            'limitation':_short_text(result.get('limitation',result.get('note',task.get('limitation'))),300),
            'decision_calls':_count(task.get('decision_calls')),
            'model_calls':_count(task.get('model_calls',result.get('model_calls'))),
            'generated_tokens':_count(usage.get('completion_tokens',task.get('generated_tokens'))),
            'charged_generation_tokens':_count(usage.get('charged_generation_tokens',task.get('charged_generation_tokens'))),
            'max_decision_calls':_count(limits.get('max_calls',task.get('max_decision_calls'))),
            'max_generation_tokens':_count(limits.get('max_generated_tokens',task.get('max_generation_tokens'))),
            'feature_ids':_feature_ids(result.get('feature_ids',task.get('feature_ids'))),
            'tool_counts':counts,'activity':activity[-8:]}


def _feature_view(feature):
    visible={key:_text(feature.get(key)) for key in ('id','name','description','unit','code','technical_status')}
    checks=feature.get('checks')
    count=(_count(len(checks),4) if isinstance(checks,list) else _count(feature.get('known_answer_check_count'),4))
    parents=feature.get('parent_feature_ids')
    parent_ids=(list(dict.fromkeys(value for value in parents if isinstance(value,str)
                                  and re.fullmatch(r'f_[0-9a-f]{20}',value)))[:4]
                if isinstance(parents,list) else None)
    # Infer passage only from an actual artifact's replay status, or preserve a
    # previously projected enum. Do not forward any check observation/answer.
    status='unknown'
    if count == 0:
        status='not_declared'
    elif count is not None and count > 0:
        if ('checks' in feature and feature.get('technical_status')=='replayed'
                or feature.get('known_answer_check_status')=='passed_at_save'):
            status='passed_at_save'
    visible.update(known_answer_check_count=count,known_answer_check_status=status,parent_feature_ids=parent_ids)
    return visible


def _research_view_from_projected(value):
    value = value if isinstance(value, dict) else {}
    return _research_view({'research_governance': value.get('plan'),
        'pi_experience': value.get('experience'), 'personal_knowledge': value.get('knowledge'),
        'pi_stage_reviews': value.get('reviews')})


def _research_view(item):
    plan = item.get('research_governance') or {}
    return {
        'plan': {'decision': _text(plan.get('decision')), 'assessment': _text(plan.get('assessment')),
                 'reviewed_round': _number(plan.get('reviewed_round')),
                 'next_review_round': _number(plan.get('next_review_round')),
                 'assignments': [{'role': _text(a.get('role')), 'objective': _text(a.get('objective'))}
                                 for a in _objects(plan.get('assignments'))][:4]},
        'experience': [{'round': _number(x.get('round')), 'lesson': _text(x.get('lesson'))}
                       for x in _objects(item.get('pi_experience'))][-20:],
        'knowledge': [{'round': _number(x.get('round')), 'kind': _text(x.get('kind')),
                       'statement': _text(x.get('statement')), 'status': _text(x.get('status')),
                       'evidence_refs': _texts(x.get('evidence_refs'))[:12]}
                      for x in _objects(item.get('personal_knowledge'))][-80:],
        'reviews': [{'round': _number(x.get('round')), 'assessment': _text(x.get('assessment')),
                     'decision': _text(x.get('decision'))}
                    for x in _objects(item.get('pi_stage_reviews'))][-20:]}


def _pi_view(protocol):
    if not isinstance(protocol,dict) or not isinstance(protocol.get('decisions'),dict):
        return None
    raw=protocol['decisions']
    bounds={'temporal_blocks':(2,3),'max_feature_versions_per_aim':(1,2,3),'no_progress_patience':(2,3,4)}
    decisions={key:raw[key] if type(raw.get(key)) is int and raw[key] in values else None for key,values in bounds.items()}
    if any(value is None for value in decisions.values()):
        return None
    effective=_count(protocol.get('effective_round'),20)
    return {'decisions':decisions,'effective_round':effective if effective else None,
            'is_amendment':protocol.get('is_amendment') if type(protocol.get('is_amendment')) is bool else None}


def _admission_policy_view(value):
    if not isinstance(value,dict) or type(value.get('enabled')) is not bool:
        return None
    return {'enabled':value['enabled'],'protocol':_short_text(value.get('protocol'),120),
            'lineages_per_aim':_count(value.get('lineages_per_aim'),10),
            'revisions_per_lineage':_count(value.get('revisions_per_lineage'),10)}


def _admission_view(value):
    """Short actual decisions only; exclude candidate text, data and provenance payloads."""
    decision=value.get('decision')
    return {'candidate_id':_short_text(value.get('candidate_id'),140),
            'round':_count(value.get('round'),20),'aim':_short_text(value.get('aim'),40),
            'actual_aim':value.get('actual_aim') if value.get('actual_aim') in ('supplement','refine','replace','unify','unclear') else None,
            'lineage_id':_short_text(value.get('lineage_id'),140),
            'revision_index':_count(value.get('revision_index'),1),
            'decision':decision if decision in ('admit','revise','skip') else None,
            'basis':_short_text(value.get('basis'),160),
            'revision_request':_short_text(value.get('revision_request'),240)}


def _exploration_budget_view(value):
    if not isinstance(value,dict):
        return None
    budget={key:_count(value.get(key)) for key in
            ('remaining_calls','remaining_run_tokens','remaining_round_tokens','remaining_generation_tokens',
             'generation_limit','charged_explorer_tokens')}
    budget['budget_owner']=value.get('budget_owner') if value.get('budget_owner')=='explorer' else None
    budget['quota_scope']=value.get('quota_scope') if value.get('quota_scope')=='role_round' else None
    budget['accounting_source']=value.get('accounting_source') if value.get('accounting_source')=='explorer_ledger' else None
    delegated=value.get('delegated_usage') if isinstance(value.get('delegated_usage'),dict) else {}
    budget['delegated_usage']={key:_count(delegated.get(key)) for key in ('feature_agent','admission','matcher') if key in delegated}
    lanes=value.get('by_aim') if isinstance(value.get('by_aim'),dict) else {}
    budget['by_aim']={}
    for aim in ('supplement','refine','replace','unify'):
        lane=lanes.get(aim)
        if not isinstance(lane,dict):
            continue
        status=lane.get('current_review')
        budget['by_aim'][aim]={'lineages_remaining':_count(lane.get('lineages_remaining'),2),
            'repair_remaining':_count(lane.get('repair_remaining'),1),
            'current_review':status if status in ('pending','admit','revise','skip','superseded') else None,
            'current_candidate_id':_short_text(lane.get('current_candidate_id'),140)}
    return budget


_SEARCH_AIMS = ('supplement','refine','replace','unify')


def _short_proposal(value):
    if not isinstance(value,dict):
        return None
    return {**{key:_short_text(value.get(key),maximum) for key,maximum in
            (('id',140),('explanation',1600),('portrait',1800),('direction',16),('kind',32),('aim',32))},
            'polarity':value.get('polarity') if value.get('polarity') in ('support','exclude') else None,
            'feature_ids':[_short_text(x,140) for x in _texts(value.get('feature_ids'))][:8]}


def _role_inbox_view(value):
    feedback=value.get('peer_feedback') if isinstance(value.get('peer_feedback'),dict) else value
    if feedback.get('source') not in (*_SEARCH_AIMS,'PI'):
        return None
    return {'round':_count(value.get('round'),20), 'source':feedback['source'],
            'text':_short_text(feedback.get('text'),120),
            'candidate_id':_short_text(feedback.get('candidate_id'),140),
            'status':'unverified_suggestion'}


def _role_research_direction_view(value):
    direction=value.get('research_direction') if isinstance(value.get('research_direction'),dict) else value
    if direction.get('source')!='PI' or direction.get('status')!='research_direction_not_empirical_evidence':
        return None
    guidance=_short_text(direction.get('guidance'),160)
    if not guidance:
        return None
    return {'round':_count(value.get('round'),20),'source':'PI','guidance':guidance,
            'status':'research_direction_not_empirical_evidence'}


def _empirical_support_view(value):
    if not isinstance(value,dict):
        return None
    result={'polarity':value.get('polarity') if value.get('polarity') in ('support','exclude') else None,
            'direction':value.get('direction') if value.get('direction') in ('up','down','flat') else None,
            'status':value.get('status') if value.get('status') in
                ('above_base_rate','at_or_below_base_rate','no_matches','no_labeled_rows','degenerate_base_rate','incomplete') else None}
    for key in ('n_labeled','n_matched','claim_support_count','claim_oppose_count'):
        result[key]=_count(value.get(key))
    for key in ('claim_rate','claim_base_rate','claim_excess','claim_lift','balanced_support_rate','signed_mi'):
        result[key]=_number(value.get(key))
    for key in ('base_counts','matched_counts','base_rates','matched_rates'):
        source=value.get(key) if isinstance(value.get(key),dict) else {}
        convert=_count if key.endswith('_counts') else _number
        result[key]={label:convert(source.get(label)) for label in ('up','down','flat')}
    return result


def _model_review_view(value):
    if not isinstance(value, dict):
        return None
    statuses = ('pending', 'awaiting_review', 'retain_checked', 'retain_confirmed', 'withdrawal_pending',
                'withdrawn', 'revision_needed', 'unresolved', 'superseded', 'inactive')
    if value.get('status') not in statuses:
        return None
    finding = value.get('finding') if isinstance(value.get('finding'), dict) else {}
    reviewer = value.get('reviewer') if isinstance(value.get('reviewer'), dict) else {}
    return {'review_id': _short_text(value.get('review_id'), 160), 'target_id': _short_text(value.get('target_id'), 160),
            'owner': value.get('owner') if value.get('owner') in _SEARCH_AIMS else None,
            'status': value['status'], 'question': _short_text(value.get('question'), 800),
            'source_round': _count(value.get('source_round'), 20), 'resolved_round': _count(value.get('resolved_round'), 20),
            'replacement_id': _short_text(value.get('replacement_id'), 160),
            'finding': {'conclusion': finding.get('conclusion') if finding.get('conclusion') in ('retain', 'withdraw', 'revise', 'unresolved') else None,
                        'reason': _short_text(finding.get('reason'), 1000)},
            'reviewer': {'decision': reviewer.get('decision') if reviewer.get('decision') in ('admit', 'revise', 'skip') else None,
                         'basis': _short_text(reviewer.get('basis'), 1000),
                         'revision_request': _short_text(reviewer.get('revision_request'), 1000)}}


def _statistical_gate_view(value):
    if not isinstance(value,dict):
        return None
    candidates=value.get('candidates') if isinstance(value.get('candidates'),dict) else {}
    cleanup=value.get('cleanup') if isinstance(value.get('cleanup'),dict) else None
    return {'version':_short_text(value.get('version'),100),
            'candidates':{_short_text(ident,140):{key:gate.get(key) if type(gate.get(key)) is bool else None
                                                for key in ('complete','passed')}
                          for ident,gate in list(candidates.items())[:16] if isinstance(ident,str) and isinstance(gate,dict)},
            'cleanup':({key:[_short_text(ident,140) for ident in _texts(cleanup.get(key))][:32]
                        for key in ('retired_ids','retained_ids')} if cleanup is not None else None)}


def _role_learning_view(value):
    if not isinstance(value,dict):
        return None
    entries=[]
    for item in _objects(value.get('development_feedback'))[:4]:
        detail={'candidate_id':_short_text(item.get('candidate_id'),140),
                'fit_precision':_number(item.get('fit_precision')),'fit_recall':_number(item.get('fit_recall')),
                'direction':item.get('direction') if item.get('direction') in ('up','down','flat') else None,
                'polarity':item.get('polarity') if item.get('polarity') in ('support','exclude') else None,
                'empirical_support':_empirical_support_view(item.get('empirical_support'))}
        source=item.get('source') if isinstance(item.get('source'),dict) else {}
        detail['source']={key:_short_text(source.get(key),80) for key in ('phase','evaluation')}
        detail['source']['round']=_count(source.get('round'),20)
        counts=item.get('reference_counts') if isinstance(item.get('reference_counts'),dict) else {}
        detail['reference_counts']={key:_count(counts.get(key)) for key in
                                   ('support_refs','oppose_refs','uncertain_refs','not_fit_refs')}
        # Reasons are generated judgment summaries. Do not publish case IDs,
        # labels, observations, or row-shaped examples through the dashboard.
        reasons=item.get('reasons') if isinstance(item.get('reasons'),dict) else {}
        detail['reasons']={key:[_short_text(x,160) for x in _texts(reasons.get(key))][:2]
                          if key in reasons else [_short_text(ref.get('basis'),160) for ref in _objects(item.get(key))][:2]
                          for key in ('support_refs','oppose_refs','uncertain_refs','not_fit_refs')}
        entries.append(detail)
    if not entries:
        return None
    return {'round':_count(value.get('round'),20), 'development_feedback':entries,
            'feedback_instruction':_short_text(value.get('feedback_instruction'),360)}


def _role_task(role,aim):
    for message in _objects(role.get('messages'))[:1]:
        text=message.get('content')
        if message.get('role')=='system' and isinstance(text,str) and '【固定独立角色】' in text:
            section=text.split('【固定独立角色】',1)[1].split('【Current target',1)[0].strip()
            if section.startswith('你始终只负责 '+aim+'。'):
                return section[:1400]
    return None


def _role_experience(value):
    kind=value.get('type')
    if kind not in ('search_note','council','semantic_admission'):
        return None
    raw=value.get('text') if 'text' in value else value.get({'search_note':'note','council':'lesson','semantic_admission':'basis'}[kind])
    message=_short_text(raw,300)
    if not message:
        return None
    return {'type':kind,'round':_count(value.get('round'),20),'text':message,
            'revision_request':_short_text(value.get('revision_request'),240) if kind=='semantic_admission' else None}


def _search_role_view(value):
    if value.get('aim') not in _SEARCH_AIMS:
        return None
    return {'aim':value['aim'],'status':value.get('status') if value.get('status') in
            ('pending','complete','incomplete','running') else 'unknown',
            'checkpoint_exists':value.get('checkpoint_exists') is True,
            'scheduled':value.get('scheduled') if type(value.get('scheduled')) is bool else None,
            'completed_rounds':_count(value.get('completed_rounds'),20),'active_round':_count(value.get('active_round'),20),
            'context_messages':_count(value.get('context_messages')),'last_prompt_tokens':_count(value.get('last_prompt_tokens')),
            'compactions':_count(value.get('compactions')),'task':_short_text(value.get('task'),1400),
            'task_budget_protocol':(_short_text(value.get('task_budget_protocol'),80)
                if value.get('task_budget_protocol')=='independent-task-budgets-v1' else None),
            'admission_policy':_admission_policy_view(value.get('admission_policy')),
            'budget':_exploration_budget_view(value.get('budget')),
            'inference':({key:_count(value['inference'].get(key)) for key in
                ('completion_tokens','calls','pending_calls','completed_without_usage')}
                if isinstance(value.get('inference'),dict) else None),
            'latest_proposal':_short_proposal(value.get('latest_proposal')),
            'latest_review':_admission_view(value['latest_review']) if isinstance(value.get('latest_review'),dict) else None,
            'admission_history':[_admission_view(item) for item in _objects(value.get('admission_history'))][-8:],
            'proposals':[_short_proposal(item) for item in _objects(value.get('proposals'))][-4:],
            'experience':[entry for item in _objects(value.get('experience')) if (entry:=_role_experience(item))][-6:],
            'inbox':[entry for item in _objects(value.get('inbox')) if (entry:=_role_inbox_view(item))][-4:],
            'research_directions':[entry for item in _objects(value.get('research_directions'))
                if (entry:=_role_research_direction_view(item))][-4:],
            'learning_feedback':[entry for item in _objects(value.get('learning_feedback')) if (entry:=_role_learning_view(item))][-3:]}


def _council_view(value,reconsideration=None):
    if not isinstance(value,dict):
        return None
    status=value.get('status')
    complete=status in ('complete','completed')
    voices={}
    raw_voices=value.get('voices') if isinstance(value.get('voices'),dict) else {}
    if complete:
        for aim in _SEARCH_AIMS:
            voice=raw_voices.get(aim)
            if not isinstance(voice,dict):
                continue
            vote=voice.get('vote')
            vote=({key:_short_text(vote.get(key),limit) for key,limit in
                   (('candidate_id',160),('correct_aim',32),('reason',96))} if isinstance(vote,dict) else None)
            voices[aim]={'critical_point':_short_text(voice.get('critical_point'),96),
                         'lesson':_short_text(voice.get('lesson'),80),'vote':vote}
    raw_pi=value.get('pi')
    pi=None
    if complete and isinstance(raw_pi,dict):
        nomination=raw_pi.get('reconsideration')
        direction=raw_pi.get('research_direction')
        guidance=_short_text(direction.get('guidance'),160) if isinstance(direction,dict) else None
        direction=({'recipient':direction['recipient'],'guidance':guidance}
            if isinstance(direction,dict) and direction.get('recipient') in ('all',*_SEARCH_AIMS) and guidance else None)
        pi={'disagreements':[_short_text(x,100) for x in _texts(raw_pi.get('disagreements'))][:2],
            'research_direction':direction,
            'reconsideration':({key:_short_text(nomination.get(key),maximum) for key,maximum in
                (('candidate_id',160),('correct_aim',32),('appeal',120),('revision_request',120))}
                if isinstance(nomination,dict) else None)}
    actual=reconsideration if isinstance(reconsideration,dict) else value.get('reconsideration')
    actual=({'status':_short_text(actual.get('status'),64),'reason':_short_text(actual.get('reason'),300),
             'review':_admission_view(actual['review']) if isinstance(actual.get('review'),dict) else None}
            if isinstance(actual,dict) else None)
    return {'status':status if status in ('complete','completed','deferred','not_needed','incomplete') else None,
            'reason':_short_text(value.get('reason'),300),'voices':voices,'pi':pi,'reconsideration':actual}


def _read_search_roles(run_dir,state):
    protocol=state.get('parallel_protocol')
    if not isinstance(protocol,dict) or not isinstance(protocol.get('roles'),list):
        return None
    active=state.get('active') or {}
    roles=[]
    for aim in _SEARCH_AIMS:
        if aim not in protocol['roles']:
            continue
        role_path=run_dir/'roles'/aim/run_dir.parent.name/run_dir.name/'checkpoint.json'
        role=read(role_path)
        exists=isinstance(role,dict)
        role=role if exists else {}
        current=role.get('active') or {}
        packet=current or role.get('last_role_result') or {}
        budget=dict(packet.get('exploration_budget') or {})
        role_dir=role_path.parent
        account_paths=[role_dir/'inference-usage.jsonl', *role_dir.glob('accounts/*/inference-usage.jsonl')]
        task_protocol=role.get('task_budget_protocol') or {}
        if task_protocol.get('version')=='independent-task-budgets-v1':
            from .task_budgets import ledger_totals
            explorer_paths=[role_dir/'inference-usage.jsonl', *role_dir.glob('accounts/explorer-*/inference-usage.jsonl')]
            boundary=_count(current.get('explorer_generated_at_start'))
            limit=_count(budget.get('generation_limit',task_protocol.get('explorer_per_role_round')))
            if boundary is not None and limit is not None and any(p.exists() for p in explorer_paths):
                used=ledger_totals(explorer_paths,purposes={'explorer'})['tokens']
                if used>=boundary:
                    spent=used-boundary
                    budget.update(budget_owner='explorer',quota_scope='role_round',generation_limit=limit,
                        charged_explorer_tokens=spent,remaining_generation_tokens=max(0,limit-spent),
                        remaining_round_tokens=max(0,limit-spent),accounting_source='explorer_ledger')
        versions=packet.get('admission_versions') or {}
        lineages=(packet.get('candidate_lineages') or {}).get(aim) or []
        latest=(lineages[-1].get('versions') or [])[-1:] if lineages else []
        version=versions.get(latest[0],{}) if latest else {}
        history=_objects(role.get('admission_history'))
        candidate=version.get('candidate') or (history[-1] if history else None)
        review=version.get('review') if version else (history[-1] if history else None)
        status=(active.get('role_status') or {}).get(aim)
        if current:
            status='incomplete' if role.get('stop_reason')=='evaluation_error' else 'running'
        elif status is None and packet:
            status=packet.get('status')
        roles.append(_search_role_view({'aim':aim,'status':status,'checkpoint_exists':exists,
            'scheduled':aim in active['role_grants'] if isinstance(active.get('role_grants'),dict) else None,
            'completed_rounds':role.get('completed_rounds'),'active_round':current.get('round'),
            'context_messages':len(role['messages']) if isinstance(role.get('messages'),list) else None,
            'task':_role_task(role,aim),'compactions':role.get('compactions'),
            'task_budget_protocol':(role.get('task_budget_protocol') or {}).get('version'),
            'admission_policy':role.get('admission_policy'),
            'inference':_read_global_inference(account_paths),
            'last_prompt_tokens':role.get('last_prompt_tokens'),'budget':budget or None,
            'latest_proposal':candidate,'latest_review':review,'experience':role.get('lessons',[]),
            'admission_history':history,'proposals':[v['candidate'] for v in versions.values() if isinstance(v,dict) and isinstance(v.get('candidate'),dict)],
            'inbox':role.get('lessons',[]),'research_directions':role.get('lessons',[]),
            'learning_feedback':role.get('lessons',[])}))
    return roles


def _read_global_inference(path):
    """Actual returned usage from one authoritative ledger, never role mirrors.

    Deduplicate complete call IDs. Started/in-flight reservations and incomplete
    trailing JSON are not generated-token measurements. Known usage on failed
    calls still counts because those tokens were actually returned by inference.
    """
    completed={}
    started=set()
    paths=path if isinstance(path,(list,tuple)) else [path]
    found=False
    for path in dict.fromkeys(paths):
        try:
            stream=path.open(encoding='utf-8')
        except OSError:
            continue
        found=True
        with stream:
            for line in stream:
                try:
                    row=json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row,dict):
                    continue
                call_id=row.get('global_call_id',row.get('call_id'))
                if type(call_id) is not int or call_id<1:
                    continue
                if row.get('event')=='started':
                    started.add(call_id)
                elif row.get('event')=='completed':
                    completed[call_id]=row
    if not found:
        return None
    usage={key:0 for key in ('completion_tokens','prompt_tokens','cached_tokens','failures','completed_without_usage')}
    for row in completed.values():
        counts=row.get('usage') if isinstance(row.get('usage'),dict) else {}
        count=_count(counts.get('completion_tokens'))
        usage['completion_tokens']+=count or 0
        usage['completed_without_usage']+=int(count is None)
        usage['prompt_tokens']+=_count(counts.get('prompt_tokens')) or 0
        detail=counts.get('prompt_tokens_details') if isinstance(counts.get('prompt_tokens_details'),dict) else {}
        usage['cached_tokens']+=_count(detail.get('cached_tokens',counts.get('cache_read_input_tokens'))) or 0
        usage['failures']+=int(bool(row.get('error')))
    return {**usage,'calls':len(completed),'pending_calls':len(started-set(completed))}


def _feature_artifact_summaries(run_dir):
    """Read bounded task summaries and count comparison files in explicit lanes."""
    sources=[('main',run_dir), *[(aim,run_dir/'roles'/aim/run_dir.parent.name/run_dir.name) for aim in _SEARCH_AIMS]]
    tasks=[]
    counts=[]
    seen_tasks=set()
    seen_reports=set()
    for role,directory in sources:
        for path in sorted((directory/'feature_tasks').glob('task-*.json')):
            resolved=path.resolve()
            if resolved in seen_tasks:
                continue
            seen_tasks.add(resolved)
            task=read(path)
            if isinstance(task,dict):
                tasks.append(_feature_task_view({**task,'task_ref':path.name,'role':role}))
        count=0
        for path in (directory/'feature_experiments').glob('fx_*.json'):
            resolved=path.resolve()
            if resolved not in seen_reports:
                seen_reports.add(resolved)
                count+=1
        if count or (directory/'feature_experiments').is_dir():
            counts.append({'role':role,'count':count})
    return tasks,counts,len(seen_reports)


def _public_view(value, source_mode):
    """One allow-list for both live artifacts and exported mirrors.

    A mirror is an input artifact, not a trusted guarantee of prior redaction.
    Only intentionally displayed summaries, explanations and feature methods pass.
    Raw observation/check/message/held-out-row fields have no path to the API.
    """
    value=value if isinstance(value,dict) else {}
    public=[]
    for item in _objects(value.get('runs')):
        participant,target=_text(item.get('participant')) or '',_text(item.get('target')) or ''
        model=[]
        for hypothesis in _objects(item.get('model')):
            visible={key:_text(hypothesis.get(key)) for key in
                     ('id','kind','explanation','portrait','direction','aim','revision_kind')}
            visible.update({key:_texts(hypothesis.get(key)) for key in ('feature_ids','replace_ids','evidence_refs')})
            visible['polarity']=hypothesis.get('polarity') if hypothesis.get('polarity') in ('support','exclude') else None
            model.append(visible)
        features=[_feature_view(feature) for feature in _objects(item.get('features'))]
        rounds=[{'round':_number(row.get('round')),'selected_macro_f1':_number(row.get('selected_macro_f1')),
                 'ranking_metric':'signed_mi' if row.get('ranking_metric')=='signed_mi' else None,
                 'selected_signed_mi':_number(row.get('selected_signed_mi')),
                 'accepted_id':_text(row.get('accepted_id')),
                 'acceptance_reason':row.get('acceptance_reason') if row.get('acceptance_reason') in
                     ('accepted_informative_claim','no_qualified_candidate','final_claim_gate_failed','quality_cleanup','quality_cleanup_empty_fallback') else None,
                 'model_changed':row.get('model_changed') if type(row.get('model_changed')) is bool else None,
                 'statistical_gate':_statistical_gate_view(row.get('statistical_gate'))} for row in _objects(item.get('rounds'))]
        events=[]
        for event in _objects(item.get('events'))[-10:]:
            detail=event.get('detail') if isinstance(event.get('detail'),dict) else {}
            safe_detail={key:_text(detail.get(key)) for key in ('aim','tool','accepted_id') if key in detail}
            safe_detail.update({key:_number(detail.get(key)) for key in ('round','max_rounds','calls') if key in detail})
            events.append({'time':_number(event.get('time')),'event':_text(event.get('event')),'detail':safe_detail})
        holdout=item.get('holdout')
        metrics=holdout.get('metrics',{}) if isinstance(holdout,dict) else {}
        metrics=metrics if isinstance(metrics,dict) else {}
        holdout=({'metrics':{key:_number(metrics.get(key)) for key in
                 ('coverage','accuracy','accuracy_on_covered','macro_f1','n_labeled','log_loss','brier')}} if isinstance(holdout,dict) else None)
        inference=item.get('inference') if isinstance(item.get('inference'),dict) else {}
        public.append({'key':participant+'/'+target,'participant':participant,'target':target,
                       'status':_text(item.get('status')),'error':_text(item.get('error')),
                       'source_experiment':_short_text(item.get('source_experiment'),100),
                       'superseded_experiments':[_short_text(x,100) for x in _texts(item.get('superseded_experiments'))][:8],
                       'round_limit':_count(item.get('round_limit'),20),
                       'prior_attempted_rounds':_count(item.get('prior_attempted_rounds'),20),
                       'start_mode':item.get('start_mode') if item.get('start_mode')=='empty_restart' else None,
                       'model':model,'rounds':rounds,'completed_rounds':_number(item.get('completed_rounds')),
                       'stacking':_stacking_view(item.get('stacking')),
                       'research':_research_view(item) if 'research_governance' in item else _research_view_from_projected(item.get('research')),
                       'model_reviews':[view for value in _objects(item.get('model_reviews')) if (view:=_model_review_view(value))],
                       'generated_tokens':_number(item.get('generated_tokens')),'features':features,
                       'pi_protocol':_pi_view(item.get('pi_protocol')),
                       'admission_policy':_admission_policy_view(item.get('admission_policy')),
                       'admission_history':([_admission_view(row) for row in _objects(item.get('admission_history'))[-16:]]
                                            if isinstance(item.get('admission_history'),list) else None),
                       'exploration_budget':_exploration_budget_view(item.get('exploration_budget')),
                       'search_roles':([role for row in _objects(item.get('search_roles')) if (role:=_search_role_view(row))]
                                       if isinstance(item.get('search_roles'),list) else None),
                       'council':_council_view(item.get('council')),
                       'council_round':_count(item.get('council_round'),20),
                       'feature_tasks':([_feature_task_view(task) for task in _objects(item.get('feature_tasks'))]
                                        if isinstance(item.get('feature_tasks'),list) else None),
                       'feature_experiment_count':_count(item.get('feature_experiment_count')),
                       'feature_experiment_counts':([{'role':row['role'],'count':_count(row.get('count'))}
                           for row in _objects(item.get('feature_experiment_counts')) if row.get('role') in ('main',*_SEARCH_AIMS)]
                           if isinstance(item.get('feature_experiment_counts'),list) else None),
                       'feature_count':len(features),'holdout':holdout,
                       'holdout_opened':item.get('holdout_opened') is True or holdout is not None,
                       'inference':{key:_number(inference.get(key)) for key in
                                    ('completion_tokens','prompt_tokens','cached_tokens','calls','failures','pending_calls','completed_without_usage') if key in inference},
                       'inference_source':item.get('inference_source') if item.get('inference_source')=='global_ledger' else None,
                       'active_aim':_text(item.get('active_aim')),'events':events})
    manifest=value.get('manifest') if isinstance(value.get('manifest'),dict) else {}
    visible_manifest={key:_text(manifest.get(key)) for key in
                      ('dataset','target','model','analysis','label_band_status') if key in manifest}
    visible_manifest.update({key:_number(manifest.get(key)) for key in
                             ('label_band','max_rounds','started') if key in manifest})
    return {'runs':public,'manifest':visible_manifest,'exported_at':_number(value.get('exported_at')),
            'source_mode':source_mode}

def snapshot(root, *, use_mirror=True):
    root=Path(root)
    mirror=read(root/'remote-view.json') if use_mirror else None
    if mirror is not None:
        return _public_view(mirror,'remote_snapshot')
    runs=[]
    manifest=read(root/'manifest.json',{})
    plan=read(root/'rerun-plan.json',{})
    plan=plan if isinstance(plan,dict) else {}
    for path in sorted(root.glob('*/*/checkpoint.json')):
        state=read(path,{})
        run_dir=path.parent
        report=read(run_dir/'report.json',{})
        status=read(run_dir/'status.json',{})
        participant=state.get('participant',run_dir.parent.name)
        target=state.get('target',run_dir.name)
        # A resumed learner can add methods before replacing its old report.
        # The current method inventory is authoritative; reports are a fallback.
        features=[]
        for f in (root/'features'/run_dir.parent.name/run_dir.name).glob('*.json'):
            item=read(f,{})
            if isinstance(item,dict) and item.get('code'):features.append(item)
        if not features:
            features=report.get('features',[])
        events=[]
        try:
            for line in (run_dir/'events.jsonl').read_text(encoding='utf-8').splitlines()[-10:]:
                try:events.append(json.loads(line))
                except ValueError:pass
        except OSError:pass
        active=state.get('active') or {}
        order=active.get('aim_order',[])
        index=active.get('aim_index',0)
        council_source=active if isinstance(active.get('council'),dict) else next(
            (row for row in reversed(_objects(state.get('rounds'))) if isinstance(row.get('council'),dict)),{})
        feature_tasks,feature_experiment_counts,feature_experiment_count=_feature_artifact_summaries(run_dir)
        inference=_read_global_inference(run_dir/'inference-usage.jsonl')
        runs.append({'key':participant+'/'+target,'participant':participant,'target':target,
                     'source_experiment':root.name,
                     'round_limit':state.get('round_limit',manifest.get('max_rounds')),
                     'prior_attempted_rounds':state.get('prior_attempted_rounds',manifest.get('prior_attempted_rounds')),
                     'start_mode':('empty_restart' if plan.get('restart')=='empty personal model and fresh feature store'
                                   and (plan.get('participant'),plan.get('target'))==(participant,target)
                                   else manifest.get('start_mode')),
                     'status':status.get('status',state.get('stop_reason') or 'running'),
                     'error':status.get('error'),'model':state.get('model',[]),
                     'model_reviews':list(state.get('model_review_tasks',{}).values()),
                     'rounds':state.get('rounds',[]),'completed_rounds':state.get('completed_rounds',0),
                     'generated_tokens':state.get('generated_tokens'),
                     'features':[_feature_view(f) for f in features if isinstance(f,dict)],
                     'feature_count':len(features),
                     'pi_protocol':_pi_view(state.get('pi_protocol')),
                     'research_governance':state.get('research_governance'),
                     'pi_experience':state.get('pi_experience',[]),
                     'personal_knowledge':state.get('personal_knowledge',[]),
                     'pi_stage_reviews':state.get('pi_stage_reviews',[]),
                     'admission_policy':state.get('admission_policy'),
                     'admission_history':state.get('admission_history'),
                     'exploration_budget':active.get('exploration_budget'),
                     'search_roles':_read_search_roles(run_dir,state),
                     'council':_council_view(council_source.get('council'),council_source.get('council_reconsideration')),
                     'council_round':council_source.get('round'),
                     'feature_tasks':feature_tasks,
                     'feature_experiment_count':feature_experiment_count,
                     'feature_experiment_counts':feature_experiment_counts,
                     'holdout':{'metrics':report['holdout'].get('metrics',{})} if report.get('holdout') else None,
                     'stacking':_stacking_view(report.get('stacking')),
                     'holdout_opened':(run_dir/'holdout-opened.json').exists(),
                     'inference':inference if inference is not None else report.get('inference',{}),
                     'inference_source':'global_ledger' if inference is not None else None,
                     'active_aim':order[index] if index<len(order) else None,
                     'events':[{'time':e.get('time'),'event':e.get('event'),
                                'detail':{k:v for k,v in e.get('detail',{}).items()
                                          if k in ('round','aim','tool','accepted_id','reason','max_rounds','calls')
                                          and isinstance(v,(str,int,float,bool,type(None)))}}
                               for e in events]})
    return _public_view({'runs':runs,'manifest':manifest,
                         'exported_at':time.time()},'local_live')

def session_snapshot(roots, selections=None):
    """Merge explicit experiment selections; never blend models across runs.

    A selected restart can be represented by its actual plan before the first
    checkpoint exists. This creates only a display projection, no learner state.
    The exporter bypasses mirrors so a stale snapshot cannot mask progress.
    """
    roots=[Path(root) for root in roots]
    if not roots or len({root.name for root in roots})!=len(roots):
        raise ValueError('Provide experiment directories with distinct names')
    selections=selections or {}
    candidates={}
    manifests=[]
    for root in roots:
        view=snapshot(root,use_mirror=False)
        manifests.append(view['manifest'])
        runs=view['runs']
        plan=read(root/'rerun-plan.json',{})
        if isinstance(plan,dict) and _text(plan.get('participant')) and _text(plan.get('target')):
            key=plan['participant']+'/'+plan['target']
            if not any(run['key']==key for run in runs):
                runs.append({'key':key,'participant':plan['participant'],'target':plan['target'],
                             'source_experiment':root.name,'status':'preparing',
                             'round_limit':plan.get('new_round_limit'),
                             'prior_attempted_rounds':plan.get('prior_attempted_rounds'),
                             'start_mode':('empty_restart' if plan.get('restart')==
                                           'empty personal model and fresh feature store' else None),
                             'model':[],'features':[],'rounds':[],'completed_rounds':None,
                             'feature_tasks':[]})
        for run in runs:
            candidates.setdefault(run['key'],[]).append(run)
    if any(key not in candidates for key in selections):
        raise ValueError('An explicitly selected participant/target has no checkpoint or restart plan')
    chosen=[]
    for key,options in sorted(candidates.items()):
        requested=selections.get(key)
        if requested is None and len(options)>1:
            raise ValueError('Duplicate participant/target requires explicit --select: '+key)
        matches=[run for run in options if requested is None or run['source_experiment']==requested]
        if len(matches)!=1:
            raise ValueError('Selected experiment has no checkpoint or restart plan for '+key)
        run=dict(matches[0])
        run['superseded_experiments']=[other['source_experiment'] for other in options
                                     if other['source_experiment']!=run['source_experiment']]
        chosen.append(run)
    common={key:value for key,value in manifests[0].items()
            if all(manifest.get(key)==value for manifest in manifests[1:])}
    return _public_view({'runs':chosen,'manifest':common,'exported_at':time.time()},'remote_snapshot')


def serve(root,port=8840):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/api/state':
                body=json.dumps(snapshot(root),ensure_ascii=False).encode()
                kind='application/json; charset=utf-8'
            elif self.path in ('/','/index.html'):
                body=PAGE.encode();kind='text/html; charset=utf-8'
            else:
                self.send_error(404);return
            self.send_response(200)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    print(f'Private dashboard: http://127.0.0.1:{port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()
