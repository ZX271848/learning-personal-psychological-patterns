"""Local, independently usable experiment launcher and learning dashboard."""
from __future__ import annotations
from .atomic_files import replace_file

import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import tempfile
import time
from urllib.parse import urlsplit, parse_qs
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .billing import MonetaryBudget
from .providers import QWEN_BASE_URL, QWEN_MODEL
from .dashboard import PAGE as LEARNING_PAGE, snapshot

ROOT = Path(__file__).resolve().parents[1]
PARTICIPANTS = ["p06", "p01", "p04"] + [f"p{i:02d}" for i in range(1, 17) if i not in (6, 1, 4)]


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    replace_file(temporary, path)


def credential_path(provider="deepseek"):
    filename = "qwen-beijing" if provider == "qwen" else "deepseek"
    target = Path.home() / '.psych-agent' / 'secrets' / f'{filename}.dpapi.xml'
    if target.is_file():
        return target
    # Packaged Codex processes virtualize AppData writes into their LocalCache.
    # Explorer-launched clients cannot see that logical path. Keep only the
    # existing DPAPI ciphertext in a non-virtualized, per-user home directory.
    for source in legacy_credential_paths(filename):
        if source.is_file():
            migrate_encrypted_credential(source, target)
            break
    return target


def legacy_credential_paths(filename):
    local = os.environ.get("LOCALAPPDATA", "")
    if os.name == "nt":
        import ctypes
        buffer = ctypes.create_unicode_buffer(32768)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 28, None, 0, buffer) == 0:
            local = buffer.value
    candidates = [Path(local) / f"PsychAgent/secrets/{filename}.dpapi.xml"]
    packages = Path(local) / 'Packages'
    if packages.is_dir():
        candidates.extend(sorted(packages.glob(f'OpenAI.Codex_*/LocalCache/Local/PsychAgent/secrets/{filename}.dpapi.xml')))
    return candidates


def migrate_encrypted_credential(source, target):
    """Atomic, no-overwrite migration of ciphertext; no decryption or logging."""
    target = Path(target)
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(Path(source).read_bytes())
        try:
            # Publish a complete file atomically without replacing a newer key.
            os.link(temporary, target)
        except FileExistsError:
            pass
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def credential_status(provider="deepseek"):
    variable = "DASHSCOPE_API_KEY" if provider == "qwen" else "DEEPSEEK_API_KEY"
    if os.environ.get(variable, "").strip():
        return True, f"API key configured through {variable}"
    try:
        path = credential_path(provider)
        available = path.is_file()
        # is_file may turn an OS permission error into False on newer Python.
        if not available:
            path.stat()
        return available, "已有本机密钥" if available else "本机密钥路径不是文件"
    except FileNotFoundError:
        return False, "未找到本机保存的密钥"
    except OSError:
        return False, "当前服务无法读取本机密钥文件"


def credential(provider="deepseek"):
    variable = "DASHSCOPE_API_KEY" if provider == "qwen" else "DEEPSEEK_API_KEY"
    if value := os.environ.get(variable, "").strip():
        return value
    if os.name != "nt":                      # POSIX compute host: a 600 file in a 700 directory (harness/remote_key.py)
        stored = Path.home() / ".psy" / ("qwen-beijing.key" if provider == "qwen" else "deepseek.key")
        if stored.is_file():
            return stored.read_text(encoding="utf-8").strip()
        raise RuntimeError(f"no key in {stored}")
    if not credential_path(provider).is_file():
        raise RuntimeError("未找到本机保存的模型密钥。")
    script = r"""
$ErrorActionPreference='Stop'
$s=Import-Clixml -LiteralPath $env:PSYCH_AGENT_CREDENTIAL_FILE
$b=[Runtime.InteropServices.Marshal]::SecureStringToBSTR($s)
try {[Console]::Write([Runtime.InteropServices.Marshal]::PtrToStringBSTR($b))}
finally {[Runtime.InteropServices.Marshal]::ZeroFreeBSTR($b)}
"""
    environment = {**os.environ, "PSYCH_AGENT_CREDENTIAL_FILE": str(credential_path(provider))}
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                            capture_output=True, timeout=20, env=environment, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode or not result.stdout:
        raise RuntimeError("当前 Windows 账户无法读取保存的密钥。")
    return result.stdout.decode("utf-8").strip()


def process_alive(pid):
    if os.name != "nt":
        return False
    import ctypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
    finally:
        kernel.CloseHandle(handle)


class Application:
    def __init__(self, output, python=None, *, provider="deepseek"):
        if provider not in ("deepseek", "qwen"):
            raise ValueError("Unsupported application provider")
        self.provider = provider
        self.model = QWEN_MODEL if provider == "qwen" else "deepseek-flash"
        self.effort = "medium" if provider == "qwen" else "low"
        self.workspace = Path(output).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.output = self.workspace
        self.python = python or sys.executable
        self.lock = threading.RLock()
        self.thread = None
        self.child = None
        self.stop = threading.Event()
        self.shutting_down = False
        self.state_path = self.workspace / "application.json"
        self.state = read_json(self.state_path, {"phase": "idle", "message": "尚未开始学习。", "queue": []})
        if self.state.get("run_directory"):
            current = (self.workspace / self.state["run_directory"]).resolve()
            if not current.is_relative_to(self.workspace / "runs"):
                raise ValueError("实验目录必须位于工作区 runs 内。")
            self.output = current
            self.output.mkdir(parents=True, exist_ok=True)
        if self.state.get("phase") in ("running", "pausing"):
            if process_alive(self.state.get("pid", 0)):
                self.state.update(phase="external", message="已检测到之前启动的学习进程；可以请求其在本轮后暂停。")
            else:
                self.state.update(phase="paused", message="上次运行已停止，可从保存的进度继续。")

    def _save(self, **changes):
        with self.lock:
            self.state.update(changes, updated=time.time())
            write_json(self.state_path, self.state)

    def status(self):
        with self.lock:
            orphaned = self.state.get("phase") == "external" or (
                self.state.get("phase") == "pausing" and not (self.thread and self.thread.is_alive()))
            if orphaned and not process_alive(self.state.get("pid", 0)):
                self._save(phase="paused", message="之前的学习进程已停止，可以继续。")
            ready = read_json(ROOT / "public-data" / "pmdata-runtime-readiness.json", {})
            ledger = self.output / "spending.jsonl"
            limit = self.state.get("settings", {}).get("limit_cny", 450)
            costs = MonetaryBudget(ledger, limit, provider=self.provider).snapshot()
            rows = []
            for participant in PARTICIPANTS:
                directory = self.output / participant / "stress_intensity"
                checkpoint = read_json(directory / "checkpoint.json", {})
                report = read_json(directory / "report.json", {})
                state = read_json(directory / "status.json", {})
                rows.append({"participant": participant, "rounds": checkpoint.get("completed_rounds", 0),
                    "hypotheses": len(checkpoint.get("model", [])), "status": state.get("status", "waiting"),
                    "heldout": bool(report.get("holdout_evaluated")), "stop_reason": report.get("stop_reason")})
            available, credential_note = credential_status(self.provider)
            return {**self.state, "credential_note": credential_note, "output_directory": str(self.output), "ready": ready.get("ready") is True,
                    "readiness_note": ready.get("note", "正在完成公开数据时间窗口、模型接入与运行检查。"),
                    "credential_available": available, "cost": costs, "participants": rows,
                    "provider": self.provider, "model": "Qwen3.8-Flash" if self.provider == "qwen" else "DeepSeek V4.1 Flash", "thinking": ("角色 low · 预测/验证关闭" if self.provider == "deepseek" else self.effort), "context_limit": 131072, "context_scope": "per_role"}

    def start(self, settings):
        if not isinstance(settings, dict):
            raise ValueError("启动设置格式错误。")
        fresh = settings.get("fresh_run", False)
        if type(fresh) is not bool:
            raise ValueError("请选择从头开始或继续进度。")
        chosen = settings.get("participants", PARTICIPANTS)
        if not isinstance(chosen, list) or not chosen or any(p not in PARTICIPANTS for p in chosen):
            raise ValueError("请选择 PMData 中的参与者。")
        rounds = settings.get("rounds", 20)
        concurrency = settings.get("concurrency", 32)
        limit = settings.get("limit_cny", 450)
        if type(rounds) is not int or not 1 <= rounds <= 20:
            raise ValueError("每位用户最多 20 轮。")
        if type(concurrency) is not int or not 1 <= concurrency <= 64:
            raise ValueError("并发范围为 1–64。")
        if type(limit) not in (int, float) or not 0 < limit <= 490:
            raise ValueError("费用上限需在 0–490 元内。")
        chosen = [p for p in PARTICIPANTS if p in chosen]
        with self.lock:
            if self.shutting_down or self.state.get("phase") in ("running", "pausing", "external"):
                raise ValueError("已有任务正在运行。")
            if not self.status()["ready"]:
                raise ValueError("数据与接口检查尚未完成，暂不能开始学习。")
            if not credential_path(self.provider).is_file():
                raise ValueError("未找到本机保存的密钥。")
            if fresh:
                # New experiment owns all learned state, feature code, caches, and costs.
                run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
                self.output = self.workspace / "runs" / run_id
                self.output.mkdir(parents=True, exist_ok=False)
                self.state = {"phase": "idle", "queue": [], "run_id": run_id,
                              "run_directory": "runs/" + run_id}
            else:
                previous = self.state.get("settings", {})
                if (self.output / "manifest.json").exists() and previous and rounds != previous.get("rounds", 20):
                    raise ValueError("已有实验的轮数协议已冻结，请继续原轮数。")
                for participant in chosen:
                    report = read_json(self.output / participant / "stress_intensity" / "report.json", {})
                    if report.get("holdout_evaluated"):
                        continue
                    marker = self.output / participant / "stress_intensity" / "holdout-opened.json"
                    if marker.exists() and rounds > read_json(marker, {}).get("requested_round_limit", 0):
                        raise ValueError("该用户已打开保留集，不能再追加学习轮数。")
            self.stop.clear()
            pause = self.output / "pause-request.json"
            pause.unlink(missing_ok=True)
            config = {"participants": chosen, "rounds": rounds, "concurrency": concurrency, "limit_cny": float(limit)}
            self._save(phase="running", message="正在准备启动。", queue=chosen, settings=config, error=None)
            self.thread = threading.Thread(target=self._run, args=(config,), daemon=True)
            self.thread.start()
        return self.status()

    def prepare_shutdown(self):
        with self.lock:
            if (self.status()["phase"] in ("running", "pausing", "external")
                    or (self.thread and self.thread.is_alive())):
                raise ValueError("正在学习，请先请求本轮后暂停，保存完成后再重启或退出服务。")
            self.shutting_down = True
            return {"stopping": True}

    def pause(self):
        with self.lock:
            if self.state.get("phase") not in ("running", "pausing", "external"):
                return self.status()
            self.stop.set()
            write_json(self.output / "pause-request.json", {"requested_at": time.time()})
            self._save(phase="pausing", message="已请求暂停：当前轮完成后保存进度，不再开始下一轮或下一位用户。")
            return self.status()

    def command(self, participant, config):
        command = [self.python, "-m", "psych_agent", "run", "--dataset", "pmdata",
            "--data", str(ROOT / "public-data/prepared/pmdata"),
            "--provenance", str(ROOT / "public-data/prepared/pmdata/manifest.json"),
            "--dataset-skill", str(ROOT / "skills/pmdata/SKILL.md"),
            "--output", str(self.output), "--provider", self.provider, "--model", self.model,
            "--reasoning-effort", self.effort, "--context-limit", "131072",
            "--target", "stress_intensity", "--band", "0.5",
            "--participants", "16", "--only", participant, "--rounds", str(config["rounds"]),
            "--four-search-agents", "--independent-task-budgets", "--concurrency-preset", "api",
            "--parallel-users", "1", "--http-concurrency", str(config["concurrency"]),
            "--spend-limit-cny", str(config["limit_cny"]),
            "--pause-file", str(self.output / "pause-request.json"), "--holdout"]
        if self.provider == "deepseek":
            command.append("--provider-default-output")
        if self.provider == "qwen":
            command.extend(["--base-url", QWEN_BASE_URL])
        previous = read_json(self.output / "manifest.json", {})
        if self.provider == "deepseek" and (previous.get("reasoning_effort_requested"), previous.get("reasoning_effort_effective")) == ("medium", "high"):
            command.append("--acknowledge-reasoning-change")
        return command

    def _run(self, config):
        try:
            environment = os.environ.copy()
            environment["DASHSCOPE_API_KEY" if self.provider == "qwen" else "DEEPSEEK_API_KEY"] = credential(self.provider)
            environment["PYTHONUTF8"] = "1"
            environment["PSYCH_AGENT_LIVE"] = "1"
            for participant in config["participants"]:
                if self.stop.is_set():
                    break
                report_path = self.output / participant / "stress_intensity" / "report.json"
                if read_json(report_path, {}).get("holdout_evaluated"):
                    continue
                self._save(current=participant, message=f"正在学习 {participant} 的压力解释。")
                with (self.output / "runner.log").open("ab") as log:
                    self.child = subprocess.Popen(self.command(participant, config), cwd=ROOT, env=environment,
                        stdout=log, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    self._save(pid=self.child.pid)
                    code = self.child.wait()
                if code:
                    state = read_json(self.output / participant / "stress_intensity" / "status.json", {})
                    self._save(phase="error", message=f"{participant} 已停止，进度已保存。", error=state.get("error", "运行检查失败，请查看运行记录。"), pid=None)
                    return
                if read_json(report_path, {}).get("stop_reason") == "paused":
                    self.stop.set()
                    break
            self._save(phase="paused" if self.stop.is_set() else "complete", pid=None,
                       message="已暂停，可以继续。" if self.stop.is_set() else "所选用户的学习和最终评价已完成。")
        except Exception as exc:
            # Do not propagate subprocess stderr or credential contents into UI.
            self._save(phase="error", pid=None, message="启动失败，尚未继续学习。", error=type(exc).__name__)
        finally:
            self.child = None


HOME = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>个人解释学习 · 控制台</title><style>
:root{font-family:"Segoe UI","Microsoft YaHei",sans-serif;color:#203b34;background:#f2f5f2}*{box-sizing:border-box}body{margin:0}header{background:#193d36;color:#eef5ef;padding:28px max(24px,calc((100vw - 1100px)/2))}h1{font-size:27px;margin:0 0 8px}header p{margin:0;color:#c6d9cf}main{max-width:1150px;margin:auto;padding:24px}.card{background:white;border:1px solid #d6e1d8;border-radius:14px;padding:22px;margin-bottom:18px}.row{display:flex;gap:18px;flex-wrap:wrap}.row>*{flex:1;min-width:190px}h2{font-size:18px;margin:0 0 15px}.status{font-size:21px;margin:8px 0}.muted{color:#687a70;font-size:13px;line-height:1.8}label{display:block;font-size:14px;margin:10px 0 7px}select,input{font:inherit;border:1px solid #c9d8ce;border-radius:8px;padding:10px;width:100%;background:white;color:#244c3d}button,a.button{display:inline-block;font:inherit;text-decoration:none;cursor:pointer;padding:11px 17px;border-radius:8px;border:1px solid #245448;background:#245448;color:white;margin:12px 7px 0 0}button.secondary,a.secondary{background:white;color:#245448}button:disabled{opacity:.45;cursor:default}.big{font-size:26px;font-weight:600;margin-top:6px}.note{background:#edf3ee;padding:14px;border-radius:8px;line-height:1.75}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:11px 8px;border-bottom:1px solid #e1e8e2}th{color:#6b7d71}.error{color:#a14437}#alert{white-space:pre-wrap}details{margin-top:15px}summary{cursor:pointer}a{color:#245448}@media(max-width:600px){main{padding:12px}.card{padding:16px}header{padding:24px}}
</style><header><h1>个人解释学习</h1><p>PMData · 历史行为与压力报告 · 独立实验入口</p></header><main>
<section class="card"><div class="row"><div><h2>当前状态</h2><div id="phase" class="status">读取中…</div><div id="message" class="muted"></div></div><div><h2>模型</h2><div id="model">读取中…</div><p class="muted">thinking：<span id="thinking">读取中…</span> · 每个连续角色独立 128K<br>思考与最终输出均计入生成费用。</p></div></div><div id="alert" class="error"></div><a class="button secondary" href="/learning">查看学习过程与个人模型 →</a></section>
<section class="card"><h2>启动或继续</h2><label for="run-mode">运行方式</label><select id="run-mode"><option value="fresh">从头开始 · 新建独立 run</option><option value="resume">继续当前 run · 保留进度</option></select><p id="run-directory" class="muted" style="overflow-wrap:anywhere"></p><div class="row"><div><label for="participant">学习哪些用户</label><select id="participant"><option value="all">全部 16 位（p06 开始，逐位学习）</option></select></div><div><label for="rounds">每位用户最多轮数</label><input id="rounds" type="number" min="1" max="20" value="20"></div><div><label for="limit">本次实验累计费用上限（元）</label><input id="limit" type="number" min="1" max="490" value="450"></div></div><details><summary>运行设置</summary><label for="concurrency">同时推理的请求数</label><select id="concurrency"><option>8</option><option>16</option><option selected>32</option><option>64</option></select><p class="muted">并发用于同一用户的搜索与验证。暂停后继续保留原模型、经验与已用轮数；更改轮数不能重置已看的保留集。</p></details><button id="start" onclick="act('start')">开始学习</button><button class="secondary" id="pause" onclick="act('pause')">当前轮后暂停</button><p id="ready" class="muted"></p></section>
<section class="card"><h2>实际用量</h2><div class="row"><div><span class="muted">按已报告 token 估算费用</span><div id="cost" class="big">¥0.00</div></div><div><span class="muted">累计输入 token</span><div id="input" class="big">0</div></div><div><span class="muted">累计生成 token（含 thinking）</span><div id="output" class="big">0</div></div></div><p id="costnote" class="muted"></p></section>
<section class="card"><h2>用户进度</h2><table><thead><tr><th>用户</th><th>完成轮数</th><th>当前画像</th><th>状态</th><th></th></tr></thead><tbody id="users"></tbody></table></section>
<section class="card"><h2>这次在学习什么</h2><div class="note">学习压力升高、降低或平稳可能对应的自然心理解释及行为画像；找不到可用规律也是正常结果。使用步数、心率、活动和睡眠等已有信号，参与者来自一般成人运动与生活记录队列，个人职业未知。时间语义按冻结的数据集协议执行，当前研究不宣称已实现实时预测。</div><p class="muted">本页仅本机访问。密钥由当前 Windows 账户加密保存，不展示在页面中。这里是研究工具，不是手机采集应用。</p></section></main><script>
const token='__TOKEN__';const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));let initialized=false;
const names={idle:'尚未开始',running:'正在学习',pausing:'等待本轮完成',paused:'已暂停',complete:'已完成',error:'需要处理',external:'已有学习进程'};
async function refresh(){try{const s=await(await fetch('/api/control',{cache:'no-store'})).json();document.getElementById('run-directory').textContent='当前目录：'+(s.output_directory||'');document.getElementById('model').textContent=s.model;document.getElementById('thinking').textContent=s.thinking;const busy=['running','pausing','external'].includes(s.phase);document.getElementById('phase').textContent=names[s.phase]||s.phase;document.getElementById('message').textContent=s.message||'';document.getElementById('alert').textContent=s.error||'';document.getElementById('ready').textContent=s.readiness_note+(' · '+(s.credential_note||(s.credential_available?'已有本机密钥':'尚无密钥')));document.getElementById('start').disabled=busy||!s.ready||!s.credential_available;document.getElementById('pause').disabled=!busy;if(!initialized){for(const p of s.participants){const o=document.createElement('option');o.value=p.participant;o.textContent=p.participant;document.getElementById('participant').append(o)}document.getElementById('participant').value=s.settings?.participants?.length===1?s.settings.participants[0]:'p06';document.getElementById('run-mode').value=['paused','error'].includes(s.phase)?'resume':'fresh';if(s.settings){document.getElementById('rounds').value=s.settings.rounds;document.getElementById('limit').value=s.settings.limit_cny;document.getElementById('concurrency').value=s.settings.concurrency}initialized=true}const c=s.cost;document.getElementById('cost').textContent='¥'+c.reported_usage_estimate_cny.toFixed(2);document.getElementById('input').textContent=c.prompt_tokens.toLocaleString();document.getElementById('output').textContent=c.completion_tokens.toLocaleString();document.getElementById('costnote').textContent='费用上限 ¥'+c.limit_cny+'；进行中或用量未知请求的保守预留 ¥'+c.pending_or_unknown_reservation_cny.toFixed(2)+'。最终以供应商账单为准，每 5 秒更新。';document.getElementById('users').innerHTML=s.participants.map(p=>'<tr><td>'+esc(p.participant)+'</td><td>'+p.rounds+'</td><td>'+p.hypotheses+'</td><td>'+esc(p.heldout?'已完成最终评价':p.status==='running'?'学习中':p.status==='error'?'已停止':p.rounds?'已有进度':'等待')+'</td><td><a href="/learning#run='+encodeURIComponent(p.participant+'/stress_intensity')+'&page=overview">查看</a></td></tr>').join('')}catch(e){document.getElementById('alert').textContent='无法连接本机服务：'+e.message}}
async function act(action){document.getElementById('start').disabled=true;const p=document.getElementById('participant').value;const body=action==='start'?{fresh_run:document.getElementById('run-mode').value==='fresh',participants:p==='all'?Array.from(document.querySelectorAll('#participant option')).map(x=>x.value).filter(x=>x!=='all'):[p],rounds:Number(document.getElementById('rounds').value),limit_cny:Number(document.getElementById('limit').value),concurrency:Number(document.getElementById('concurrency').value)}:{};try{const r=await fetch('/api/'+action,{method:'POST',headers:{'Content-Type':'application/json','X-Psych-Agent-Token':token},body:JSON.stringify(body)});const d=await r.json();if(!r.ok){document.getElementById('alert').textContent=d.error;return}if(action==='start')document.getElementById('run-mode').value='resume';await refresh()}catch(e){document.getElementById('alert').textContent=e.message}}refresh();setInterval(refresh,5000);
</script></html>'''


def handler_for(application, port):
    token = secrets.token_urlsafe(32)
    origin = f"http://127.0.0.1:{port}"

    class Handler(BaseHTTPRequestHandler):
        def respond(self, value, status=200, html=False):
            body = value.encode("utf-8") if html else json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8" if html else "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") != f"127.0.0.1:{port}":
                self.respond({"error": "Unsupported host"}, 403)
                return
            parsed = urlsplit(self.path)
            query = parse_qs(parsed.query)
            if parsed.path == '/api/client-info':
                self.respond({'application':'psych-agent','workbench_version':2,'service_control':True,'pid':os.getpid(),'output':str(application.output)})
            elif parsed.path == '/workbench':
                self.respond((Path(__file__).parent/'workbench.html').read_text(encoding='utf-8').replace('__TOKEN__',token), html=True)
            elif parsed.path in ('/assets/workbench.js','/assets/workbench.css'):
                path = Path(__file__).parent/parsed.path.rsplit('/',1)[1]
                data = path.read_bytes()
                self.send_response(200)
                self.send_header('Content-Type','text/javascript; charset=utf-8' if path.suffix=='.js' else 'text/css; charset=utf-8')
                self.send_header('Content-Length',str(len(data)))
                self.send_header('Cache-Control','no-store')
                self.end_headers();self.wfile.write(data)
            elif parsed.path in ('/api/workbench','/api/context'):
                try:
                    from .live import workbench_snapshot, load_context
                    run = query.get('run',[''])[0]
                    result = (workbench_snapshot(application.output,run,int(query.get('cursor',['0'])[0]))
                              if parsed.path=='/api/workbench' else load_context(application.output,run,
                                  query.get('role',[''])[0],query.get('request_id',[None])[0],
                                  int(query.get('offset',['0'])[0])))
                    self.respond(result)
                except (ValueError, OSError) as exc:
                    self.respond({'error':str(exc)},400)
            elif self.path in ("/", "/index.html"):
                page=HOME.replace("__TOKEN__", token).replace('<main>', '<main><p><a href="/workbench">← 返回研究工作台</a></p>',1)
                self.respond(page, html=True)
            elif self.path == "/learning":
                page = LEARNING_PAGE.replace("个人解释学习 · SENTIP", "个人解释学习 · PMData")
                page = page.replace("SENTIP · 瑞士孕妇队列 · 解释、画像与新特征共同演化", "PMData · 成人运动与生活记录 · 历史行为与压力报告")
                page = page.replace('<main>', '<main><p><a class="page-link" href="/workbench">← 返回研究工作台</a> <a class="page-link" href="/">实验控制台</a></p>', 1)
                self.respond(page, html=True)
            elif self.path == "/api/control":
                self.respond(application.status())
            elif self.path == "/api/state":
                self.respond(snapshot(application.output))
            else:
                self.respond({"error": "Not found"}, 404)

        def do_POST(self):
            if (self.headers.get("Host") != f"127.0.0.1:{port}" or self.headers.get("Origin") != origin
                    or self.headers.get("X-Psych-Agent-Token") != token):
                # Drain small rejected bodies before closing: otherwise Windows
                # can reset the socket and hide the explicit 403 response.
                try:
                    rejected_length = int(self.headers.get("Content-Length", 0))
                    if 0 < rejected_length <= 4096:
                        self.connection.settimeout(2)
                        self.rfile.read(rejected_length)
                except (ValueError, OSError):
                    pass
                self.respond({"error": "Only this local control page may change the experiment"}, 403)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 <= length <= 4096:
                    # Drain modest rejected bodies so Windows can deliver the
                    # explicit error instead of resetting a socket with unread data.
                    if 0 < length <= 65536:
                        self.connection.settimeout(2)
                        self.rfile.read(length)
                    raise ValueError("请求过大。")
                settings = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/api/start":
                    result = application.start(settings)
                elif self.path == "/api/pause":
                    result = application.pause()
                elif self.path == "/api/service-stop":
                    result = application.prepare_shutdown()
                    self.respond(result)
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return
                else:
                    self.respond({"error": "Not found"}, 404)
                    return
                self.respond(result)
            except (ValueError, RuntimeError) as exc:
                self.respond({"error": str(exc)}, 409)

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    parser.add_argument("--provider", choices=("deepseek", "qwen"), default="deepseek")
    parser.add_argument("--port", type=int, default=8843)
    args = parser.parse_args()
    output = args.output or str(ROOT / "artifacts" / "experiments" / args.provider)
    app = Application(output, provider=args.provider)
    print(f"Psych Agent: http://127.0.0.1:{args.port}", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(app, args.port))
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
