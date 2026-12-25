"""Run a real LLM agent against a workspace with a tool budget and record the trajectory."""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

API_URL = os.environ.get('AGENT_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
MODEL = os.environ.get('AGENT_MODEL', 'qwen-flash')

TOOLS = [
    {'type': 'function', 'function': {'name': 'list_files', 'description': 'List files in the workspace', 'parameters': {'type': 'object', 'properties': {}}}},
    {'type': 'function', 'function': {'name': 'read_file', 'description': 'Read a text file relative to the workspace', 'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']}}},
    {'type': 'function', 'function': {'name': 'run_python', 'description': 'Run Python code in the workspace directory (cwd=workspace) and return stdout/stderr', 'parameters': {'type': 'object', 'properties': {'code': {'type': 'string'}}, 'required': ['code']}}},
    {'type': 'function', 'function': {'name': 'submit_answer', 'description': 'Submit physical parameter vector p once to finish and grade the episode', 'parameters': {'type': 'object', 'properties': {'p': {'type': 'array', 'items': {'type': 'number'}}}, 'required': ['p']}}},
]

SYSTEM = ('You are solving a scientific parameter-estimation task in a workspace folder. '
          'Read README.md, task.json and initial_fit.py, inspect observations.csv, audit unit conversions, '
          'and fit positive physical model parameters. Keep tool calls efficient. '
          'When confident, call submit_answer ONCE with physical parameter list p in model-native units. '
          'Do not modify answer.json directly to fake results.')


def llm_chat(messages, api_key, model):
    body = json.dumps({'model': model, 'messages': messages, 'tools': TOOLS, 'tool_choice': 'auto', 'temperature': 0.1}).encode()
    req = urllib.request.Request(API_URL.rstrip('/') + '/chat/completions', data=body, headers={'Authorization': 'Bearer ' + api_key, 'Content-Type': 'application/json'})
    data = json.loads(urllib.request.urlopen(req, timeout=90).read().decode('utf-8'))
    return data['choices'][0]['message']


def safe_path(ws, rel):
    root = ws.resolve()
    p = (ws / rel).resolve()
    if p != root and root not in p.parents:
        raise ValueError('path outside workspace')
    return p


def run_episode(repo, ws_src, out_dir, model=MODEL, budget=12, api_key=None):
    import shutil, tempfile
    from grader import grade_workspace
    api_key = api_key or os.environ['DASHSCOPE_API_KEY']
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='fittrace_ws_'))
    ws = tmp / 'workspace'
    shutil.copytree(ws_src, ws)
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': f'Work on workspace for task in task.json. Submit physical p when ready. You have at most {budget} tool calls.'}]
    events = []
    submitted = None
    t0 = time.time()
    turns = 0
    while len([e for e in events if e.get('kind') == 'tool']) < budget and turns < budget + 2 and submitted is None:
        turns += 1
        msg = llm_chat(messages, api_key, model)
        messages.append(msg)
        calls = msg.get('tool_calls') or []
        if not calls:
            if (msg.get('content') or '').strip():
                messages.append({'role': 'user', 'content': 'Continue using tools or call submit_answer with your final physical p.'})
            continue
        for tc in calls:
            if submitted is not None:
                break
            name = tc['function']['name']
            args = json.loads(tc['function'].get('arguments') or '{}')
            err = None
            out = None
            try:
                if name == 'list_files':
                    out = sorted(p.name for p in ws.iterdir())
                elif name == 'read_file':
                    out = safe_path(ws, args['path']).read_text(encoding='utf-8')[:5000]
                elif name == 'run_python':
                    p = subprocess.run([sys.executable, '-c', args['code']], cwd=str(ws), capture_output=True, text=True, timeout=25)
                    out = (p.stdout + ('\nSTDERR:' + p.stderr if p.stderr else ''))[-3500:]
                elif name == 'submit_answer':
                    sub = {'p': args['p']}
                    (ws / 'answer.json').write_text(json.dumps(sub), encoding='utf-8')
                    out = grade_workspace(repo, ws, sub)
                    submitted = sub
                else:
                    err = 'unknown tool ' + name
            except Exception as e:
                err = str(e)[:300]
            events.append(dict(step=len(events) + 1, kind='tool', op=name, arg=args, out=out, error=err))
            messages.append({'role': 'tool', 'tool_call_id': tc['id'], 'name': name, 'content': json.dumps({'result': out, 'error': err}, ensure_ascii=False)[:3800]})
    if submitted is None:
        grade = {'passed': False, 'reason': 'budget exhausted without submit_answer'}
        failure_class = 'agent_execution_error'
    else:
        grade = submitted if 'passed' in submitted else grade_workspace(repo, ws, submitted)
        failure_class = None if grade['passed'] else 'agent_execution_error'
    record = dict(model=model, workspace=(Path(ws_src).name), budget=budget, elapsed_s=round(time.time() - t0, 2),
                  env_python=sys.version.split()[0], events=events, submitted=submitted, grading=grade,
                  passed=bool(grade.get('passed')), failure_class=failure_class)
    fp = out_dir / f"agent_{record['workspace']}_{model}_{int(t0)}.json"
    fp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    shutil.rmtree(tmp, ignore_errors=True)
    return record, fp


if __name__ == '__main__':
    rec, fp = run_episode(sys.argv[1], sys.argv[2], sys.argv[3], model=sys.argv[4] if len(sys.argv) > 4 else MODEL)
    print(json.dumps({k: rec[k] for k in ('model', 'workspace', 'budget', 'passed', 'failure_class', 'elapsed_s')}, ensure_ascii=False))
    print(str(fp))
