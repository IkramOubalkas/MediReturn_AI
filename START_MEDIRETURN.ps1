$ErrorActionPreference = 'Stop'
$root = 'C:\Users\ikram\OneDrive\Desktop\MediReturn_AI'
Set-Location -LiteralPath $root
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) { throw 'Project Python environment missing.' }
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
# Ollama is optional at startup; the assistant explicitly labels its fallback.
try {
    $null = Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 3
} catch {
    $ollama = Get-Command ollama -ErrorAction SilentlyContinue
    $exe = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
    if ($ollama) { $exe = $ollama.Source }
    if (Test-Path -LiteralPath $exe) {
        Start-Process -FilePath $exe -ArgumentList 'serve' -WindowStyle Hidden
        Write-Host 'Ollama starting locally.'
    } else { Write-Warning 'Ollama not found; assistant may use local excerpts.' }
}
@'
import json, subprocess, sys, webbrowser
from pathlib import Path
from urllib.parse import urlparse
import requests

root = Path.cwd()
art = root / 'artifacts'
api_file = art / 'phase08_api/endpoints.json'
web_file = art / 'phase09_website/endpoints.json'

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def safe_url(url):
    u = urlparse(url)
    if u.scheme != 'https' or u.hostname != '127.0.0.1' or not u.port:
        raise ValueError('Expected local HTTPS endpoint')
    return url.rstrip('/')

def healthy(file, field, route):
    try:
        url = safe_url(read(file)[field])
        cert = read(api_file)['certificate']
        response = requests.get(url + route, verify=cert, timeout=4)
        return response.ok
    except (OSError, ValueError, KeyError, requests.RequestException):
        return False

def run(module):
    subprocess.run([sys.executable, '-m', module], cwd=root, check=True)

api_restarted = not healthy(api_file, 'api', '/health')
if api_restarted:
    print('Starting local API...', flush=True)
    run('scripts.setup_phase08')
if api_restarted or not healthy(web_file, 'website', '/') or not healthy(web_file, 'website', '/health'):
    print('Starting local website...', flush=True)
    run('scripts.setup_phase09')
assert healthy(api_file, 'api', '/health'), 'API health failed'
assert healthy(web_file, 'website', '/health'), 'Website proxy health failed'
url = safe_url(read(web_file)['website'])
cert = read(api_file)['certificate']
with requests.Session() as session:
    session.verify = cert
    r = session.post(url + '/demo/session', headers={'Origin': url, 'X-MediReturn-Demo': '1'}, timeout=15)
    r.raise_for_status()
    token = r.json()['access_token']
    dashboard = session.get(url + '/v1/dashboard', headers={'Authorization': 'Bearer ' + token}, timeout=15)
    dashboard.raise_for_status()
    assert 'dossiers' in dashboard.json()
print('DIRECT ACCESS VERIFIED:', url, flush=True)
webbrowser.open(url)

out = art / 'phase12_final'
out.mkdir(parents=True, exist_ok=True)
checks = {'local_https_and_dashboard': True}
for name, path, predicate in [
    ('frozen_final_test', out/'test_evaluation.json', lambda d: not d['training_performed'] and not d['threshold_retuned'] and all(v['patient_split_disjoint'] for v in d['cohorts'].values())),
    ('docker_single_worker', art/'phase11_deployment/docker_single_worker.json', lambda d: d['parity'] and d['tls_verified']),
    ('docker_two_worker', art/'phase11_deployment/docker_two_workers.json', lambda d: d['parity'] and d['tls_verified'] and len(d['benchmark']['workers_observed']) >= 2),
    ('kubernetes', art/'phase11_deployment/k8s_summary.json', lambda d: d['parity'] and d['self_healing'] and d['rollback_verified'] and d['scaled_pods_observed'] == 4),
    ('ollama_previous_live_check', art/'phase10_advanced/verification.json', lambda d: d['assistant_mode'].startswith('Ollama')),
]:
    try:
        data = read(path)
        checks[name] = bool(predicate(data))
        if name.startswith('docker_'):
            print(name, json.dumps(data['benchmark']))
    except (OSError, KeyError, ValueError, TypeError):
        checks[name] = False
report = {'checks': checks, 'scope': 'Current website HTTP check and previously saved evidence; not a fresh deployment or visual browser test', 'browser_interactions_pending': True, 'additional_orange_widgets_pending': True, 'clinical_validation': False}
(out/'launch_and_evidence.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
print('MEDIRETURN READY - no Git actions')
'@ | & $py -
if ($LASTEXITCODE -ne 0) { throw 'Startup or verification failed. Send terminal output.' }
