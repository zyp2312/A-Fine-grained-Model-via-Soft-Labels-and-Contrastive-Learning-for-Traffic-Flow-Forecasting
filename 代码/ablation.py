"""消融实验运行器 - 实时输出到日志"""
import sys, os, json, subprocess, time, shutil
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)
sys.path.insert(0, BASE)

LOG_FILE = os.path.join(BASE, 'ablation_results.txt')
TRAIN_LOG = os.path.join(BASE, 'ablation_train_log.txt')

def log(msg, also_print=True):
    t = datetime.now().strftime('%H:%M:%S')
    line = f'[{t}] {msg}'
    if also_print: print(line, flush=True)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

def run_train(logfile, extra_env=None):
    """运行训练，输出写入logfile"""
    env = os.environ.copy()
    if extra_env: env.update(extra_env)

    cmd = [sys.executable, 'train.py', '--epochs', '30', '--lr', '1e-4', '--batch', '128',
           '--lambda_div', '0.1', '--tau_rank', '0.5', '--alpha', '0.3', '--lambda_CL', '0.3',
           '--temperature', '0.22', '--prune', '0.8', '--seed', '42']

    with open(logfile, 'w', encoding='utf-8') as lf:
        proc = subprocess.Popen(cmd, cwd=BASE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, env=env, bufsize=1)
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            # 打印关键行到控制台
            if 'val_acc:' in line or 'Epoch [' in line and '100%' in line:
                print(f'  {line.rstrip()}', flush=True)
        proc.wait()
    return proc.returncode

def parse_best_epoch(logfile):
    """从训练日志解析最佳epoch"""
    best_val, best_ep = 0, 0
    with open(logfile, encoding='utf-8', errors='replace') as f:
        for line in f:
            if 'val_acc:' in line:
                try:
                    ep = int(line.split('Epoch [')[1].split('/')[0])
                    val = float(line.split('val_acc:')[1].strip().split(',')[0].split()[0])
                    if val > best_val: best_val, best_ep = val, ep
                except: pass
    return best_ep, best_val

def run_eval(weight_path):
    """运行评估"""
    r = subprocess.run([sys.executable, 'evaluate.py', '--weight', weight_path],
                      cwd=BASE, capture_output=True, text=True)
    return r.stdout

def run_experiment(name, config_overrides):
    log(f'=== START {name} ===')

    # 修改配置
    cfg_path = os.path.join(BASE, 'models', 'configuration', 'resnet_536.json')
    with open(cfg_path) as f: cfg = json.load(f)
    log(f'  Params: {json.dumps(config_overrides)}')
    for k, v in config_overrides.items():
        cfg[k] = v
    with open(cfg_path, 'w') as f: json.dump(cfg, f, indent=2)

    # 训练
    t0 = time.time()
    train_log = os.path.join(BASE, f'train_log_{name}.txt')
    ret = run_train(train_log)
    elapsed = time.time() - t0

    if ret != 0:
        log(f'  Train FAILED (exit={ret})')
        return

    best_ep, best_val = parse_best_epoch(train_log)
    log(f'  Train: best_epoch={best_ep}, val_acc={best_val:.4f}, time={elapsed/60:.0f}min')

    # 找权重
    wdir = os.path.join(BASE, 'results', 'weights', 'KDSelector')
    wfiles = [f for f in os.listdir(wdir) if f'epoch_{best_ep}' in f]
    if not wfiles:
        wfiles = sorted([f for f in os.listdir(wdir) if 'epoch_' in f],
                       key=lambda x: os.path.getmtime(os.path.join(wdir, x)), reverse=True)
    if not wfiles:
        log(f'  ERROR: No weight found')
        return
    wpath = os.path.join(wdir, wfiles[0])
    log(f'  Weight: {wpath}')

    # 评估
    eval_out = run_eval(wpath)
    for line in eval_out.split('\n'):
        line = line.strip()
        if line and any(kw in line for kw in ['PEMS03', 'PEMS04', 'PEMS07', 'PEMS08', 'Avg vs Oracle', 'Avg vs BestSingle', 'Better than']):
            log(f'  {line}')

    log(f'=== DONE {name} ===')
    log('')

# ============ 主流程 ============
log('ABLATION RUNNER STARTED')
log(f'Log: {LOG_FILE}')
log('')

# 实验一: 残差块层数
experiments = [
    ('residual_nl1', {'num_layers': 1, 'mid_channels': 128}),
    ('residual_nl5', {'num_layers': 5, 'mid_channels': 64}),
    ('residual_nl7', {'num_layers': 7, 'mid_channels': 48}),
]

for name, overrides in experiments:
    run_experiment(name, overrides)

# 恢复默认
with open(os.path.join(BASE, 'models', 'configuration', 'resnet_536.json')) as f:
    cfg = json.load(f)
cfg['num_layers'] = 3; cfg['mid_channels'] = 64
with open(os.path.join(BASE, 'models', 'configuration', 'resnet_536.json'), 'w') as f:
    json.dump(cfg, f, indent=2)

log('ALL DONE')
