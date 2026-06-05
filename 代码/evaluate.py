"""
KDSelector 评估脚本
计算: MAE vs Oracle, vs 单一最优模型, 选择分布, Top-k命中率
"""
import sys, os, json, torch, numpy as np, pandas as pd, re, argparse
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.model.resnet import ResNetBaseline
from text_process import TextMLP, process_text
from utils.timeseries_dataset import TimeseriesDataset
from torch.utils.data import DataLoader
from transformers import BertModel


MODEL_NAMES = ['AGCRN','D2STGNN','DCRNN','GraphWaveNet','GWNetRAFTFusion',
               'STMetaRAFTFusion','STMetaRAFTFuRelV3','STMetaRAFTFuResV2']
DATASETS = ['PEMS03','PEMS04','PEMS07','PEMS08']


def load_model(weight_path):
    ckpt = torch.load(weight_path, map_location='cpu')
    with open('models/configuration/resnet_536.json') as f:
        cfg = json.load(f)
    cfg['text_embed_dim'] = 536
    cfg['dataset_embed_dim'] = 32

    model = ResNetBaseline(**cfg)
    model.load_state_dict(ckpt['model'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device).eval()

    bert = BertModel.from_pretrained('models/blocks/bert-base-uncased').to(device).eval()
    mlp_text = TextMLP(768, 536).to(device)
    if 'mlp_text' in ckpt:
        mlp_text.load_state_dict(ckpt['mlp_text'])
    mlp_text.eval()

    return model, bert, mlp_text, device


def evaluate_dataset(model, bert, mlp_text, device, ds_name):
    """评估单个数据集"""
    ds_folder = ds_name  # PEMS03 etc.
    data_path = 'data/pems_512_pca_v2'

    # 加载测试数据
    test_files = [f'{ds_folder}/{ds_folder}_test.out.csv']
    ds = TimeseriesDataset(data_path, fnames=test_files, verbose=False)
    loader = DataLoader(ds, batch_size=128, shuffle=False)

    # 推理
    all_preds = []; all_labels = []; topk_hits = {1:0, 2:0, 3:0}; total = 0
    with torch.no_grad():
        for batch in loader:
            inputs, labels, _, texts, dids = batch
            inputs = inputs.to(device); dids = dids.to(device)
            tf = process_text(texts, device, 536, bert, mlp_text, LLM_mode='eval')
            outputs = model(inputs.float(), dataset_ids=dids, text_features=tf)
            all_preds.extend(outputs.argmax(dim=-1).cpu().int().tolist())
            all_labels.extend(labels.long().tolist())
            for k in [1,2,3]:
                tp = torch.topk(outputs, k=k, dim=1).indices
                topk_hits[k] += (tp == labels.long().unsqueeze(1).to(device)).any(dim=1).sum().item()
            total += len(labels)

    # 加载MAE分数
    ds_lower = ds_name.lower()
    score_path = f'data/pems/{ds_name}/{ds_lower}_score_8model/{ds_name}_all_models_results.csv'
    df = pd.read_csv(score_path)
    seg_mae = defaultdict(dict)
    for _, row in df.iterrows():
        seg_mae[int(row['segment_index'])][row['model_name']] = float(row['MAE'])

    # 提取segment编号
    segments = []
    for file_idx in ds.indexes:
        m = re.search(r'hour_(\d+)', file_idx)
        segments.append(int(m.group(1)) if m else -1)

    # 计算各模型平均MAE
    model_avg = defaultdict(list)
    for seg, data in seg_mae.items():
        for m, v in data.items():
            model_avg[m].append(v)
    model_means = {m: np.mean(v) for m, v in model_avg.items()}
    best_single_name = min(model_means, key=model_means.get)
    best_single_mae = model_means[best_single_name]

    # 计算选择器MAE
    det_names = list(seg_mae[list(seg_mae.keys())[0]].keys())
    selector_maes = []; optimal_maes = []
    pred_counts = np.zeros(8, dtype=np.int64)
    rank_of_best = []

    for idx, pred in enumerate(all_preds):
        pred_counts[pred] += 1
        seg = segments[idx]
        if seg < 0 or seg not in seg_mae or len(seg_mae[seg]) < 8:
            continue
        seg_data = seg_mae[seg]
        pred_name = det_names[pred] if pred < len(det_names) else det_names[0]
        selector_maes.append(seg_data.get(pred_name, 0))
        optimal_maes.append(min(seg_data.values()))

        ranked = sorted(seg_data.items(), key=lambda x: x[1])
        bs_mae = seg_data.get(best_single_name, 999)
        bs_rank = sum(1 for _, mae in ranked if mae < bs_mae) + 1
        rank_of_best.append(bs_rank)

    sel = np.mean(selector_maes)
    opt = np.mean(optimal_maes)
    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    vs_single = (sel - best_single_mae) / best_single_mae * 100
    vs_opt = (sel - opt) / opt * 100
    n_cls = int(np.sum(pred_counts > 0))

    return {
        'dataset': ds_name,
        'selector_mae': sel,
        'best_single_mae': best_single_mae,
        'best_single_name': best_single_name,
        'optimal_mae': opt,
        'vs_single': vs_single,
        'vs_opt': vs_opt,
        'accuracy': acc,
        'n_classes': n_cls,
        'top1': topk_hits[1] / total * 100,
        'top2': topk_hits[2] / total * 100,
        'top3': topk_hits[3] / total * 100,
        'pred_counts': pred_counts,
        'rank_of_best': rank_of_best,
        'total_samples': total,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weight', type=str, required=True, help='模型权重路径')
    args = parser.parse_args()

    print(f'Loading model: {args.weight}')
    model, bert, mlp_text, device = load_model(args.weight)

    all_results = {}
    print()
    print('=' * 100)
    print(f'{"Dataset":>8s} {"Selector":>8s} {"BestSingle":>10s} {"Optimal":>8s} {"vsSingle":>8s} {"vsOpt":>7s} {"Acc":>6s} {"Cls":>4s} {"Top3":>6s}')
    print('-' * 95)

    for ds_name in DATASETS:
        r = evaluate_dataset(model, bert, mlp_text, device, ds_name)
        all_results[ds_name] = r
        print(f'{ds_name:>8s} {r["selector_mae"]:8.4f} {r["best_single_mae"]:10.4f} '
              f'{r["optimal_mae"]:8.4f} {r["vs_single"]:+7.2f}% {r["vs_opt"]:+7.2f}% '
              f'{r["accuracy"]*100:5.1f}% {r["n_classes"]:4d} {r["top3"]:5.1f}%')

    # 选择分布
    print()
    print('=' * 100)
    print('SELECTION DISTRIBUTION')
    for ds_name in DATASETS:
        r = all_results[ds_name]
        preds = r['pred_counts']
        total = np.sum(preds)
        top3_idx = np.argsort(preds)[-3:][::-1]
        parts = [f'{MODEL_NAMES[i]}={preds[i]/total*100:.0f}%' for i in top3_idx if preds[i] > 0]
        print(f'  {ds_name}: {r["n_classes"]}/8 cls, Top-3: {", ".join(parts)}')

    # 最佳单一模型排名分布
    print()
    print('=' * 100)
    print('BEST SINGLE MODEL RANK DISTRIBUTION')
    for ds_name in DATASETS:
        r = all_results[ds_name]
        ranks = r['rank_of_best']
        total = len(ranks)
        print(f'  {ds_name} ({r["best_single_name"]}): ', end='')
        parts = []
        for rank in range(1, 9):
            cnt = sum(1 for x in ranks if x == rank)
            if cnt > 0:
                parts.append(f'R{rank}={cnt/total*100:.0f}%')
        print(', '.join(parts))

    # 汇总
    print()
    print('=' * 100)
    print('SUMMARY')
    avg_vs_opt = np.mean([r['vs_opt'] for r in all_results.values()])
    avg_vs_single = np.mean([r['vs_single'] for r in all_results.values()])
    better = sum(1 for r in all_results.values() if r['vs_single'] < 0)
    print(f'  Avg vs Oracle: +{avg_vs_opt:.2f}%')
    print(f'  Avg vs BestSingle: {avg_vs_single:+.2f}%')
    print(f'  Better than single: {better}/{len(DATASETS)} datasets')


if __name__ == '__main__':
    main()
