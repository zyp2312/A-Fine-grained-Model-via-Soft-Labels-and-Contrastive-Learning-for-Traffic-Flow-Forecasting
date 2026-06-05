"""
KDSelector 训练脚本
数据: pems_512_pca_v2 (时间顺序划分, train/val/test 独立)
模型: ResNetBaseline (536维特征 + 文本嵌入 + 数据集嵌入)
"""
import sys, os, argparse, json, torch, numpy as np, random
import faiss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.model.resnet import ResNetBaseline
from utils.timeseries_dataset import TimeseriesDataset
from utils.train_deep_model_utils import ModelExecutioner
from InfoBatch.infobatch import InfoBatch


def init_hash_buckets(dataset, nbits=14):
    """LSH哈希桶初始化，用于InfoBatch多样性剪枝"""
    features = np.array([d[0] for d in dataset], dtype=np.float32).reshape(len(dataset), -1)
    index_lsh = faiss.IndexLSH(features.shape[1], nbits)
    index_lsh.train(features)
    codes = np.zeros((len(dataset), (nbits + 7) // 8), dtype=np.uint8)
    index_lsh.sa_encode(features, codes)
    return [c.tobytes() for c in codes]


def main():
    parser = argparse.ArgumentParser(description='KDSelector Training')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--lambda_div', type=float, default=0.1, help='多样性损失权重')
    parser.add_argument('--tau_rank', type=float, default=0.5, help='Rank软标签温度')
    parser.add_argument('--alpha', type=float, default=0.3, help='软标签权重')
    parser.add_argument('--lambda_CL', type=float, default=0.3, help='对比学习权重')
    parser.add_argument('--temperature', type=float, default=0.22, help='软标签温度缩放')
    parser.add_argument('--prune', type=float, default=0.8, help='InfoBatch剪枝比例')
    parser.add_argument('--nbits', type=int, default=14)
    parser.add_argument('--nbins', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data_path = 'data/pems_512_pca_v2'
    datasets = ['PEMS03', 'PEMS04', 'PEMS07', 'PEMS08']

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # ========== 1. 加载数据 ==========
    print('=' * 60)
    print('Step 1: Loading time-split data...')
    train_files = [f'{d}/{d}_train.out.csv' for d in datasets]
    val_files   = [f'{d}/{d}_val.out.csv'   for d in datasets]

    train_ds = TimeseriesDataset(data_path, fnames=train_files)
    train_ds.hash_codes = init_hash_buckets(train_ds, args.nbits)
    train_data = InfoBatch(train_ds, args.epochs, args.prune, 0.875,
                           nbits=args.nbits, nbins=args.nbins,
                           hash_codes=train_ds.hash_codes)

    val_ds = TimeseriesDataset(data_path, fnames=val_files)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    print(f'  Train: {len(train_ds)} samples, Val: {len(val_ds)} samples')

    # ========== 2. 创建模型 ==========
    print('Step 2: Building model...')
    with open('models/configuration/resnet_536.json') as f:
        cfg = json.load(f)
    cfg['text_embed_dim'] = 536
    cfg['dataset_embed_dim'] = 32

    model = ResNetBaseline(**cfg).to(device)
    class_weights = train_ds.get_weights_subset(device)

    # ========== 3. 训练 ==========
    print('Step 3: Training...')
    executor = ModelExecutioner(
        model=model, output_dim=536, model_name='KDSelector',
        batch_size=args.batch, device=device,
        criterion=torch.nn.CrossEntropyLoss(weight=class_weights, reduction='none').to(device),
        runs_dir='results/runs/', weights_dir='results/weights/',
        learning_rate=args.lr, lambda_CL=args.lambda_CL, alpha=args.alpha,
        temperature=args.temperature, LLM_mode='eval',
        use_scheduler=True, d_model=128, n_warmup_steps=3000,
        scheduler_type='cosine', cl_shared=True,
        lambda_div=args.lambda_div, tau_rank=args.tau_rank,
    )

    executor.torch_devices_info()
    model, results, model_path, timestamp, prune_time = executor.train(
        n_epochs=args.epochs, train_data=train_data,
        validation_loader=val_loader, verbose=True,
    )

    print(f'\nTraining complete!')
    print(f'Best model: {model_path}')
    print(f'Final val_acc: {results["val_acc"]:.4f}')


if __name__ == '__main__':
    main()
