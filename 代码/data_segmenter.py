import numpy as np
import pandas as pd
import os

def load_traffic_data(data_dir, dataset_name):
    """加载交通流量数据"""
    data_path = os.path.join(data_dir, dataset_name, f"{dataset_name}_data.csv")
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    else:
        # 尝试加载npz文件
        npz_path = os.path.join(data_dir, dataset_name, f"{dataset_name}.npz")
        if os.path.exists(npz_path):
            data = np.load(npz_path)
            traffic_data = data['data']
            # 处理不同形状的数据
            if len(traffic_data.shape) == 3:
                # 对于形状为 (时间步, 节点, 特征) 的数据，只取第一个特征
                traffic_data = traffic_data[:, :, 0]
            return pd.DataFrame(traffic_data)
        else:
            raise FileNotFoundError(f"数据文件不存在: {data_path}")

def segment_dataset(data_dir, dataset_name):
    """分割数据集为每小时的CSV文件"""
    print(f"处理数据集: {dataset_name}")
    
    # 加载数据
    data = load_traffic_data(data_dir, dataset_name)
    
    # 计算总时间步数和总小时数
    total_steps = len(data)
    total_hours = total_steps // 12
    
    print(f"总时间步数: {total_steps}")
    print(f"总小时数: {total_hours}")
    
    # 创建输出目录
    output_root = os.path.join(data_dir, dataset_name, "segments")
    os.makedirs(output_root, exist_ok=True)
    
    # 每100个小时一个文件夹
    for folder_idx in range(0, total_hours, 100):
        # 创建文件夹
        folder_name = f"folder_{folder_idx:03d}_{folder_idx+99:03d}"
        folder_path = os.path.join(output_root, folder_name)
        os.makedirs(folder_path, exist_ok=True)
        
        # 处理当前文件夹内的小时数据
        end_hour = min(folder_idx + 100, total_hours)
        for hour_idx in range(folder_idx, end_hour):
            # 计算时间步索引
            start_idx = hour_idx * 12
            end_idx = start_idx + 12
            
            # 提取小时数据
            hour_data = data.iloc[start_idx:end_idx]
            
            # 生成文件名
            file_name = f"{dataset_name}_hour_{hour_idx:05d}.csv"
            file_path = os.path.join(folder_path, file_name)
            
            # 保存为CSV
            hour_data.to_csv(file_path, index=False)
            
        print(f"已处理文件夹: {folder_name}, 包含小时数: {end_hour - folder_idx}")
    
    print(f"数据集 {dataset_name} 分割完成！")

if __name__ == "__main__":
    data_dir = "data/JTdata/data"
    datasets = ["PEMS03", "PEMS04", "PEMS07", "PEMS08"]
    
    for dataset in datasets:
        try:
            segment_dataset(data_dir, dataset)
        except Exception as e:
            print(f"处理数据集 {dataset} 时出错: {e}")
