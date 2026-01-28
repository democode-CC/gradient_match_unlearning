#!/usr/bin/env python3
"""
CORDS 监督学习训练脚本 - 增强版（支持梯度记录）
使用方法: python main_run_supervised_training.py --config_file configs/SL/config_gradmatchpb_cifar10_fixed.py
"""

import argparse
import os
import sys
import torch
import numpy as np
import json
from collections import defaultdict
from datetime import datetime
from train_sl import TrainClassifier
from cords.utils.config_utils import load_config_data



def get_available_device():
    """自动检测可用的设备"""
    if torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"

class GradientRecordingTrainer(TrainClassifier):
    """
    扩展的训练器类，支持记录每个参数在对应索引数据下的梯度更新
    采用JSON格式记录，与gradmatch_epoch_2.json格式保持一致
    """
    
    def __init__(self, config):
        super().__init__(config)
        # 初始化梯度记录相关的数据结构
        self.gradient_records = []  # 存储每个epoch的梯度记录
        self.parameter_names = []  # 存储参数名称
        self.enable_gradient_recording = True  # 是否启用梯度记录
        self.gradient_recording_frequency = 1  # 梯度记录频率
        
    def record_gradients(self, model, epoch, batch_idx, data_indices, accuracy=None, budget=None):
        """
        记录当前批次的完整梯度信息，采用JSON格式
        
        Args:
            model: 神经网络模型
            epoch: 当前epoch
            batch_idx: 当前batch索引
            data_indices: 当前batch使用的数据索引
            accuracy: 当前模型精确度
            budget: 数据选择预算
        """
        if not self.enable_gradient_recording:
            return
            
        # 如果是第一次记录，初始化参数名称列表
        if not self.parameter_names:
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.parameter_names.append(name)
        
        # 记录每个参数的完整梯度信息
        parameter_gradients = {}
        all_gradients = []
        gradient_norms = []
        gradient_shapes = []
        
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                grad_numpy = param.grad.detach().cpu().numpy().copy()
                
                # 保存每个参数的完整梯度
                parameter_gradients[name] = {
                    "gradient": grad_numpy.tolist(),  # 完整梯度数据
                    "shape": list(grad_numpy.shape),
                    "norm": float(np.linalg.norm(grad_numpy)),
                    "mean": float(np.mean(grad_numpy)),
                    "std": float(np.std(grad_numpy)),
                    "min": float(np.min(grad_numpy)),
                    "max": float(np.max(grad_numpy))
                }
                
                # 用于计算全局统计信息
                all_gradients.extend(grad_numpy.flatten())
                gradient_norms.append(np.linalg.norm(grad_numpy))
                gradient_shapes.append(list(grad_numpy.shape))
        
        # 计算加权梯度（完整的梯度向量）
        weighted_gradients = np.array(all_gradients)
        
        # 创建完整的梯度记录
        gradient_record = {
            "epoch": epoch,
            "batch_idx": batch_idx,
            "timestamp": datetime.now().isoformat(),
            "execution_time": 0.0,  # 这里可以记录实际的执行时间
            "selected_indices": data_indices.cpu().numpy().tolist() if torch.is_tensor(data_indices) else list(data_indices),
            "weights": [1.0] * len(data_indices),  # 默认权重为1
            
            # 完整的梯度信息 - 这是关键部分！
            "weighted_gradients": weighted_gradients.tolist(),  # 完整的梯度向量
            "weighted_gradients_norm": float(np.linalg.norm(weighted_gradients)),
            "weighted_gradients_shape": [len(weighted_gradients)],
            
            # 每个参数的详细梯度信息
            "parameter_gradients": parameter_gradients,
            
            # 其他信息
            "accuracy": accuracy if accuracy is not None else 0.0,
            "budget": budget if budget is not None else len(data_indices),
            "selection_type": getattr(self.cfg.dss_args, 'selection_type', 'PerClass'),
            
            # 全局梯度统计信息
            "gradient_statistics": {
                "parameter_count": len(self.parameter_names),
                "parameter_names": self.parameter_names,
                "gradient_norms": gradient_norms,
                "gradient_shapes": gradient_shapes,
                "total_gradient_norm": float(np.linalg.norm(weighted_gradients)),
                "mean_gradient": float(np.mean(weighted_gradients)),
                "std_gradient": float(np.std(weighted_gradients)),
                "min_gradient": float(np.min(weighted_gradients)),
                "max_gradient": float(np.max(weighted_gradients))
            }
        }
        
        self.gradient_records.append(gradient_record)
    
    def save_gradient_records(self, results_dir):
        """
        保存梯度记录到JSON文件，格式与gradmatch结果保持一致
        
        Args:
            results_dir: 结果保存目录
        """
        if not self.gradient_records:
            print("警告: 没有梯度记录可保存")
            return
            
        # 创建保存目录
        gradient_results_dir = os.path.join(results_dir, 'gradient_results')
        os.makedirs(gradient_results_dir, exist_ok=True)
        
        # 保存每个epoch的详细记录
        for record in self.gradient_records:
            epoch = record['epoch']
            batch_idx = record.get('batch_idx', 0)
            filename = f"gradient_epoch_{epoch}_batch_{batch_idx}.json"
            filepath = os.path.join(gradient_results_dir, filename)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(record, f, indent=2, ensure_ascii=False)
        
        # 保存总结文件（JSONL格式）
        summary_file = os.path.join(gradient_results_dir, 'gradient_summary.jsonl')
        with open(summary_file, 'w', encoding='utf-8') as f:
            for record in self.gradient_records:
                # 创建不包含完整梯度数据的摘要记录（减少文件大小）
                summary_record = {k: v for k, v in record.items() 
                                if k not in ['parameter_gradients', 'weighted_gradients']}
                json.dump(summary_record, f, ensure_ascii=False)
                f.write('\n')
        
        # 保存配置信息
        config_info = {
            'dataset': self.cfg.dataset.name,
            'model_architecture': self.cfg.model.architecture,
            'selection_strategy': self.cfg.dss_args.type,
            'num_epochs': self.cfg.train_args.num_epochs,
            'batch_size': self.cfg.dataloader.batch_size,
            'learning_rate': self.cfg.optimizer.lr,
            'device': self.cfg.train_args.device,
            'total_records': len(self.gradient_records),
            'parameter_count': len(self.parameter_names) if self.parameter_names else 0,
            'recording_frequency': self.gradient_recording_frequency,
            'full_gradients_saved': True,
            'gradient_file_format': 'JSON with complete parameter gradients'
        }
        
        config_file = os.path.join(gradient_results_dir, 'gradient_config.json')
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config_info, f, indent=2, ensure_ascii=False)
        
        print(f"梯度记录已保存到: {gradient_results_dir}")
        print(f"- 详细记录文件: gradient_epoch_*_batch_*.json ({len(self.gradient_records)} 个文件)")
        print(f"- 摘要文件: gradient_summary.jsonl")
        print(f"- 配置文件: gradient_config.json")
        
        # 计算并显示文件大小信息
        total_size = 0
        for record in self.gradient_records:
            epoch = record['epoch']
            batch_idx = record.get('batch_idx', 0)
            filename = f"gradient_epoch_{epoch}_batch_{batch_idx}.json"
            filepath = os.path.join(gradient_results_dir, filename)
            if os.path.exists(filepath):
                total_size += os.path.getsize(filepath)
        
        if total_size > 1024 * 1024:  # > 1MB
            print(f"- 总文件大小: {total_size / (1024 * 1024):.2f} MB")
        else:
            print(f"- 总文件大小: {total_size / 1024:.2f} KB")
    
    def analyze_gradient_statistics(self):
        """
        分析梯度统计信息
        """
        if not self.gradient_records:
            print("没有梯度记录可分析")
            return
        
        print("\n=== 梯度统计分析 ===")
        
        # 统计每个epoch的梯度信息
        epochs = [record['epoch'] for record in self.gradient_records]
        gradient_norms = [record['weighted_gradients_norm'] for record in self.gradient_records]
        accuracies = [record['accuracy'] for record in self.gradient_records]
        
        print(f"记录的epoch数量: {len(epochs)}")
        print(f"梯度范数统计:")
        print(f"  均值: {np.mean(gradient_norms):.6f}")
        print(f"  标准差: {np.std(gradient_norms):.6f}")
        print(f"  最小值: {np.min(gradient_norms):.6f}")
        print(f"  最大值: {np.max(gradient_norms):.6f}")
        
        if any(acc > 0 for acc in accuracies):
            print(f"精确度统计:")
            print(f"  均值: {np.mean(accuracies):.4f}")
            print(f"  最小值: {np.min(accuracies):.4f}")
            print(f"  最大值: {np.max(accuracies):.4f}")
        
        print("==================\n")
    
    def train(self, **kwargs):
        """
        重写训练方法，添加梯度记录功能
        """
        print("启动带梯度记录的训练...")
        
        # 调用父类的训练方法
        result = super().train(**kwargs)
        
        # 仅保留最后一轮（最大 epoch）的记录
        if self.gradient_records:
            max_epoch = max(r.get('epoch', -1) for r in self.gradient_records)
            self.gradient_records = [r for r in self.gradient_records if r.get('epoch', -1) == max_epoch]
        
        # 在训练完成后保存梯度记录
        self.save_gradient_records(self.cfg.train_args.results_dir)
        self.analyze_gradient_statistics()
        
        return result

def main():
    """主函数"""
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description='CORDS 监督学习训练脚本 - 增强版（支持梯度记录）')
    parser.add_argument('--config_file', 
                       type=str, 
                       default='/Users/zhangchenhan/Github_Repo_Local/sijing_unlearning/configs/SL/config_gradmatchpb_cifar10_fixed.py',
                       help='配置文件路径 (默认: configs/SL/config_gradmatchpb_cifar10_fixed.py)')
    parser.add_argument('--device', 
                       type=str, 
                       default=None,
                       help='训练设备 (cuda/cpu，如果不指定则自动检测)')
    parser.add_argument('--num_epochs', 
                       type=int, 
                       default=None,
                       help='训练轮数 (如果不指定则使用配置文件中的设置)')
    parser.add_argument('--batch_size', 
                       type=int, 
                       default=None,
                       help='批次大小 (如果不指定则使用配置文件中的设置)')
    parser.add_argument('--lr', 
                       type=float, 
                       default=None,
                       help='学习率 (如果不指定则使用配置文件中的设置)')
    parser.add_argument('--results_dir', 
                       type=str,            
                       default=None,
                       help='结果保存目录 (如果不指定则使用配置文件中的设置)')
    parser.add_argument('--enable_gradient_recording', 
                       action='store_true',
                       default=True,
                       help='是否启用梯度记录功能 (默认: True)')
    parser.add_argument('--gradient_recording_frequency', 
                       type=int, 
                       default=1,
                       help='梯度记录频率，每多少个epoch记录一次 (默认: 1，即每个epoch都记录)')
    parser.add_argument('--save_full_gradients',
                       action='store_true',
                       default=True,
                       help='是否保存完整的梯度数据 (默认: False，因为数据量可能很大)')
    
    args = parser.parse_args()
    
    # 检查配置文件是否存在
    if not os.path.exists(args.config_file):
        print(f"错误: 配置文件 '{args.config_file}' 不存在!")
        print("可用的配置文件示例:")
        print("  - configs/SL/config_gradmatchpb_cifar10_fixed.py (推荐，已修复索引问题)")
        print("  - configs/SL/config_gradmatchpb_cifar10.py")
        print("  - configs/SL/config_full_cifar10.py")
        print("  - configs/SL/config_random_mnist.py")
        print("  - configs/SL/config_craigpb_cifar10.py")
        sys.exit(1)
    
    try:
        # 加载配置文件
        print(f"正在加载配置文件: {args.config_file}")
        config = load_config_data(args.config_file)
        
        # 自动检测或设置设备
        if args.device is not None:
            # 用户指定了设备，检查是否可用
            if args.device == "cuda" and not torch.cuda.is_available():
                print("警告: 指定了CUDA设备但CUDA不可用，自动切换到CPU")
                config.train_args.device = "cpu"
            else:
                config.train_args.device = args.device
        else:
            # 自动检测设备
            available_device = get_available_device()
            if config.train_args.device == "cuda" and not torch.cuda.is_available():
                print("警告: 配置文件中指定了CUDA设备但CUDA不可用，自动切换到CPU")
                config.train_args.device = "cpu"
            elif hasattr(config.train_args, 'device') and config.train_args.device not in ["cuda", "cpu"]:
                print(f"警告: 配置文件中的设备设置 '{config.train_args.device}' 无效，使用自动检测的设备")
                config.train_args.device = available_device
            elif not hasattr(config.train_args, 'device'):
                config.train_args.device = available_device
        
        print(f"使用设备: {config.train_args.device}")
        if config.train_args.device == "cpu":
            print("提示: 使用CPU训练可能会比较慢，如需使用GPU请安装支持CUDA的PyTorch版本")
            
        # 根据命令行参数覆盖其他配置
        if args.num_epochs is not None:
            config.train_args.num_epochs = args.num_epochs
            print(f"训练轮数设置为: {args.num_epochs}")
            
        if args.batch_size is not None:
            config.dataloader.batch_size = args.batch_size
            print(f"批次大小设置为: {args.batch_size}")
            
        if args.lr is not None:
            config.optimizer.lr = args.lr
            print(f"学习率设置为: {args.lr}")
            
        if args.results_dir is not None:
            config.train_args.results_dir = args.results_dir
            config.ckpt.dir = args.results_dir
            print(f"结果保存目录设置为: {args.results_dir}")
        
        # 检查并显示选择策略信息
        selection_type = getattr(config.dss_args, 'selection_type', 'Unknown')
        if selection_type == 'PerBatch':
            print("警告: 当前配置使用PerBatch选择模式，可能存在索引越界问题")
            print("建议使用PerClass模式或使用修复后的配置文件")
        
        # 打印配置信息
        print("\n=== 训练配置信息 ===")
        print(f"数据集: {config.dataset.name}")
        print(f"模型架构: {config.model.architecture}")
        print(f"数据选择策略: {config.dss_args.type}")
        print(f"选择模式: {selection_type}")
        print(f"选择比例: {config.dss_args.fraction}")
        print(f"训练轮数: {config.train_args.num_epochs}")
        print(f"批次大小: {config.dataloader.batch_size}")
        print(f"学习率: {config.optimizer.lr}")
        print(f"设备: {config.train_args.device}")
        print(f"结果保存目录: {config.train_args.results_dir}")
        print(f"梯度记录功能: {'启用' if args.enable_gradient_recording else '禁用'}")
        if args.enable_gradient_recording:
            print(f"梯度记录频率: 每 {args.gradient_recording_frequency} 个epoch记录一次")
            print(f"保存完整梯度: {'是' if args.save_full_gradients else '否'}")
        print("==================\n")
        
        # 创建增强的训练器实例
        if args.enable_gradient_recording:
            trainer = GradientRecordingTrainer(config)
            trainer.enable_gradient_recording = True
            trainer.gradient_recording_frequency = args.gradient_recording_frequency
            trainer.save_full_gradients = args.save_full_gradients
            print("使用增强版训练器（支持JSON格式梯度记录）")
        else:
            trainer = TrainClassifier(config)
            print("使用标准训练器")
        
        # 开始训练
        print("开始训练...")
        trn_acc, val_acc, tst_acc, best_acc, timing = trainer.train()
        
        # 打印训练结果
        print("\n=== 训练完成 ===")
        if tst_acc:
            print(f"最终测试准确率: {tst_acc[-1]:.4f}")
        if best_acc:
            print(f"最佳测试准确率: {best_acc[-1]:.4f}")
        if timing is not None and len(timing) > 0:
            print(f"总训练时间: {timing[-1]:.2f} 秒")
        
        # 如果启用了梯度记录，打印额外信息
        if args.enable_gradient_recording and isinstance(trainer, GradientRecordingTrainer):
            print(f"梯度记录数量: {len(trainer.gradient_records)}")
            gradient_results_dir = os.path.join(config.train_args.results_dir, 'gradient_results')
            print(f"梯度记录保存目录: {gradient_results_dir}")
        
        print("================\n")
        
        return trn_acc, val_acc, tst_acc, best_acc, timing
        
    except Exception as e:
        print(f"训练过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()