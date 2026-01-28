from .adaptivedataloader import AdaptiveDSSDataLoader
from cords.selectionstrategies.SL import GradMatchStrategy
import time, copy, torch
import os
import json
from datetime import datetime


class GradMatchDataLoader(AdaptiveDSSDataLoader):
    """
    Implements of GradMatchDataLoader that serves as the dataloader for the adaptive GradMatch subset selection strategy from the paper 
    :footcite:`pmlr-v139-killamsetty21a`.

    Parameters
    -----------
    train_loader: torch.utils.data.DataLoader class
        Dataloader of the training dataset
    val_loader: torch.utils.data.DataLoader class
        Dataloader of the validation dataset
    dss_args: dict
        Data subset selection arguments dictionary required for GradMatch subset selection strategy
    logger: class
        Logger for logging the information
    """
    def __init__(self, train_loader, val_loader, dss_args, logger, *args, **kwargs):
        
        """
         Constructor function
        """
        # Arguments assertion check
        assert "model" in dss_args.keys(), "'model' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "loss" in dss_args.keys(), "'loss' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        if dss_args.loss.reduction != "none":
            raise ValueError("Please set 'reduction' of loss function to 'none' for adaptive subset selection strategies")
        assert "eta" in dss_args.keys(), "'eta' is a compulsory argument. Include it as a key in dss_args"
        assert "num_classes" in dss_args.keys(), "'num_classes' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "linear_layer" in dss_args.keys(), "'linear_layer' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "selection_type" in dss_args.keys(), "'selection_type' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "valid" in dss_args.keys(), "'valid' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "v1" in dss_args.keys(), "'v1' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "lam" in dss_args.keys(), "'lam' is a compulsory argument for GradMatch. Include it as a key in dss_args"
        assert "eps" in dss_args.keys(), "'eps' is a compulsory argument for GradMatch. Include it as a key in dss_args"

        super(GradMatchDataLoader, self).__init__(train_loader, val_loader, dss_args,
                                                  logger, *args, **kwargs)
        self.strategy = GradMatchStrategy(train_loader, val_loader, copy.deepcopy(dss_args.model), dss_args.loss, dss_args.eta,
                                          dss_args.device, dss_args.num_classes, dss_args.linear_layer, dss_args.selection_type,
                                          logger, dss_args.valid, dss_args.v1, dss_args.lam, dss_args.eps)
        self.train_model = dss_args.model
        self.logger.debug('Grad-match dataloader initialized. ')

        # 添加结果保存配置
        self.results_dir = dss_args.get('results_dir', 'gradmatch_results')
        self.save_gradients = dss_args.get('save_gradients', False)  # 是否保存完整梯度（可能很大）
        self.device = dss_args.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.dss_args = dss_args

    def _resample_subset_indices(self):
        """
        Function that calls the GradMatch subset selection strategy to sample new subset indices and the corresponding subset weights.
        """
        start = time.time()
        self.logger.debug("Epoch: {0:d}, requires subset selection. ".format(self.cur_epoch))
        cached_state_dict = copy.deepcopy(self.train_model.state_dict())
        clone_dict = copy.deepcopy(self.train_model.state_dict())
        
        # 执行GradMatch算法  ! 这就是获取的序列，权重，加权梯度
        subset_indices, subset_weights, weighted_gradients = self.strategy.select(self.budget, clone_dict)
        
        self.train_model.load_state_dict(cached_state_dict)
        end = time.time()
        
        # 计算当前模型精确度
        accuracy = self._calculate_accuracy()
        
        # 计算“最后一轮选择周期”的 epoch
        num_epochs = getattr(self.dss_args, 'num_epochs', None)
        last_sel_epoch = None
        if num_epochs is not None and self.select_every is not None and self.select_every > 0:
            last_sel_epoch = (num_epochs // self.select_every) * self.select_every
            if last_sel_epoch < 2:
                last_sel_epoch = 2
        # 仅最后一轮保存
        is_last_round = (last_sel_epoch is not None and self.cur_epoch == last_sel_epoch)

        # 汇总结果（轻量）
        gradmatch_results = {
            'epoch': self.cur_epoch,
            'timestamp': datetime.now().isoformat(),
            'execution_time': end - start,
            'selected_indices': subset_indices,
            'weights': subset_weights.tolist() if hasattr(subset_weights, 'tolist') else list(subset_weights),
            'weighted_gradients_norm': torch.norm(weighted_gradients).item(),
            'weighted_gradients_shape': list(weighted_gradients.shape),
            'accuracy': accuracy,
            'budget': self.budget,
            'selection_type': getattr(self.strategy, 'selection_type', 'unknown')
        }
        
        # 可选保存加权梯度（可能很大）——仅最后一轮保存
        if self.save_gradients and is_last_round:
            gradmatch_results['weighted_gradients'] = weighted_gradients.tolist()

        # 完整参数梯度 memmap ——仅最后一轮写盘并记录元数据
        if is_last_round:
            full_dtype_raw = getattr(self.dss_args, 'full_grad_dtype', 'float16')
            def _coerce_dtype(dt):
                try:
                    import numpy as np, torch
                    if isinstance(dt, str):
                        s = dt.strip().lower()
                        if s in ('float16', 'fp16', 'half'):
                            return 'float16'
                        if s in ('float32', 'fp32', 'single'):
                            return 'float32'
                    if dt in (np.float16, torch.float16):
                        return 'float16'
                    if dt in (np.float32, torch.float32):
                        return 'float32'
                except Exception:
                    pass
                if hasattr(self, 'logger'):
                    self.logger.warning(f'Invalid full_grad_dtype={type(dt).__name__}, fallback to float16')
                return 'float16'

            full_dtype = _coerce_dtype(full_dtype_raw)

            param_grads_meta = self.strategy.write_full_param_grads_memmap(
                subset_indices,
                subset_weights,
                out_dir=self.results_dir,
                dtype=full_dtype,
            )

            gradmatch_results['param_grads_storage'] = {
                'format': 'npy_memmap',
                'dtype': full_dtype,
                'files': param_grads_meta['files'],
                'param_shapes': param_grads_meta['param_shapes'],
                'param_numel': param_grads_meta['param_numel'],
                'row_indices': param_grads_meta['row_indices'],
                'sample_weights': param_grads_meta['sample_weights'],
                'num_samples': param_grads_meta['num_samples'],
            }
        else:
            # 非最后一轮不写完整梯度文件，也不记录该字段
            self.logger.debug(f"Skipping full param gradients write at epoch {self.cur_epoch} (only-save-last-round).")

        # 仅最后一轮落盘保存
        if is_last_round:
            self._save_gradmatch_results(gradmatch_results)
        else:
            self.logger.debug(f"Skipping JSON save at epoch {self.cur_epoch} (only-save-last-round).")
        
        # 记录日志
        self.logger.info("Epoch: {0:d}, GradMatch subset selection finished, takes {1:.4f}s. ".format(self.cur_epoch, (end - start)))
        self.logger.info("Selected {0:d} indices, accuracy: {1:.4f}, weighted_gradients_norm: {2:.6f}".format(
            len(subset_indices), accuracy, torch.norm(weighted_gradients).item()))
        
        # 存储为实例变量以便后续使用
        self.last_gradmatch_results = gradmatch_results
        self.weighted_gradients = weighted_gradients
        
        return subset_indices, subset_weights
    
    def _calculate_accuracy(self):
        """
        计算当前模型在验证集上的精确度
        """
        self.train_model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in self.val_loader:  # 修复：使用 self.val_loader 而不是 self.valloader
                if len(batch) == 2:
                    inputs, targets = batch
                else:
                    inputs, targets = batch[0], batch[1]
                
                if hasattr(inputs, 'to'):
                    inputs = inputs.to(self.device)
                if hasattr(targets, 'to'):
                    targets = targets.to(self.device)
                
                outputs = self.train_model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
        
        self.train_model.train()
        return correct / total if total > 0 else 0.0
    
    def _save_gradmatch_results(self, results):
        """
        保存GradMatch执行结果到文件
        """
        # 保护：仅最后一轮保存
        num_epochs = getattr(self.dss_args, 'num_epochs', None)
        if num_epochs is not None and self.select_every is not None and self.select_every > 0:
            last_sel_epoch = (num_epochs // self.select_every) * self.select_every
            if last_sel_epoch < 2:
                last_sel_epoch = 2
            if self.cur_epoch != last_sel_epoch:
                self.logger.debug(f"Skip saving at epoch {self.cur_epoch}, last selection epoch is {last_sel_epoch}.")
                return

        # 创建结果目录
        results_dir = getattr(self, 'results_dir', 'gradmatch_results')
        os.makedirs(results_dir, exist_ok=True)
        
        # 保存到JSON文件
        filename = f"gradmatch_epoch_{self.cur_epoch}.json"
        filepath = os.path.join(results_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        # 同时追加到总结果文件
        summary_file = os.path.join(results_dir, 'gradmatch_summary.jsonl')
        with open(summary_file, 'a', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False)
            f.write('\n')
        
        self.logger.debug(f"GradMatch results saved to {filepath}")