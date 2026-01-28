### ！！！主要算法

import math
import time
import torch
import numpy as np
from .dataselectionstrategy import DataSelectionStrategy
from ..helpers import OrthogonalMP_REG_Parallel, OrthogonalMP_REG, OrthogonalMP_REG_Parallel_V1
from torch.utils.data import Subset, DataLoader


class GradMatchStrategy(DataSelectionStrategy):
    """
    Implementation of GradMatch Strategy from the paper :footcite:`pmlr-v139-killamsetty21a` for supervised learning frameworks.

    GradMatch strategy tries to solve the optimization problem given below:

    .. math::
        \\min_{\\mathbf{w}, S: |S| \\leq k} \\Vert \\sum_{i \\in S} w_i \\nabla_{\\theta}L_T^i(\\theta) -  \\nabla_{\\theta}L(\\theta)\\Vert

    In the above equation, :math:`\\mathbf{w}` denotes the weight vector that contains the weights for each data instance, :math:`\mathcal{U}` training set where :math:`(x^i, y^i)` denotes the :math:`i^{th}` training data point and label respectively,
    :math:`L_T` denotes the training loss, :math:`L` denotes either training loss or validation loss depending on the parameter valid,
    :math:`S` denotes the data subset selected at each round, and :math:`k` is the budget for the subset.

    The above optimization problem is solved using the Orthogonal Matching Pursuit(OMP) algorithm.

    Parameters
	----------
    trainloader: class
        Loading the training data using pytorch DataLoader
    valloader: class
        Loading the validation data using pytorch DataLoader
    model: class
        Model architecture used for training
    loss: class
        PyTorch loss function for training
    eta: float
        Learning rate. Step size for the one step gradient update
    device: str
        The device being utilized - cpu | cuda
    num_classes: int
        The number of target classes in the dataset
    linear_layer: bool
        Apply linear transformation to the data
    selection_type: str
        Type of selection -
        - 'PerClass': PerClass method is where OMP algorithm is applied on each class data points seperately.
        - 'PerBatch': PerBatch method is where OMP algorithm is applied on each minibatch data points.
        - 'PerClassPerGradient': PerClassPerGradient method is same as PerClass but we use the gradient corresponding to classification layer of that class only.
    logger : class
        - logger object for logging the information
    valid : bool
        If valid==True, we use validation dataset gradient sum in OMP otherwise we use training dataset (default: False)
    v1 : bool
        If v1==True, we use newer version of OMP solver that is more accurate
    lam : float
        Regularization constant of OMP solver
    eps : float
        Epsilon parameter to which the above optimization problem is solved using OMP algorithm
    """

    def __init__(self, trainloader, valloader, model, loss,
                 eta, device, num_classes, linear_layer,
                 selection_type, logger, valid=False, v1=True, lam=0, eps=1e-4):
        """
        Constructor method
        """
        super().__init__(trainloader, valloader, model, num_classes, linear_layer, loss, device, logger)
        self.eta = eta  # step size for the one step gradient update
        self.device = device
        self.init_out = list()
        self.init_l1 = list()
        self.selection_type = selection_type
        self.valid = valid
        self.lam = lam
        self.eps = eps
        self.v1 = v1

    ## 具体算法
    def ompwrapper(self, X, Y, bud):
        if self.device == "cpu":
            reg = OrthogonalMP_REG(X.numpy(), Y.numpy(), nnz=bud, positive=True, lam=0)
            ind = np.nonzero(reg)[0]
        else:
            if self.v1:
                reg = OrthogonalMP_REG_Parallel_V1(X, Y, nnz=bud,
                                                 positive=True, lam=self.lam,
                                                 tol=self.eps, device=self.device)
            else:
                reg = OrthogonalMP_REG_Parallel(X, Y, nnz=bud,
                                                positive=True, lam=self.lam,
                                                tol=self.eps, device=self.device)
            ind = torch.nonzero(reg).view(-1)
        return ind.tolist(), reg[ind].tolist()

    def select(self, budget, model_params):
        """
        Apply OMP Algorithm for data selection

        Parameters
        ----------
        budget: int
            The number of data points to be selected
        model_params: OrderedDict
            Python dictionary object containing models parameters

        Returns
        ----------
        idxs: list
            List containing indices of the best datapoints,
        gammas: weights tensors
            Tensor containing weights of each instance
        weighted_gradients: tensor
            Weighted gradients of the selected subset
        """
        omp_start_time = time.time()
        self.update_model(model_params)

        # Store all gradients and selected indices for weighted gradient calculation
        all_gradients = None


        if self.selection_type == 'PerClass':
            self.get_labels(valid=self.valid)
            idxs = []
            gammas = []
            
            # First compute all gradients to get the full gradient matrix
            self.compute_gradients(self.valid, perBatch=False, perClass=False)
            all_gradients = self.grads_per_elem
            
            for i in range(self.num_classes):
                trn_subset_idx = torch.where(self.trn_lbls == i)[0].tolist()
                trn_data_sub = Subset(self.trainloader.dataset, trn_subset_idx)
                self.pctrainloader = DataLoader(trn_data_sub, batch_size=self.trainloader.batch_size,
                                                shuffle=False, pin_memory=True, collate_fn=self.trainloader.collate_fn)
                if self.valid:
                    val_subset_idx = torch.where(self.val_lbls == i)[0].tolist()
                    val_data_sub = Subset(self.valloader.dataset, val_subset_idx)
                    self.pcvalloader = DataLoader(val_data_sub, batch_size=self.trainloader.batch_size,
                                                  shuffle=False, pin_memory=True, collate_fn=self.trainloader.collate_fn)

                self.compute_gradients(self.valid, perBatch=False, perClass=True)
                trn_gradients = self.grads_per_elem
                if self.valid:
                    sum_val_grad = torch.sum(self.val_grads_per_elem, dim=0)
                else:
                    sum_val_grad = torch.sum(trn_gradients, dim=0)
                idxs_temp, gammas_temp = self.ompwrapper(torch.transpose(trn_gradients, 0, 1),
                                                         sum_val_grad,
                                                         math.ceil(budget * len(trn_subset_idx) / self.N_trn))
                
                # Map local indices back to global indices
                global_idxs = list(np.array(trn_subset_idx)[idxs_temp])
                idxs.extend(global_idxs)
                gammas.extend(gammas_temp)

        elif self.selection_type == 'PerBatch':
            self.compute_gradients(self.valid, perBatch=True, perClass=False)
            idxs = []
            gammas = []
            all_gradients = self.grads_per_elem
            trn_gradients = self.grads_per_elem
            if self.valid:
                sum_val_grad = torch.sum(self.val_grads_per_elem, dim=0)
            else:
                sum_val_grad = torch.sum(trn_gradients, dim=0)
            idxs_temp, gammas_temp = self.ompwrapper(torch.transpose(trn_gradients, 0, 1),
                                                     sum_val_grad, math.ceil(budget / self.trainloader.batch_size))
            batch_wise_indices = list(self.trainloader.batch_sampler)
            for i in range(len(idxs_temp)):
                tmp = batch_wise_indices[idxs_temp[i]]
                idxs.extend(tmp)
                gammas.extend(list(gammas_temp[i] * np.ones(len(tmp))))

        elif self.selection_type == 'PerClassPerGradient':
            self.get_labels(valid=self.valid)
            idxs = []
            gammas = []
            
            # First compute all gradients to get the full gradient matrix
            self.compute_gradients(self.valid, perBatch=False, perClass=False)
            all_gradients = self.grads_per_elem
            
            embDim = self.model.get_embedding_dim()
            for i in range(self.num_classes):
                trn_subset_idx = torch.where(self.trn_lbls == i)[0].tolist()
                trn_data_sub = Subset(self.trainloader.dataset, trn_subset_idx)
                self.pctrainloader = DataLoader(trn_data_sub, batch_size=self.trainloader.batch_size,
                                                shuffle=False, pin_memory=True, collate_fn=self.trainloader.collate_fn)
                if self.valid:
                    val_subset_idx = torch.where(self.val_lbls == i)[0].tolist()
                    val_data_sub = Subset(self.valloader.dataset, val_subset_idx)
                    self.pcvalloader = DataLoader(val_data_sub, batch_size=self.trainloader.batch_size,
                                                  shuffle=False, pin_memory=True, collate_fn=self.trainloader.collate_fn)
                self.compute_gradients(self.valid, perBatch=False, perClass=True)
                trn_gradients = self.grads_per_elem
                tmp_gradients = trn_gradients[:, i].view(-1, 1)
                tmp1_gradients = trn_gradients[:,
                                 self.num_classes + (embDim * i): self.num_classes + (embDim * (i + 1))]
                trn_gradients = torch.cat((tmp_gradients, tmp1_gradients), dim=1)

                if self.valid:
                    val_gradients = self.val_grads_per_elem
                    tmp_gradients = val_gradients[:, i].view(-1, 1)
                    tmp1_gradients = val_gradients[:,
                                     self.num_classes + (embDim * i): self.num_classes + (embDim * (i + 1))]
                    val_gradients = torch.cat((tmp_gradients, tmp1_gradients), dim=1)
                    sum_val_grad = torch.sum(val_gradients, dim=0)
                else:
                    sum_val_grad = torch.sum(trn_gradients, dim=0)

                idxs_temp, gammas_temp = self.ompwrapper(torch.transpose(trn_gradients, 0, 1),
                                                         sum_val_grad,
                                                         math.ceil(budget * len(trn_subset_idx) / self.N_trn))
                
                # Map local indices back to global indices
                global_idxs = list(np.array(trn_subset_idx)[idxs_temp])
                idxs.extend(global_idxs)
                gammas.extend(gammas_temp)
                
        diff = budget - len(idxs)
        self.logger.debug("Random points added: %d ", diff)

        if diff > 0:
            remainList = set(np.arange(self.N_trn)).difference(set(idxs))
            new_idxs = np.random.choice(list(remainList), size=diff, replace=False)
            idxs.extend(new_idxs)
            gammas.extend([1 for _ in range(diff)])
            idxs = np.array(idxs)
            gammas = np.array(gammas)

        if self.selection_type in ["PerClass", "PerClassPerGradient"]:
            rand_indices = np.random.permutation(len(idxs))
            idxs = list(np.array(idxs)[rand_indices])
            gammas = list(np.array(gammas)[rand_indices])
        
        # Calculate weighted gradients of selected subset
        idxs_tensor = torch.tensor(idxs, dtype=torch.long)
        gammas_tensor = torch.FloatTensor(gammas).to(self.device)  # Move to correct device
        
        # Get gradients of selected indices
        if all_gradients is not None:
            selected_gradients = all_gradients[idxs_tensor]  # Shape: [num_selected, gradient_dim]
            # Apply weights to gradients
            weighted_gradients = selected_gradients * gammas_tensor.unsqueeze(1)  # Broadcasting weights
            # Sum to get the final weighted gradient
            weighted_gradients_sum = torch.sum(weighted_gradients, dim=0)
        else:
            # Fallback: compute gradients if not available
            self.compute_gradients(self.valid, perBatch=False, perClass=False)
            selected_gradients = self.grads_per_elem[idxs_tensor]
            weighted_gradients = selected_gradients * gammas_tensor.unsqueeze(1)
            weighted_gradients_sum = torch.sum(weighted_gradients, dim=0)
        
        idxs = [int(x) for x in idxs]
        omp_end_time = time.time()
        self.logger.debug("GradMatch algorithm Subset Selection time is: %.4f", omp_end_time - omp_start_time)
        return idxs, torch.FloatTensor(gammas), weighted_gradients_sum

    def compute_full_param_grads_for_indices(self, idxs, weights=None):
        import torch
        results = []
        named_params = [(name, p) for name, p in self.model.named_parameters() if p.requires_grad]
        self.model.eval()

        for pos, idx in enumerate(idxs):
            sample = self.trainloader.dataset[idx]

            # 解析样本，兼容 dict 与 (inputs, targets)
            if isinstance(sample, dict):
                batch = {k: (v.to(self.device) if hasattr(v, 'to') else v) for k, v in sample.items()}
                targets = batch.get('labels')
                if targets is None:
                    raise ValueError('字典样本未提供 labels')
                # labels 转为张量并校正形状/设备
                if not torch.is_tensor(targets):
                    targets = torch.tensor(targets, dtype=torch.long, device=self.device)
                else:
                    targets = targets.to(self.device)
                if targets.dim() == 0:
                    targets = targets.unsqueeze(0)
                # 去除 labels 后前向
                batch_no_labels = {k: v for k, v in batch.items() if k != 'labels'}
                outputs = self.model(**batch_no_labels)
                loss_vec = self.loss(outputs, targets.view(-1))
                sample_loss = loss_vec.view(-1)[0]
            else:
                # 普通 (inputs, targets) 或 list/tuple
                if isinstance(sample, (list, tuple)):
                    inputs, targets = sample[0], sample[1]
                else:
                    raise ValueError('不支持的样本格式: {}'.format(type(sample)))
                # inputs 上设备，必要时补 batch 维度
                inputs = inputs.to(self.device) if hasattr(inputs, 'to') else inputs
                if hasattr(inputs, 'dim'):
                    if inputs.dim() in (2, 3):  # e.g., [C,H,W] 或 [L,D]
                        inputs = inputs.unsqueeze(0)
                # targets 转为张量并上设备、校正形状
                if not torch.is_tensor(targets):
                    targets = torch.tensor(targets, dtype=torch.long, device=self.device)
                else:
                    targets = targets.to(self.device)
                if targets.dim() == 0:
                    targets = targets.unsqueeze(0)
                outputs = self.model(inputs)
                loss_vec = self.loss(outputs, targets)
                sample_loss = loss_vec.view(-1)[0]

            # 逐参数计算该样本的梯度
            self.model.zero_grad(set_to_none=True)
            grads = torch.autograd.grad(
                sample_loss,
                [p for _, p in named_params],
                retain_graph=False,
                create_graph=False,
                allow_unused=True
            )

            param_grads = {}
            for (name, p), g in zip(named_params, grads):
                if g is None:
                    g = torch.zeros_like(p)
                g_det = g.detach().cpu()
                param_grads[name] = {
                    'shape': list(p.shape),
                    'norm': float(g_det.norm().item()),
                    'mean': float(g_det.mean().item()),
                    'std': float(g_det.std().item()) if g_det.numel() > 1 else 0.0,
                    'min': float(g_det.min().item()),
                    'max': float(g_det.max().item()),
                    'grad': g_det.view(-1).tolist()
                }

            # 记录权重（如果提供）
            if weights is not None:
                w_val = float(weights[pos].item()) if isinstance(weights, torch.Tensor) else float(weights[pos])
            else:
                w_val = None

            results.append({
                'index': int(idx),
                'weight': w_val,
                'parameters': param_grads
            })

        torch.cuda.empty_cache()
        return results

    def write_full_param_grads_memmap(
        self,
        idxs,
        weights=None,
        out_dir: str = 'gradmatch_results',
        dtype: str = 'float16',
    ):
        import os
        import numpy as np
        import torch

        os.makedirs(out_dir, exist_ok=True)

        # dtype 归一化：支持字符串别名、numpy/torch dtype，未知类型回退为 float16
        def _normalize_dtype(dt):
            if isinstance(dt, str):
                s = dt.strip().lower()
                if s in ('float16', 'fp16', 'half'):
                    return np.float16, 'float16'
                if s in ('float32', 'fp32', 'single'):
                    return np.float32, 'float32'
            try:
                if dt in (np.float16, torch.float16):
                    return np.float16, 'float16'
                if dt in (np.float32, torch.float32):
                    return np.float32, 'float32'
            except Exception:
                pass
            return np.float16, 'float16'

        np_dtype, dtype_str = _normalize_dtype(dtype)

        # 安全转换：忽略下溢/上溢，将极小值置 0，并在 float16 下裁剪范围
        def safe_cast_to_dtype(arr, target_np_dtype):
            with np.errstate(under='ignore', over='ignore', invalid='ignore'):
                if target_np_dtype == np.float16:
                    tiny = np.finfo(np.float16).tiny
                    maxv = np.finfo(np.float16).max
                    # 裁剪范围避免上溢
                    if np.any((arr < -maxv) | (arr > maxv)):
                        arr = np.clip(arr, -maxv, maxv)
                    # 将低于最小正数的数值置 0，避免下溢
                    if np.any(np.abs(arr) < tiny):
                        arr = arr.copy()
                        arr[np.abs(arr) < tiny] = 0.0
                    return arr.astype(np.float16, copy=False)
                else:
                    return arr.astype(np.float32, copy=False)

        self.model.eval()
        named_params = [(name, p) for name, p in self.model.named_parameters() if p.requires_grad]

        num_samples = len(idxs)
        epoch_tag = getattr(self, 'cur_epoch', None)
        memmaps = {}
        param_shapes = {}
        param_numel = {}
        files = {}

        def safe_name(name: str) -> str:
            return name.replace('\\', '_').replace('/', '_').replace('.', '__')

        # 初始化每参数的 memmap 文件
        for (name, p) in named_params:
            numel = int(p.numel())
            param_shapes[name] = list(p.shape)
            param_numel[name] = numel
            fname = f"param_grads_epoch_{epoch_tag if epoch_tag is not None else 'unknown'}__{safe_name(name)}.npy"
            fpath = os.path.join(out_dir, fname)
            mm = np.lib.format.open_memmap(fpath, dtype=np_dtype, mode='w+', shape=(num_samples, numel))
            memmaps[name] = mm
            files[name] = fpath

        # 逐样本计算并写入梯度
        for pos, idx in enumerate(idxs):
            sample = self.trainloader.dataset[idx]

            # 解析样本并计算单样本损失
            if isinstance(sample, dict):
                batch = {k: (v.to(self.device) if hasattr(v, 'to') else v) for k, v in sample.items()}
                targets = batch.get('labels')
                if targets is None:
                    raise ValueError('字典样本未提供 labels')
                if not torch.is_tensor(targets):
                    targets = torch.tensor(targets, dtype=torch.long, device=self.device)
                else:
                    targets = targets.to(self.device)
                if targets.dim() == 0:
                    targets = targets.unsqueeze(0)
                batch_no_labels = {k: v for k, v in batch.items() if k != 'labels'}
                outputs = self.model(**batch_no_labels)
                loss_vec = self.loss(outputs, targets.view(-1))
                sample_loss = loss_vec.view(-1)[0]
            else:
                if not isinstance(sample, (tuple, list)) or len(sample) < 2:
                    raise ValueError('不支持的样本格式')
                inputs, targets = sample[0], sample[1]
                if not torch.is_tensor(inputs):
                    inputs = torch.tensor(inputs)
                inputs = inputs.to(self.device)
                if inputs.dim() == 3:
                    inputs = inputs.unsqueeze(0)
                if torch.is_tensor(targets):
                    targets = targets.view(-1)
                    if targets.dtype not in (torch.long, torch.int64):
                        targets = targets.long()
                else:
                    targets = torch.tensor([int(targets)], dtype=torch.long)
                targets = targets.to(self.device)

                outputs = self.model(inputs)
                loss_vec = self.loss(outputs, targets)
                sample_loss = loss_vec.view(-1)[0]

            # 计算该样本对每个参数的梯度
            params = [p for _, p in named_params]
            grads = torch.autograd.grad(sample_loss, params, retain_graph=False, create_graph=False)

            # 写入到各自的 memmap 的第 pos 行
            for (name, p), g in zip(named_params, grads):
                if not p.requires_grad:
                    continue
                g_det = g.detach().float().cpu().contiguous().view(-1).numpy()
                memmaps[name][pos, :] = safe_cast_to_dtype(g_det, np_dtype)

        # flush 文件
        for mm in memmaps.values():
            mm.flush()

        # 样本行顺序索引和权重
        row_indices = [int(x) for x in idxs]
        if weights is not None:
            if hasattr(weights, 'tolist'):
                sample_weights = [float(w) for w in weights.tolist()]
            elif hasattr(weights, '__len__'):
                sample_weights = [float(w) for w in weights]
            else:
                sample_weights = [float(weights)] * num_samples
        else:
            sample_weights = None

        return {
            'files': files,
            'param_shapes': param_shapes,
            'param_numel': param_numel,
            'dtype': dtype_str,
            'row_indices': row_indices,
            'sample_weights': sample_weights,
            'num_samples': num_samples,
        }