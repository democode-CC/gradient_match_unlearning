"""
HVP (Hessian Vector Product) 分解实现
用于神经网络最后权重参数的HVP计算

根据参数说明.md中的公式：
Δθ = G α = G(G^T H G)^{-1} G^T r

其中：
- r: param_sum_minus_grad_sum
- G: param_grads_epoch_unknown的拼接，维度为 d × k
- H: 模型损失对参数的二阶导，使用HVP算法计算
- k: 选中的子集数量
- d: 参数个数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import grad
import numpy as np
import math
from typing import List, Tuple, Optional, Dict, Any
import os
import json
from cords.utils.models import ResNet18


class HVPDecomposition:
    """
    HVP分解类，用于计算神经网络参数的Hessian Vector Product
    """
    
    def __init__(self, model_path: str, device: str = 'cuda'):
        """
        初始化HVP分解器
        
        Args:
            model_path: 模型权重文件路径
            device: 计算设备
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.model = None
        self.load_model()
        # 增加断点续跑的缓存目录
        self.cache_dir = os.path.join(os.path.dirname(__file__), "gradmatch_results", "hvp_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        
    def load_model(self):
        """加载预训练模型"""
        try:
            # 加载模型检查点，使用 weights_only=False 以支持完整的模型状态
            checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
            
            # 创建标准的ResNet18模型（类别数为10）
            self.model = ResNet18(num_classes=10)
            
            # 对于CIFAR-10数据集，修改conv1层和maxpool层以适应小尺寸图像
            self.model.conv1 = nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
            self.model.maxpool = nn.Identity()
            
            # 加载状态字典
            if 'state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
                
            self.model.to(self.device)
            self.model.eval()
            
            print(f"模型已成功加载到 {self.device}")
            
        except Exception as e:
            print(f"加载模型时出错: {e}")
            raise
    
    def get_model_parameters(self) -> List[torch.Tensor]:
        """
        获取模型的所有可训练参数
        
        Returns:
            参数列表
        """
        return [p for p in self.model.parameters() if p.requires_grad]
    
    def flatten_parameters(self, params: List[torch.Tensor]) -> torch.Tensor:
        """
        将参数列表展平为一维张量
        
        Args:
            params: 参数列表
            
        Returns:
            展平后的参数张量
        """
        return torch.cat([p.reshape(-1) for p in params])
    
    def unflatten_parameters(self, flat_params: torch.Tensor, 
                           param_shapes: List[torch.Size]) -> List[torch.Tensor]:
        """
        将一维参数张量恢复为原始形状的参数列表
        
        Args:
            flat_params: 展平的参数张量
            param_shapes: 原始参数形状列表
            
        Returns:
            恢复形状后的参数列表
        """
        params = []
        start_idx = 0
        total_elems = flat_params.numel()
        
        for shape in param_shapes:
            param_size = int(math.prod(shape))
            end_idx = start_idx + param_size
            if end_idx > total_elems:
                raise ValueError(f"unflatten_parameters: 提供的形状总元素数超过扁平参数长度 ({end_idx} > {total_elems})")
            param = flat_params[start_idx:end_idx].reshape(shape)
            params.append(param)
            start_idx = end_idx
            
        if start_idx != total_elems:
            # 如果存在未使用的元素，给出提示，以便调用方确认形状配置是否正确
            print(f"警告：unflatten后仍有未使用的元素数量: {total_elems - start_idx}")
        
        return params
    
    def compute_loss(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        计算模型损失
        
        Args:
            inputs: 输入数据
            targets: 目标标签
            
        Returns:
            损失值
        """
        outputs = self.model(inputs)
        return F.cross_entropy(outputs, targets)
    
    def compute_gradient(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        计算损失对参数的一阶梯度
        
        Args:
            inputs: 输入数据
            targets: 目标标签
            
        Returns:
            展平的梯度张量
        """
        self.model.zero_grad()
        loss = self.compute_loss(inputs, targets)
        
        params = self.get_model_parameters()
        grads = grad(loss, params, create_graph=True, retain_graph=True)
        
        return self.flatten_parameters(grads)
    
    def compute_average_gradient(self, dataloader: torch.utils.data.DataLoader) -> torch.Tensor:
        """
        计算验证集上的平均梯度
        
        Args:
            dataloader: 验证集数据加载器
            
        Returns:
            展平的平均梯度张量
        """
        total_loss = 0.0
        total_samples = 0
        
        # 计算验证集上的平均损失
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            loss = self.compute_loss(inputs, targets)
            batch_size = inputs.size(0)
            total_loss += loss * batch_size
            total_samples += batch_size
        
        avg_loss = total_loss / total_samples
        
        # 计算平均损失的梯度
        self.model.zero_grad()
        params = self.get_model_parameters()
        grads = grad(avg_loss, params, create_graph=True, retain_graph=True)
        
        return self.flatten_parameters(grads)
    
    def hvp(self, dataloader: torch.utils.data.DataLoader, 
            vector: torch.Tensor, damping: float = 1e-4, reduce: str = "mean") -> torch.Tensor:
        """
        计算Hessian Vector Product (HVP) - 在验证集上按batch逐次计算并平均
        """
        # 使用 eval 模式，避免 BN/Dropout 噪声
        self.model.eval()

        # 完整保存并临时关闭 cuDNN 配置以稳定反传
        orig_enabled = torch.backends.cudnn.enabled
        orig_benchmark = torch.backends.cudnn.benchmark
        orig_deterministic = torch.backends.cudnn.deterministic
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        device = self.device
        v_device = vector.detach().to(device)

        total_samples = 0
        hvp_accum = None

        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = self.model(inputs)
            loss = F.cross_entropy(outputs, targets)

            params = self.get_model_parameters()
            grads = grad(loss, params, create_graph=True, retain_graph=True)
            flat_grads = self.flatten_parameters(grads)

            v_local = v_device if flat_grads.device == v_device.device else v_device.to(flat_grads.device)
            grad_vector_product = torch.sum(flat_grads * v_local)
            hvp_result = grad(grad_vector_product, params, retain_graph=False)
            hvp_flat = self.flatten_parameters(hvp_result)

            bs = inputs.size(0)
            if hvp_accum is None:
                hvp_accum = hvp_flat.detach().to(torch.float64) * bs
            else:
                hvp_accum += hvp_flat.detach().to(torch.float64) * bs
            total_samples += bs

            del outputs, loss, grads, flat_grads, grad_vector_product, hvp_result, hvp_flat, v_local
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if reduce == "mean":
            hvp_red = hvp_accum / max(1, total_samples)
        else:
            hvp_red = hvp_accum
        hvp_red = hvp_red.to(v_device.dtype)
        result = hvp_red.to(device) + damping * v_device

        # 恢复 cuDNN 配置
        torch.backends.cudnn.enabled = orig_enabled
        torch.backends.cudnn.benchmark = orig_benchmark
        torch.backends.cudnn.deterministic = orig_deterministic

        return result
    
    def conjugate_gradient(self, dataloader: torch.utils.data.DataLoader,
                          b: torch.Tensor, max_iter: int = 100, 
                          tol: float = 1e-6, damping: float = 1e-4) -> torch.Tensor:
        """
        使用共轭梯度法求解 H * x = b
        
        Args:
            dataloader: 验证集数据加载器
            b: 右侧向量
            max_iter: 最大迭代次数
            tol: 收敛容差
            damping: 阻尼参数
            
        Returns:
            解向量 x
        """
        x = torch.zeros_like(b)
        r = b.clone()
        p = r.clone()
        rsold = torch.sum(r * r)
        
        for i in range(max_iter):
            # 计算 A * p (即 H * p)
            Ap = self.hvp(dataloader, p, damping)
            
            # 计算步长
            alpha = rsold / torch.sum(p * Ap)
            
            # 更新解
            x = x + alpha * p
            r = r - alpha * Ap
            
            # 检查收敛
            rsnew = torch.sum(r * r)
            if torch.sqrt(rsnew) < tol:
                print(f"共轭梯度法在第 {i+1} 次迭代后收敛")
                break
                
            # 更新搜索方向
            beta = rsnew / rsold
            p = r + beta * p
            rsold = rsnew
            
        return x
    
    def compute_hvp_decomposition(self, dataloader: torch.utils.data.DataLoader,
                                G: torch.Tensor, r: torch.Tensor,
                                damping: float = 1e-4,
                                ridge: float = 1e-2,
                                hvp_reduce: str = "sum",
                                weights: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算HVP分解：Δθ = G(G^T H G)^{-1} G^T r
        
        Args:
            inputs: 输入数据
            targets: 目标标签
            G: 参数梯度矩阵，维度为 d × k
            r: param_sum_minus_grad_sum向量
            damping: 阻尼参数
            
        Returns:
            参数更新 Δθ
        """
        print("开始计算HVP分解...")
        
        G_eff = G * weights.view(1, -1) if (weights is not None) else G
        GTr = torch.matmul(G_eff.T, r)
        print(f"G^T r 计算完成，形状: {GTr.shape}")
        
        # 使用共轭梯度法求解 (G^T H G) α = G^T r
        # 这里我们需要定义一个函数来计算 (G^T H G) * α
        def compute_GTHG_product(alpha: torch.Tensor) -> torch.Tensor:
            Galpha = torch.matmul(G_eff, alpha)
            HGalpha = self.hvp(dataloader, Galpha, damping, reduce=hvp_reduce)
            return torch.matmul(G_eff.T, HGalpha) + ridge * alpha
        
        # 使用迭代方法求解 α
        alpha = torch.zeros_like(GTr)
        r_cg = GTr.clone()
        p_cg = r_cg.clone()
        rsold = torch.sum(r_cg * r_cg)
        
        max_iter = min(100, GTr.shape[0])
        tol = 1e-6
        
        print("开始共轭梯度求解...")
        for i in range(max_iter):
            # 计算 (G^T H G) * p
            GTHGp = compute_GTHG_product(p_cg)
            
            # 计算步长
            pAp = torch.sum(p_cg * GTHGp)
            if pAp <= 0:
                print(f"警告：在第 {i+1} 次迭代时遇到非正定矩阵")
                break
                
            alpha_step = rsold / pAp
            
            # 更新解
            alpha = alpha + alpha_step * p_cg
            r_cg = r_cg - alpha_step * GTHGp
            
            # 检查收敛
            rsnew = torch.sum(r_cg * r_cg)
            if torch.sqrt(rsnew) < tol:
                print(f"共轭梯度法在第 {i+1} 次迭代后收敛")
                break
                
            # 更新搜索方向
            beta = rsnew / rsold
            p_cg = r_cg + beta * p_cg
            rsold = rsnew
        
        delta_theta = torch.matmul(G_eff, alpha)
        print(f"HVP分解计算完成，Δθ 形状: {delta_theta.shape}")

        return delta_theta, alpha
    
    def _compute_hvp_decomposition_chunked(self, dataloader: torch.utils.data.DataLoader,
                                         G_chunked, r: torch.Tensor,
                                         damping: float = 1e-4,
                                         ridge: float = 1e-2,
                                         normalize_columns: bool = True,
                                         hvp_reduce: str = "sum",
                                         weights: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        分块策略 + float64 累加 + 预条件PCG + 岭正则 + 列归一（可选）
        """
        print("使用分块策略计算HVP分解...")
        d, k = G_chunked.shape
        print(f"G矩阵形状: {d} × {k}")

        def _safe_load(path):
            try:
                return torch.load(path, map_location='cpu', weights_only=True)
            except TypeError:
                return torch.load(path, map_location='cpu')

        # 可选的列归一：记录每列范数并归一化
        col_scales = torch.ones(k, dtype=torch.float64)
        w64 = None
        if weights is not None:
            w64 = weights.detach().cpu().to(torch.float64)
        if normalize_columns:
            print("按列范数归一化 G（仅在计算中使用，之后反变换 α）")
            tmp_scales = torch.zeros(k, dtype=torch.float64)
            for chunk_path in G_chunked.chunks:
                chunk = _safe_load(chunk_path).to(torch.float64)
                tmp_scales += torch.sum(chunk * chunk, dim=0)
                del chunk
            col_scales = torch.sqrt(tmp_scales + 1e-12)
            # 防止 0 范数
            col_scales[col_scales < 1e-12] = 1.0

        # 计算 G^T r：float64 累加
        GTr = torch.zeros(k, device='cpu', dtype=torch.float64)
        print("计算 G^T r...")
        row_offset = 0
        for i, chunk_path in enumerate(G_chunked.chunks):
            chunk = _safe_load(chunk_path).to(torch.float64)
            rows = min(chunk.shape[0], d - row_offset)
            if rows != chunk.shape[0]:
                chunk = chunk[:rows, :]
            r_chunk = r[row_offset:row_offset + rows].cpu().to(torch.float64)
            if normalize_columns:
                chunk = chunk / col_scales
            if w64 is not None:
                chunk = chunk * w64
            GTr += torch.matmul(chunk.T, r_chunk)
            row_offset += rows
            del chunk, r_chunk
        print(f"G^T r 计算完成，形状: {GTr.shape}")

        # 对角预条件：M = damping * diag(G^T G) + eps（如果归一化了列，diag ~ 常数）
        print("构建对角预条件 M...")
        eps = 1e-12
        M_diag = torch.zeros(k, device='cpu', dtype=torch.float64)
        row_offset = 0
        for chunk_path in G_chunked.chunks:
            chunk = _safe_load(chunk_path).to(torch.float64)
            rows = min(chunk.shape[0], d - row_offset)
            if rows != chunk.shape[0]:
                chunk = chunk[:rows, :]
            if normalize_columns:
                chunk = chunk / col_scales
            if w64 is not None:
                chunk = chunk * w64
            M_diag += torch.sum(chunk * chunk, dim=0)
            row_offset += rows
            del chunk
        base_M_diag = M_diag.clone()
        M_diag = damping * base_M_diag + ridge + eps
        M_inv = 1.0 / M_diag

        def compute_GTHG_product_chunked(alpha: torch.Tensor) -> torch.Tensor:
            # 步骤1: G * α（float64）
            Galpha = torch.zeros(d, device='cpu', dtype=torch.float64)
            row_offset_local = 0
            for chunk_path in G_chunked.chunks:
                chunk = _safe_load(chunk_path).to(torch.float64)
                rows = min(chunk.shape[0], d - row_offset_local)
                if rows != chunk.shape[0]:
                    chunk = chunk[:rows, :]
                if normalize_columns:
                    chunk = chunk / col_scales
                if w64 is not None:
                    chunk = chunk * w64
                Galpha_chunk = torch.matmul(chunk, alpha.to(torch.float64))
                Galpha[row_offset_local:row_offset_local + rows] = Galpha_chunk
                row_offset_local += rows
                del chunk, Galpha_chunk

            # 步骤2: H * (G * α)：在设备上计算，结果转回 float64
            HGalpha = self.hvp(dataloader, Galpha.to(self.device, dtype=torch.float32), damping, reduce=hvp_reduce)
            HGalpha_cpu = HGalpha.detach().cpu().to(torch.float64)
            del Galpha, HGalpha
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 步骤3: G^T * (H * G * α)（float64）+ 岭正则
            GTHGalpha = torch.zeros(k, device='cpu', dtype=torch.float64)
            row_offset_local = 0
            for chunk_path in G_chunked.chunks:
                chunk = _safe_load(chunk_path).to(torch.float64)
                rows = min(chunk.shape[0], d - row_offset_local)
                if rows != chunk.shape[0]:
                    chunk = chunk[:rows, :]
                if normalize_columns:
                    chunk = chunk / col_scales
                if w64 is not None:
                    chunk = chunk * w64
                HGalpha_chunk = HGalpha_cpu[row_offset_local:row_offset_local + rows]
                GTHGalpha += torch.matmul(chunk.T, HGalpha_chunk)
                row_offset_local += rows
                del chunk, HGalpha_chunk
            # 岭正则项
            GTHGalpha += ridge * alpha
            return GTHGalpha

        # 预条件共轭梯度（PCG）
        alpha = torch.zeros_like(GTr, dtype=torch.float64)
        r_cg = GTr.clone().to(torch.float64)
        z_cg = r_cg * M_inv
        p_cg = z_cg.clone()
        rsold = torch.dot(r_cg, z_cg)
        rs0 = rsold.clone()
        max_iter = min(200, k)
        tol_rel = 1e-6
        pAp_eps = 1e-12

        print("开始分块预条件共轭梯度求解...")
        restart_limit = 3
        restart_count = 0
        i = 0
        while i < int(max_iter):
            GTHGp = compute_GTHG_product_chunked(p_cg)
            pAp = torch.dot(p_cg, GTHGp)
            if pAp <= 0:
                print(f"  警告：检测到非正定方向（pAp={pAp.item():.3e}）")
                if restart_count < restart_limit:
                    ridge *= 10.0
                    print(f"  增大岭正则到 {ridge:.3e} 并重启PCG")
                    # 更新预条件
                    M_diag = damping * base_M_diag + ridge + eps
                    M_inv = 1.0 / M_diag
                    # 重置搜索状态
                    alpha = torch.zeros_like(GTr, dtype=torch.float64)
                    r_cg = GTr.clone().to(torch.float64)
                    z_cg = r_cg * M_inv
                    p_cg = z_cg.clone()
                    rsold = torch.dot(r_cg, z_cg)
                    rs0 = rsold.clone()
                    restart_count += 1
                    i = 0
                    continue
                else:
                    print("  重启次数用尽，提前结束")
                    break
            if torch.abs(pAp) < pAp_eps:
                print(f"  警告：pAp 过小（{pAp.item():.3e}），提前结束")
                break

            alpha_step = rsold / pAp
            alpha = alpha + alpha_step * p_cg
            r_cg = r_cg - alpha_step * GTHGp

            z_cg = r_cg * M_inv
            rsnew = torch.dot(r_cg, z_cg)
            residual_rel = torch.sqrt(rsnew / (rs0 + eps)).item()
            print(f"  相对残差: {residual_rel:.6e}")
            if residual_rel < tol_rel:
                print(f"PCG 在第 {i+1} 次迭代后收敛")
                break

            beta = rsnew / (rsold + eps)
            p_cg = z_cg + beta * p_cg
            rsold = rsnew
            i += 1

        # Δθ = G * α（float64 累加）
        print("计算最终结果 Δθ = G * α...")
        delta_theta = torch.zeros(d, device='cpu', dtype=torch.float64)
        row_offset = 0
        for i, chunk_path in enumerate(G_chunked.chunks):
            chunk = _safe_load(chunk_path).to(torch.float64)
            rows = min(chunk.shape[0], d - row_offset)
            if rows != chunk.shape[0]:
                chunk = chunk[:rows, :]
            if normalize_columns:
                chunk = chunk / col_scales
            if w64 is not None:
                chunk = chunk * w64
            delta_theta_chunk = torch.matmul(chunk, alpha)
            delta_theta[row_offset:row_offset + rows] = delta_theta_chunk
            row_offset += rows
            del chunk, delta_theta_chunk

        print(f"分块HVP分解计算完成，Δθ 形状: {delta_theta.shape}")
        # 如果做了列归一，需要把 α 反变换回原尺度
        if normalize_columns:
            alpha = alpha / col_scales

        return delta_theta.to(r.dtype).to(r.device), alpha.to(r.dtype).to(r.device)
    
    def compute_hvp_decomposition_with_dataloader(self, dataloader: torch.utils.data.DataLoader,
                                                G, r: torch.Tensor,
                                                damping: float = 1e-4,
                                                ridge: float = 1e-2,
                                                normalize_columns: bool = True,
                                                r_mode: str = "sum",
                                                hvp_reduce: Optional[str] = None,
                                                weights: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        使用验证集数据加载器计算HVP分解：Δθ = G(G^T H G)^{-1} G^T r
        支持普通张量和ChunkedMatrix
        
        Args:
            dataloader: 验证集数据加载器
            G: 参数梯度矩阵，维度为 d × k (可以是torch.Tensor或ChunkedMatrix)
            r: param_sum_minus_grad_sum向量
            damping: 阻尼参数
            ridge: 岭正则系数，用于稳定 (G^T H G) 的求解
            normalize_columns: 是否按列范数归一化 G 以改善条件数
            r_mode: r的尺度模式，默认为 "mean"
            
        Returns:
            参数更新 Δθ 和系数 α
        """
        print("开始计算HVP分解...")

        # 将 r 缩放为平均尺度（与 hvp 的平均一致）
        def _get_total_samples(dl) -> Optional[int]:
            try:
                return len(dl.dataset)
            except Exception:
                try:
                    return sum(batch[0].shape[0] for batch in dl)
                except Exception:
                    return None

        if hvp_reduce is None:
            hvp_reduce = "sum" if (r_mode or "sum") == "sum" else "mean"

        r_scaled = r
        if (r_mode or "sum") == "mean":
            total = _get_total_samples(dataloader)
            if total is not None and total > 0:
                r_scaled = r / float(total)
            else:
                print("警告：无法确定总样本数，r 未进行平均缩放")

        # 检查G是否为ChunkedMatrix
        is_chunked = hasattr(G, 'chunks')

        if is_chunked:
            print("使用分块计算策略处理大型G矩阵...")
            return self._compute_hvp_decomposition_chunked(
                dataloader, G, r_scaled, damping, ridge=ridge, normalize_columns=normalize_columns,
                hvp_reduce=hvp_reduce, weights=weights
            )
        else:
            # 普通张量处理逻辑：加入岭正则，稳定病态方向
            G_eff = G * weights.view(1, -1) if (weights is not None) else G
            GTr = torch.matmul(G_eff.T, r_scaled)
            print(f"G^T r 计算完成，形状: {GTr.shape}")

            def compute_GTHG_product(alpha: torch.Tensor) -> torch.Tensor:
                Galpha = torch.matmul(G_eff, alpha)
                HGalpha = self.hvp(dataloader, Galpha, damping, reduce=hvp_reduce)
                return torch.matmul(G_eff.T, HGalpha) + ridge * alpha

            # 共轭梯度法（保持你现有的流程）
            alpha = torch.zeros_like(GTr)
            r_cg = GTr.clone()
            p_cg = r_cg.clone()
            rsold = torch.sum(r_cg * r_cg)

            max_iter = min(100, GTr.shape[0])
            tol = 1e-6

            print("开始共轭梯度求解...")
            for i in range(max_iter):
                GTHGp = compute_GTHG_product(p_cg)
                pAp = torch.sum(p_cg * GTHGp)
                if pAp <= 0:
                    print(f"警告：在第 {i+1} 次迭代时遇到非正定矩阵")
                    break

                alpha_step = rsold / pAp
                alpha = alpha + alpha_step * p_cg
                r_cg = r_cg - alpha_step * GTHGp

                rsnew = torch.sum(r_cg * r_cg)
                if torch.sqrt(rsnew) < tol:
                    print(f"共轭梯度法在第 {i+1} 次迭代后收敛")
                    break

                beta = rsnew / rsold
                p_cg = r_cg + beta * p_cg
                rsold = rsnew

            delta_theta = torch.matmul(G_eff, alpha)
            print(f"HVP分解计算完成，Δθ 形状: {delta_theta.shape}")
            return delta_theta, alpha
    
    def _load_gradmatch_data_chunked(self, gradmatch_dir: str, param_names: list, total_params: int, k: int, r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        使用分块策略加载大型G矩阵（持久化缓存与清单复用）
        """
        print("使用分块策略处理大型G矩阵...")

        # 持久化缓存目录与清单
        hvp_cache_dir = os.path.join(gradmatch_dir, "hvp_cache")
        os.makedirs(hvp_cache_dir, exist_ok=True)
        manifest_path = os.path.join(hvp_cache_dir, "G_manifest.json")
        r_cache_path = os.path.join(hvp_cache_dir, "r.pt")

        # 缓存/复用 r（若缓存形状不匹配，则使用新r并更新缓存）
        try:
            if os.path.exists(r_cache_path):
                try:
                    r_cached = torch.load(r_cache_path, map_location='cpu', weights_only=True)
                except TypeError:
                    r_cached = torch.load(r_cache_path, map_location='cpu')
                r_loaded = r_cached if isinstance(r_cached, torch.Tensor) else torch.tensor(r_cached, dtype=torch.float32)
                r_loaded = r_loaded.cpu().float()
                if r_loaded.numel() == total_params:
                    r = r_loaded
                else:
                    print(f"检测到缓存r形状不匹配: {r_loaded.numel()} != {total_params}，更新缓存为新r")
                    r = r.cpu().float()
                    try:
                        torch.save(r, r_cache_path)
                    except Exception:
                        pass
            else:
                try:
                    torch.save(r.cpu().float(), r_cache_path)
                except Exception:
                    pass
        except Exception:
            pass

        # 若存在清单且所有块存在，则直接复用
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
                if manifest.get("k") == k and manifest.get("total_params") == total_params:
                    recorded_files = [os.path.join(hvp_cache_dir, fn) for fn in manifest.get("chunk_files", [])]
                    if len(recorded_files) > 0 and all(os.path.exists(p) for p in recorded_files):
                        chunk_files = recorded_files
                        chunk_sizes = manifest.get("chunk_sizes", [])
                        print("检测到已存在的G分块缓存，直接复用。")

                        class ChunkedMatrix:
                            def __init__(self, chunk_files, total_params, k, temp_dir, chunk_sizes, persistent=True):
                                self.chunk_files = chunk_files
                                self.chunks = chunk_files
                                self.chunk_sizes = chunk_sizes
                                self.shape = (total_params, k)
                                self.temp_dir = temp_dir
                                self.dtype = torch.float32
                                self.device = torch.device('cpu')
                                self.persistent = persistent
                            def to(self, device):
                                return self
                            def __getitem__(self, key):
                                raise NotImplementedError("ChunkedMatrix不支持直接索引，请使用分块计算方法")
                            def __del__(self):
                                # 持久化模式下不删除文件
                                if getattr(self, "persistent", True):
                                    return
                                try:
                                    for chunk_file in self.chunk_files:
                                        if os.path.exists(chunk_file):
                                            os.remove(chunk_file)
                                    if os.path.exists(self.temp_dir):
                                        os.rmdir(self.temp_dir)
                                except:
                                    pass
                        G_chunked = ChunkedMatrix(chunk_files, total_params, k, hvp_cache_dir, chunk_sizes, persistent=True)
                        return G_chunked, r
            except Exception:
                pass

        # 计算合适的块大小（目标：每块不超过2GB）
        target_chunk_memory_gb = 2.0
        params_per_chunk = int(target_chunk_memory_gb * 1024**3 / (k * 4))  # 4字节per float32
        params_per_chunk = min(params_per_chunk, total_params)

        print(f"每块处理 {params_per_chunk} 个参数")
        print(f"预计需要 {(total_params - 1) // params_per_chunk + 1} 个块")

        # 在持久化目录中存储G矩阵块
        chunk_files = []
        chunk_sizes = []  # 记录每个块的实际行数

        try:
            current_param_idx = 0
            chunk_idx = 0

            # 分块处理参数
            while current_param_idx < total_params:
                chunk_end_idx = min(current_param_idx + params_per_chunk, total_params)
                chunk_size = chunk_end_idx - current_param_idx

                print(f"处理块 {chunk_idx + 1}: 参数 {current_param_idx} 到 {chunk_end_idx-1}")

                # 为当前块分配内存
                G_chunk = torch.zeros(chunk_size, k, dtype=torch.float32)

                # 找到当前块对应的参数
                chunk_param_idx = 0
                remaining_chunk_size = chunk_size

                for param_name in param_names:
                    if remaining_chunk_size <= 0:
                        break

                    # 获取参数大小
                    param_size = None
                    for name, param in self.model.named_parameters():
                        if name == param_name and param.requires_grad:
                            param_size = param.numel()
                            break

                    if param_size is None:
                        continue

                    # 检查这个参数是否在当前块中
                    param_start_idx = sum(p.numel() for name2, p in self.model.named_parameters()
                                          if name2 in param_names[:param_names.index(param_name)] and p.requires_grad)
                    param_end_idx = param_start_idx + param_size

                    # 计算参数与当前块的交集
                    chunk_start = current_param_idx
                    chunk_end = chunk_end_idx

                    if param_end_idx <= chunk_start or param_start_idx >= chunk_end:
                        continue  # 参数不在当前块中

                    # 计算交集
                    intersect_start = max(param_start_idx, chunk_start)
                    intersect_end = min(param_end_idx, chunk_end)
                    intersect_size = intersect_end - intersect_start

                    if intersect_size <= 0:
                        continue

                    # 加载参数梯度文件
                    file_name = param_name.replace('.', '__') + '.npy'
                    grad_file_path = os.path.join(gradmatch_dir, f"param_grads_epoch_unknown__{file_name}")

                    if os.path.exists(grad_file_path):
                        # 使用内存映射以降低内存占用
                        grad_data = np.load(grad_file_path, mmap_mode='r')
                        grad_tensor = torch.from_numpy(grad_data).float()

                        # 展平参数梯度并统一形状
                        if grad_tensor.dim() > 2:
                            k_dim = grad_tensor.shape[0]
                            flat_grad = grad_tensor.view(k_dim, -1)
                        elif grad_tensor.dim() == 1:
                            # 处理形状为 (k,) 的标量参数梯度
                            flat_grad = grad_tensor.view(-1, 1)
                        else:
                            flat_grad = grad_tensor

                        # 计算在参数内的偏移
                        param_offset = intersect_start - param_start_idx
                        chunk_offset = intersect_start - chunk_start

                        # 复制相应的梯度数据到块中
                        G_chunk[chunk_offset:chunk_offset + intersect_size] = flat_grad[:, param_offset:param_offset + intersect_size].T

                        print(f"  加载 {param_name}: 参数大小={param_size}, 块内大小={intersect_size}")

                        del grad_data, grad_tensor, flat_grad

                # 保存块到持久化缓存目录
                chunk_file = os.path.join(hvp_cache_dir, f"G_chunk_{chunk_idx}.pt")
                try:
                    torch.save(G_chunk, chunk_file)
                except Exception:
                    torch.save(G_chunk, chunk_file)
                chunk_files.append(chunk_file)
                chunk_sizes.append(chunk_size)

                print(f"块 {chunk_idx + 1} 已保存到缓存目录")

                del G_chunk
                current_param_idx = chunk_end_idx
                chunk_idx += 1

            # 现在重新组装G矩阵，但只在需要时加载到内存
            print("重新组装G矩阵...")

            # 如果可以放入内存，则组装完整的G矩阵（不删除分块缓存）
            if len(chunk_files) <= 5:  # 如果块数不多，尝试组装
                try:
                    G_chunks = []
                    for chunk_file in chunk_files:
                        try:
                            chunk = torch.load(chunk_file, map_location='cpu', weights_only=True)
                        except TypeError:
                            chunk = torch.load(chunk_file, map_location='cpu')
                        G_chunks.append(chunk)

                    G = torch.cat(G_chunks, dim=0)
                    print(f"成功组装G矩阵，形状: {G.shape}")

                    # 更新清单
                    manifest = {"k": k, "total_params": total_params,
                                "chunk_files": [os.path.basename(p) for p in chunk_files],
                                "chunk_sizes": chunk_sizes}
                    with open(manifest_path, "w", encoding="utf-8") as f:
                        json.dump(manifest, f, ensure_ascii=False)

                    return G, r

                except Exception as e:
                    print(f"组装G矩阵失败: {e}")

            # 如果无法组装完整矩阵，返回分块信息（持久化）
            print("G矩阵太大，将使用分块计算策略")

            class ChunkedMatrix:
                def __init__(self, chunk_files, total_params, k, temp_dir, chunk_sizes, persistent=True):
                    self.chunk_files = chunk_files
                    self.chunks = chunk_files  # 添加chunks属性以保持兼容性
                    self.chunk_sizes = chunk_sizes  # 每块实际行数列表
                    self.shape = (total_params, k)
                    self.temp_dir = temp_dir
                    self.dtype = torch.float32
                    self.device = torch.device('cpu')  # 分块矩阵始终在CPU上
                    self.persistent = persistent

                def to(self, device):
                    # 分块矩阵不支持设备转移，返回自身
                    return self

                def __getitem__(self, key):
                    # 支持基本的索引操作（如果需要的话）
                    raise NotImplementedError("ChunkedMatrix不支持直接索引，请使用专门的分块计算方法")

                def __del__(self):
                    # 持久化模式下不删除文件
                    if getattr(self, "persistent", True):
                        return
                    try:
                        for chunk_file in self.chunk_files:
                            if os.path.exists(chunk_file):
                                os.remove(chunk_file)
                        if os.path.exists(self.temp_dir):
                            os.rmdir(self.temp_dir)
                    except:
                        pass

            # 写入清单以便后续直接复用
            manifest = {"k": k, "total_params": total_params,
                        "chunk_files": [os.path.basename(p) for p in chunk_files],
                        "chunk_sizes": chunk_sizes}
            try:
                with open(manifest_path, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, ensure_ascii=False)
            except Exception:
                pass

            G_chunked = ChunkedMatrix(chunk_files, total_params, k, hvp_cache_dir, chunk_sizes, persistent=True)
            return G_chunked, r

        except Exception as e:
            # 发生异常不清理持久化缓存，直接抛出
            raise e

    def load_gradmatch_data(self, gradmatch_dir: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        加载GradMatch结果数据
        
        Args:
            gradmatch_dir: GradMatch结果目录路径
            
        Returns:
            G矩阵和r向量
        """
        try:
            # 清理GPU内存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                print(f"GPU内存清理前: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
            
            # 加载param_sum_minus_grad_sum (r向量)，先加载到CPU
            r_path = os.path.join(gradmatch_dir, "param_sum_minus_grad_sum.pt")
            r_data = torch.load(r_path, map_location='cpu', weights_only=True)
            
            print(f"加载的数据类型: {type(r_data)}")
            
            # 处理不同的数据格式
            if isinstance(r_data, dict):
                print("数据是字典格式，包含以下键:")
                for key in r_data.keys():
                    print(f"  - {key}")
                
                # 尝试从字典中提取r向量
                if 'param_sum_minus_grad_sum' in r_data:
                    r = r_data['param_sum_minus_grad_sum']
                elif 'r' in r_data:
                    r = r_data['r']
                elif 'state_dict' in r_data:
                    # 如果是state_dict格式：可能每个参数是一个0维标量（按参数求和的差值）
                    state_dict = r_data['state_dict']
                    print(f"state_dict类型: {type(state_dict)}")
                    if isinstance(state_dict, dict):
                        print("state_dict包含以下键:")
                        for key in state_dict.keys():
                            print(f"  - {key}: {type(state_dict[key])}")
                        
                        # 使用当前模型的参数顺序和形状来扩展标量到按元素的向量
                        param_names_in_model = [name for name, p in self.model.named_parameters() if p.requires_grad]
                        name_to_numel = {name: p.numel() for name, p in self.model.named_parameters() if p.requires_grad}
                        
                        r_parts = []
                        missing_names = []
                        for name in param_names_in_model:
                            if name in state_dict and (torch.is_tensor(state_dict[name]) or np.isscalar(state_dict[name])):
                                v = state_dict[name]
                                if torch.is_tensor(v):
                                    v = v.detach().cpu().float()
                                else:
                                    v = torch.tensor(float(v), dtype=torch.float32)
                                target_numel = name_to_numel[name]
                                if v.numel() == target_numel:
                                    # 已经是按元素的向量
                                    r_part = v.view(-1)
                                elif v.numel() == 1:
                                    # 将标量差值扩展复制为按元素的向量
                                    r_part = torch.full((target_numel,), float(v.item()), dtype=torch.float32)
                                else:
                                    # 不匹配的情况：尽量展平后截断/零填充到目标长度
                                    flat_v = v.view(-1)
                                    if flat_v.numel() < target_numel:
                                        pad = torch.zeros(target_numel - flat_v.numel(), dtype=torch.float32)
                                        r_part = torch.cat([flat_v, pad], dim=0)
                                        print(f"  警告: 参数 {name} 的r长度({flat_v.numel()})小于目标长度({target_numel})，已零填充。")
                                    else:
                                        r_part = flat_v[:target_numel]
                                        print(f"  警告: 参数 {name} 的r长度({flat_v.numel()})大于目标长度({target_numel})，已截断。")
                            else:
                                # r的state_dict中没有该参数，使用0填充（保守处理）
                                r_part = torch.zeros(name_to_numel[name], dtype=torch.float32)
                                missing_names.append(name)
                            r_parts.append(r_part)
                        
                        if missing_names:
                            print(f"r的state_dict缺少以下参数，已按0填充：{len(missing_names)} 个")
                            for n in missing_names[:5]:
                                print(f"  - {n}")
                            if len(missing_names) > 5:
                                print("  ...")
                        
                        r = torch.cat(r_parts, dim=0)
                        print(f"按元素扩展后的r向量形状: {r.shape}")
                    else:
                        # 异常情况，保持原值
                        r = state_dict
                elif len(r_data) == 1:
                    # 如果字典只有一个键，使用该值
                    r = list(r_data.values())[0]
                else:
                    raise ValueError(f"无法从字典中确定r向量，可用键: {list(r_data.keys())}")
            else:
                # 直接是张量
                r = r_data
            
            # 确保r是张量并在CPU上
            if not isinstance(r, torch.Tensor):
                if isinstance(r, dict):
                    raise ValueError(f"r仍然是字典类型，无法转换为张量。字典键: {list(r.keys())}")
                r = torch.tensor(r, dtype=torch.float32)
            else:
                r = r.cpu().float()  # 确保在CPU上并转换为float32
                
            print(f"r向量形状: {r.shape}")
            print(f"r向量数据类型: {r.dtype}")
            
            # 加载G矩阵：从param_grads_epoch_unknown文件构建，使用内存优化策略
            print("开始加载参数梯度文件构建G矩阵...")
            
            # 获取所有参数梯度文件
            import glob
            grad_files = glob.glob(os.path.join(gradmatch_dir, "param_grads_epoch_unknown__*.npy"))
            grad_files.sort()  # 确保顺序一致
            
            print(f"找到 {len(grad_files)} 个参数梯度文件")
            
            if len(grad_files) == 0:
                # 如果没有找到梯度文件，创建示例G矩阵
                print("未找到参数梯度文件，创建示例G矩阵")
                total_params = sum(p.numel() for p in self.get_model_parameters())
                k = 10
                G = torch.randn(total_params, k, dtype=torch.float32)  # 在CPU上创建
                print(f"创建示例G矩阵，形状: {G.shape}")
            else:
                # 从文件加载G矩阵，使用内存优化策略
                print("使用内存优化策略加载G矩阵...")
                
                # 获取模型参数的顺序和形状
                model_params = list(self.get_model_parameters())
                param_names = []
                for name, param in self.model.named_parameters():
                    if param.requires_grad:
                        param_names.append(name)
                
                print("模型参数顺序:")
                for i, name in enumerate(param_names):
                    print(f"  {i}: {name}")
                
                # 首先检查第一个文件来确定k的大小
                first_param_name = param_names[0]
                first_file_name = first_param_name.replace('.', '__') + '.npy'
                first_grad_file_path = os.path.join(gradmatch_dir, f"param_grads_epoch_unknown__{first_file_name}")
                
                if os.path.exists(first_grad_file_path):
                    first_grad_data = np.load(first_grad_file_path, mmap_mode='r')
                    k = first_grad_data.shape[0]
                    print(f"检测到k={k}个子集")
                    del first_grad_data  # 释放内存
                else:
                    k = 10  # 默认值
                    print(f"无法检测k值，使用默认值k={k}")
                
                # 计算总参数数量
                total_params = sum(p.numel() for p in model_params)
                print(f"总参数数量: {total_params}")
                print(f"预计G矩阵大小: {total_params * k * 4 / 1024**3:.2f} GB")
                
                # 检查内存需求，如果太大则使用内存映射或分块处理
                estimated_memory_gb = total_params * k * 4 / 1024**3
                if estimated_memory_gb > 10:  # 如果超过10GB，使用分块处理
                    print(f"G矩阵太大({estimated_memory_gb:.2f} GB)，使用分块处理策略")
                    return self._load_gradmatch_data_chunked(gradmatch_dir, param_names, total_params, k, r)
                
                # 预分配G矩阵（在CPU上）
                G = torch.zeros(total_params, k, dtype=torch.float32)
                
                # 分批加载参数梯度
                current_idx = 0
                batch_size = 5  # 每次处理5个参数文件
                
                for batch_start in range(0, len(param_names), batch_size):
                    batch_end = min(batch_start + batch_size, len(param_names))
                    batch_param_names = param_names[batch_start:batch_end]
                    
                    print(f"处理参数批次 {batch_start//batch_size + 1}/{(len(param_names)-1)//batch_size + 1}")
                    
                    batch_components = []
                    batch_param_sizes = []
                    
                    for param_name in batch_param_names:
                        # 将参数名转换为文件名格式
                        file_name = param_name.replace('.', '__') + '.npy'
                        grad_file_path = os.path.join(gradmatch_dir, f"param_grads_epoch_unknown__{file_name}")
                        
                        if os.path.exists(grad_file_path):
                            # 加载梯度数据到CPU，使用内存映射以减少峰值内存
                            grad_data = np.load(grad_file_path, mmap_mode='r')  # shape: (k, param_shape)
                            grad_tensor = torch.from_numpy(grad_data).float()  # 在CPU上
                            
                            # 展平参数梯度并统一形状
                            if grad_tensor.dim() > 2:
                                # 如果是多维参数，需要展平除了第一维（k）之外的所有维度
                                k_dim = grad_tensor.shape[0]
                                flat_grad = grad_tensor.view(k_dim, -1)  # shape: (k, flattened_param_size)
                            elif grad_tensor.dim() == 1:
                                # 处理形状为 (k,) 的标量参数梯度
                                flat_grad = grad_tensor.view(-1, 1)
                            else:
                                flat_grad = grad_tensor
                            
                            param_size = flat_grad.shape[1]
                            batch_components.append(flat_grad.T)  # 转置为 (flattened_param_size, k)
                            batch_param_sizes.append(param_size)
                            
                            print(f"  加载 {param_name}: {grad_tensor.shape} -> {flat_grad.T.shape}")
                            
                            # 释放临时变量
                            del grad_data, grad_tensor, flat_grad
                        else:
                            print(f"  警告: 未找到参数 {param_name} 的梯度文件: {grad_file_path}")
                    
                    # 将批次数据拼接并放入G矩阵
                    if batch_components:
                        batch_G = torch.cat(batch_components, dim=0)  # shape: (batch_total_params, k)
                        batch_total_params = batch_G.shape[0]
                        
                        # 将批次数据复制到G矩阵的相应位置
                        G[current_idx:current_idx + batch_total_params] = batch_G
                        current_idx += batch_total_params
                        
                        print(f"  批次G矩阵形状: {batch_G.shape}, 累计参数: {current_idx}")
                        
                        # 释放批次数据
                        del batch_components, batch_G
                    
                    # 清理内存
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                
                print(f"构建G矩阵完成，形状: {G.shape}")
            
            # 只在需要时将数据移动到GPU
            if self.device.type == 'cuda':
                print("将数据移动到GPU...")
                try:
                    # 分批移动到GPU以避免内存不足
                    chunk_size = 1000000  # 每次移动100万个参数
                    if G.shape[0] > chunk_size:
                        print(f"G矩阵较大，分批移动到GPU，每批{chunk_size}个参数")
                        G_gpu_chunks = []
                        for i in range(0, G.shape[0], chunk_size):
                            end_idx = min(i + chunk_size, G.shape[0])
                            chunk = G[i:end_idx].to(self.device)
                            G_gpu_chunks.append(chunk)
                        G = torch.cat(G_gpu_chunks, dim=0)
                        del G_gpu_chunks
                    else:
                        G = G.to(self.device)
                    
                    r = r.to(self.device)
                    print(f"数据成功移动到GPU")
                except torch.cuda.OutOfMemoryError:
                    print("GPU内存不足，将在CPU上进行计算")
                    self.device = torch.device('cpu')
            
            if torch.cuda.is_available():
                print(f"GPU内存使用: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
            
            return G, r
            
        except Exception as e:
            print(f"加载GradMatch数据时出错: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def run_hvp_decomposition(self, 
                            validation_dataloader: torch.utils.data.DataLoader,
                            G,
                            r: torch.Tensor,
                            damping: float = 1e-4,
                            **kwargs) -> Dict[str, torch.Tensor]:
        """
        运行完整的HVP分解流程（接收外部提供的G和r）
        
        Args:
            validation_dataloader: 验证集数据加载器
            G: 参数梯度矩阵，维度为 d × k（可以是torch.Tensor或ChunkedMatrix）
            r: param_sum_minus_grad_sum向量
            damping: 阻尼参数
            **kwargs:
                ridge: 岭正则系数（默认 1e-2）
                normalize_columns: 是否按列范数归一化 G（默认 True）
                r_mode: r 的尺度模式（默认 'mean'）
            
        Returns:
            包含分解结果的字典
        """
        print("=" * 50)
        print("开始HVP分解流程")
        print("=" * 50)
        
        # 确保数据在正确的设备上
        if hasattr(G, 'to'):
            G = G.to(self.device)
        else:
            # ChunkedMatrix对象，无需移动到设备
            print("使用分块矩阵，将在CPU上进行计算")
            self.device = torch.device('cpu')  # 强制使用CPU
        
        r = r.to(self.device)
        
        # 调用分解，按 r_mode 与 hvp_reduce 匹配尺度
        delta_theta, alpha = self.compute_hvp_decomposition_with_dataloader(
            validation_dataloader, G, r,
            damping=damping,
            ridge=kwargs.get('ridge', 1e-2),
            normalize_columns=kwargs.get('normalize_columns', True),
            r_mode=kwargs.get('r_mode', 'sum'),
            hvp_reduce=kwargs.get('hvp_reduce', None),
            weights=kwargs.get('weights', None)
        )
        
        # 返回结果
        results = {
            'delta_theta': delta_theta,
            'alpha': alpha,
            'G': G,
            'r': r
        }
        
        print("=" * 50)
        print("HVP分解完成")
        print(f"Δθ 范数: {torch.norm(delta_theta).item():.6f}")
        print(f"α 范数: {torch.norm(alpha).item():.6f}")
        print("=" * 50)
        
        return results
    
    def decompose_hvp(self, dataloader: torch.utils.data.DataLoader, 
                     num_components: int = 10, damping: float = 1e-4) -> Dict[str, torch.Tensor]:
        """
        对神经网络权重参数进行HVP分解
        
        Args:
            dataloader: 验证集数据加载器
            num_components: 分解的主成分数量
            damping: 阻尼参数
            
        Returns:
            包含特征值和特征向量的字典
        """
        print("开始HVP分解...")
        
        # 获取当前参数的梯度作为初始向量
        grads = self.compute_average_gradient(dataloader)
        
        eigenvalues = []
        eigenvectors = []
        
        # 使用幂方法计算主要特征值和特征向量
        for i in range(num_components):
            print(f"计算第 {i+1} 个主成分...")
            
            # 初始化随机向量
            v = torch.randn_like(grads)
            v = v / torch.norm(v)
            
            # 幂方法迭代
            for iteration in range(50):  # 最大50次迭代
                # 计算 H * v（使用验证集平均HVP）
                Hv = self.hvp(dataloader, v, damping)
                
                # 正交化（Gram-Schmidt过程）
                for j in range(len(eigenvectors)):
                    Hv = Hv - torch.sum(Hv * eigenvectors[j]) * eigenvectors[j]
                
                # 归一化
                eigenvalue = torch.norm(Hv)
                if eigenvalue > 1e-10:
                    v_new = Hv / eigenvalue
                else:
                    break
                
                # 检查收敛
                if torch.norm(v_new - v) < 1e-6:
                    break
                
                v = v_new
            
            eigenvalues.append(eigenvalue.item())
            eigenvectors.append(v.clone())
            
            print(f"特征值 {i+1}: {eigenvalue.item():.6f}")
        
        return {
            'eigenvalues': torch.tensor(eigenvalues),
            'eigenvectors': torch.stack(eigenvectors),
            'num_parameters': sum(p.numel() for p in self.get_model_parameters())
        }


def load_validation_dataloader(validset_path: str, batch_size: int = 32):
    """
    从保存的验证集文件加载验证集数据加载器
    
    Args:
        validset_path: 验证集文件路径
        batch_size: 批次大小
        
    Returns:
        验证集数据加载器
    """
    try:
        # 加载保存的验证集，使用 weights_only=False 因为需要加载数据集对象
        validset = torch.load(validset_path, map_location='cpu', weights_only=False)
        print(f"成功加载验证集，样本数量: {len(validset)}")
        
        # 创建数据加载器
        val_dataloader = torch.utils.data.DataLoader(
            validset, 
            batch_size=batch_size, 
            shuffle=False,
            drop_last=False
        )
        
        return val_dataloader
        
    except Exception as e:
        print(f"加载验证集时出错: {e}")
        raise


def main():
    """主函数，演示HVP分解的使用"""
    
    # 设置参数
    model_path = r"C:\Users\14159\Desktop\初步代码结果\cords\results\SL\cifar10\GradMatchPB\ResNet18\0.1\1\1\model.pt"
    validset_path = r"C:\Users\14159\Desktop\初步代码结果\cords\results\SL\cifar10\GradMatchPB\ResNet18\0.1\1\1\validset.pt"
    gradmatch_dir = r"C:\Users\14159\Desktop\初步代码结果\cords\gradmatch_results"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    try:
        # 创建HVP分解器
        hvp_decomposer = HVPDecomposition(model_path, device)
        
        # 加载真实的验证集数据
        val_dataloader = load_validation_dataloader(validset_path, batch_size=32)
        
        # 运行HVP分解
        G, r = hvp_decomposer.load_gradmatch_data(gradmatch_dir)
        results = hvp_decomposer.run_hvp_decomposition(
            val_dataloader, G, r, damping=1e-4
        )
        
        # 测试共轭梯度法
        print("\n测试共轭梯度法...")
        test_vector = torch.randn_like(results['r'])
        cg_result = hvp_decomposer.conjugate_gradient(
            val_dataloader, test_vector, max_iter=50, damping=1e-4
        )
        print(f"共轭梯度法结果范数: {torch.norm(cg_result).item():.6f}")
        
        # 保存结果
        output_dir = os.path.join(gradmatch_dir, "hvp_results")
        os.makedirs(output_dir, exist_ok=True)
        
        torch.save(results['delta_theta'], os.path.join(output_dir, "delta_theta.pt"))
        torch.save(results['alpha'], os.path.join(output_dir, "alpha.pt"))
        
        print(f"结果已保存到: {output_dir}")
        
    except Exception as e:
        print(f"运行过程中出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
