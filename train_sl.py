import logging
import wandb
import os
import os.path as osp
import sys
import time
import torch
import math
import numpy as np
import torch.nn as nn
import torch.optim as optim
from ray import tune
from cords.selectionstrategies.helpers.ssl_lib.param_scheduler import scheduler as step_scheduler
from cords.utils.data.data_utils import WeightedSubset
from cords.utils.data.dataloader.SL.adaptive import GLISTERDataLoader, AdaptiveRandomDataLoader, StochasticGreedyDataLoader,\
    CRAIGDataLoader, GradMatchDataLoader, RandomDataLoader, WeightedRandomDataLoader, MILODataLoader, SELCONDataLoader
from cords.utils.data.dataloader.SL.nonadaptive import FacLocDataLoader, MILOFixedDataLoader
from cords.utils.data.datasets.SL import gen_dataset
from cords.utils.models import *
from cords.utils.data.data_utils.collate import *
import pickle
from datetime import datetime

class TrainClassifier:
    def __init__(self, config_file_data):
        self.cfg = config_file_data
        results_dir = osp.abspath(osp.expanduser(self.cfg.train_args.results_dir))
        
        if self.cfg.dss_args.type in ['StochasticGreedyExploration', 'WeightedRandomExploration', 'SGE', 'WRE']:
            subset_selection_name = self.cfg.dss_args.type + "_" + self.cfg.dss_args.submod_function + "_" + str(self.cfg.dss_args.kw)
        elif self.cfg.dss_args.type in ['MILO']:
            subset_selection_name = self.cfg.dss_args.type + "_" + self.cfg.dss_args.submod_function + "_" + str(self.cfg.dss_args.gc_ratio) + "_" + str(self.cfg.dss_args.kw)
        else:
            subset_selection_name = self.cfg.dss_args.type
            
        all_logs_dir = os.path.join(results_dir, 
                                    self.cfg.setting,
                                    self.cfg.dataset.name,
                                    subset_selection_name,
                                    self.cfg.model.architecture,
                                    str(self.cfg.dss_args.fraction),
                                    str(self.cfg.dss_args.select_every),
                                    str(self.cfg.train_args.run))

        os.makedirs(all_logs_dir, exist_ok=True)
        # setup logger
        plain_formatter = logging.Formatter("[%(asctime)s] %(name)s %(levelname)s: %(message)s",
                                            datefmt="%m/%d %H:%M:%S")
        now = datetime.now()
        current_time = now.strftime("%y/%m/%d %H:%M:%S")
        self.logger = logging.getLogger(__name__+"  " + current_time)
        self.logger.setLevel(logging.INFO)
        s_handler = logging.StreamHandler(stream=sys.stdout)
        s_handler.setFormatter(plain_formatter)
        s_handler.setLevel(logging.INFO)
        self.logger.addHandler(s_handler)
        f_handler = logging.FileHandler(os.path.join(all_logs_dir, self.cfg.dataset.name + "_" +
                                                     self.cfg.dss_args.type + ".log"), mode='w')
        f_handler.setFormatter(plain_formatter)
        f_handler.setLevel(logging.DEBUG)
        self.logger.addHandler(f_handler)
        self.logger.propagate = False

    
    """
    ############################## Loss Evaluation ##############################
    """

    def model_eval_loss(self, data_loader, model, criterion):
        total_loss = 0
        with torch.no_grad():
            for _, (inputs, targets) in enumerate(data_loader):
                inputs, targets = inputs.to(self.cfg.train_args.device), \
                                  targets.to(self.cfg.train_args.device, non_blocking=True)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                total_loss += loss.item()
        return total_loss

    """
    ############################## Model Creation ##############################
    """

    def create_model(self):
        if self.cfg.model.architecture == 'RegressionNet':
            model = RegressionNet(self.cfg.model.input_dim)
        elif self.cfg.model.architecture == 'ResNet18':
            model = ResNet18(self.cfg.model.numclasses)
            if self.cfg.dataset.name in ['cifar10', 'cifar100', 'tinyimagenet']:
                model.conv1 = nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
                model.maxpool = nn.Identity()
        elif self.cfg.model.architecture == 'ResNet101':
            model = ResNet101(self.cfg.model.numclasses)
            if self.cfg.dataset.name in ['cifar10', 'cifar100', 'tinyimagenet']:
                model.conv1 = nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
                model.maxpool = nn.Identity()
        elif self.cfg.model.architecture == 'MnistNet':
            model = MnistNet()
        elif self.cfg.model.architecture == 'ResNet164':
            model = ResNet164(self.cfg.model.numclasses)
        elif self.cfg.model.architecture == 'MobileNet':
            model = MobileNet(self.cfg.model.numclasses)
        elif self.cfg.model.architecture == 'MobileNetV2':
            model = MobileNetV2(self.cfg.model.numclasses)
        elif self.cfg.model.architecture == 'MobileNet2':
            model = MobileNet2(output_size=self.cfg.model.numclasses)
        elif self.cfg.model.architecture == 'HyperParamNet':
            model = HyperParamNet(self.cfg.model.l1, self.cfg.model.l2)
        elif self.cfg.model.architecture == 'ThreeLayerNet':
            model = ThreeLayerNet(self.cfg.model.input_dim, self.cfg.model.num_classes, self.cfg.model.h1, self.cfg.model.h2)
        elif self.cfg.model.architecture == 'LSTM':
            model = LSTMClassifier(self.cfg.model.numclasses, self.cfg.model.wordvec_dim, \
                 self.cfg.model.weight_path, self.cfg.model.num_layers, self.cfg.model.hidden_size)
        else:
            raise(NotImplementedError)
        model = model.to(self.cfg.train_args.device)
        return model

    """
    ############################## Loss Type, Optimizer and Learning Rate Scheduler ##############################
    """

    def loss_function(self):
        if self.cfg.loss.type == "CrossEntropyLoss":
            criterion = nn.CrossEntropyLoss()
            criterion_nored = nn.CrossEntropyLoss(reduction='none')
        elif self.cfg.loss.type == "MeanSquaredLoss":
            criterion = nn.MSELoss()
            criterion_nored = nn.MSELoss(reduction='none')
        return criterion, criterion_nored

    def optimizer_with_scheduler(self, model):
        if self.cfg.optimizer.type == 'sgd':
            if ('ResNet' in self.cfg.model.architecture) and ('lr1' in self.cfg.optimizer.keys()) and ('lr2' in self.cfg.optimizer.keys()) and ('lr3' in self.cfg.optimizer.keys()):
                optimizer = optim.SGD( [{"params": model.linear.parameters(), "lr": self.cfg.optimizer.lr1},
                                        {"params": model.layer4.parameters(), "lr": self.cfg.optimizer.lr2},
                                        {"params": model.layer3.parameters(), "lr": self.cfg.optimizer.lr2},
                                        {"params": model.layer2.parameters(), "lr": self.cfg.optimizer.lr2},
                                        {"params": model.layer1.parameters(), "lr": self.cfg.optimizer.lr2},
                                        {"params": model.conv1.parameters(), "lr": self.cfg.optimizer.lr3}],
                                    lr=self.cfg.optimizer.lr,
                                    momentum=self.cfg.optimizer.momentum,
                                    weight_decay=self.cfg.optimizer.weight_decay,
                                    nesterov=self.cfg.optimizer.nesterov)
            else:
                optimizer = optim.SGD(model.parameters(),
                                    lr=self.cfg.optimizer.lr,
                                    momentum=self.cfg.optimizer.momentum,
                                    weight_decay=self.cfg.optimizer.weight_decay,
                                    nesterov=self.cfg.optimizer.nesterov)
        elif self.cfg.optimizer.type == "adam":
            optimizer = optim.Adam(model.parameters(), lr=self.cfg.optimizer.lr, weight_decay=self.cfg.optimizer.weight_decay)
        elif self.cfg.optimizer.type == "rmsprop":
            optimizer = optim.RMSprop(model.parameters(), lr=self.cfg.optimizer.lr)

        if self.cfg.scheduler.type == 'cosine_annealing':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                                   T_max=self.cfg.scheduler.T_max)
        elif self.cfg.scheduler.type == 'cosine_annealing_WS':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer,
                                                                   T_0=self.cfg.scheduler.T_0,
                                                                   T_mult=self.cfg.scheduler.T_mult)
        elif self.cfg.scheduler.type == 'linear_decay':
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 
                                                        step_size=self.cfg.scheduler.stepsize, 
                                                        gamma=self.cfg.scheduler.gamma)
        elif self.cfg.scheduler.type == 'multistep':    
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=self.cfg.scheduler.milestones,
                                                             gamma=self.cfg.scheduler.gamma)
        elif self.cfg.scheduler.type == 'cosine_annealing_step':
            scheduler = step_scheduler.CosineAnnealingLR(optimizer, max_iteration=self.cfg.scheduler.max_steps)
        else:
            scheduler = None
        return optimizer, scheduler

    @staticmethod
    def generate_cumulative_timing(mod_timing):
        tmp = 0
        mod_cum_timing = np.zeros(len(mod_timing))
        for i in range(len(mod_timing)):
            tmp += mod_timing[i]
            mod_cum_timing[i] = tmp
        return mod_cum_timing

    @staticmethod
    def save_ckpt(state, ckpt_path):
        torch.save(state, ckpt_path)

    @staticmethod
    def load_ckpt(ckpt_path, model, optimizer):
        checkpoint = torch.load(ckpt_path)
        start_epoch = checkpoint['epoch']
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        loss = checkpoint['loss']
        metrics = checkpoint['metrics']
        return start_epoch, model, optimizer, loss, metrics

    def count_pkl(self, path):
        if not osp.exists(path):
            return -1
        return_val = 0
        file = open(path, 'rb')
        while(True):
            try:
                _ = pickle.load(file)
                return_val += 1
            except EOFError:
                break
        file.close()
        return return_val

    def train(self, **kwargs):
        """
        ###################### 通用训练循环，支持多种数据选择策略 ######################
        
        这个方法实现了一个完整的深度学习训练流程，支持多种数据选择策略来提高训练效率。
        主要功能包括：数据集加载、模型创建、优化器配置、自适应数据加载器创建和训练循环。
        
        参数:
            **kwargs: 可选的关键字参数，可以包含预定义的数据集
                - trainset: 训练数据集
                - validset: 验证数据集  
                - testset: 测试数据集
                - num_cls: 类别数量
        
        返回:
            tuple: (训练准确率列表, 验证准确率列表, 测试准确率列表, 最佳准确率列表, 时间记录列表)
        """
        
        # ==================== 第一部分：数据集加载和预处理 ====================
        logger = self.logger  # 获取日志记录器
        
        # 检查是否通过参数传入了预定义的数据集
        if ('trainset' in kwargs) and ('validset' in kwargs) and ('testset' in kwargs) and ('num_cls' in kwargs):
            # 如果传入了预定义数据集，直接使用
            trainset, validset, testset, num_cls = kwargs['trainset'], kwargs['validset'], kwargs['testset'], kwargs['num_cls']
        else:
            # 否则根据配置文件生成数据集
            if self.cfg.dataset.feature == 'classimb':
                # 处理类别不平衡数据集
                trainset, validset, testset, num_cls = gen_dataset(
                    self.cfg.dataset.datadir,           # 数据目录
                    self.cfg.dataset.name,              # 数据集名称
                    self.cfg.dataset.feature,           # 数据集特征类型
                    classimb_ratio=self.cfg.dataset.classimb_ratio,  # 类别不平衡比例
                    dataset=self.cfg.dataset
                )
            else:
                # 处理普通数据集
                trainset, validset, testset, num_cls = gen_dataset(
                    self.cfg.dataset.datadir,
                    self.cfg.dataset.name,
                    self.cfg.dataset.feature, 
                    dataset=self.cfg.dataset
                )

        # ==================== 第二部分：数据加载器配置 ====================
        # 设置批次大小（训练、验证、测试使用相同的批次大小）
        trn_batch_size = self.cfg.dataloader.batch_size
        val_batch_size = self.cfg.dataloader.batch_size
        tst_batch_size = self.cfg.dataloader.batch_size

        # 初始化批次采样器和drop_last标志
        batch_sampler = lambda _, __ : None  # 默认不使用特殊采样器
        drop_last = False  # 默认不丢弃最后一个不完整的批次
        
        # 为SELCON策略配置特殊的批次采样器
        if self.cfg.dss_args.type in ['SELCON']:
            drop_last = True  # SELCON策略需要丢弃最后一个不完整批次
            # 确保数据集名称符合SELCON的要求
            assert(self.cfg.dataset.name in ['LawSchool_selcon', 'Community_Crime'])
            
            # 根据配置选择顺序或随机批次采样器
            if self.cfg.dss_arg.batch_sampler == 'sequential':
                batch_sampler = lambda dataset, bs : torch.utils.data.BatchSampler(
                    torch.utils.data.SequentialSampler(dataset), batch_size=bs, drop_last=True
                )   # 顺序采样
            elif self.cfg.dss_arg.batch_sampler == 'random':
                batch_sampler = lambda dataset, bs : torch.utils.data.BatchSampler(
                    torch.utils.data.RandomSampler(dataset), batch_size=bs, drop_last=True
                )   # 随机采样

        # 处理特殊情况：sst2_facloc数据集的FacLoc策略
        if (self.cfg.dataset.name == "sst2_facloc" and 
            self.count_pkl(self.cfg.dataset.ss_path) == 1 and 
            self.cfg.dss_args.type == 'FacLoc'):
            # 如果只有一个pickle文件，将FacLoc策略改为Full策略
            self.cfg.dss_args.type = 'Full'
            # 加载预选择的样本索引
            file_ss = open(self.cfg.dataset.ss_path, 'rb')
            ss_indices = pickle.load(file_ss)
            file_ss.close()
            # 创建训练数据子集
            trainset = torch.utils.data.Subset(trainset, ss_indices)

        # 配置数据整理函数（collate function）
        if 'collate_fn' not in self.cfg.dataloader.keys():
            collate_fn = None  # 使用默认的数据整理函数
        else:
            collate_fn = self.cfg.dataloader.collate_fn  # 使用自定义的数据整理函数

        # ==================== 第三部分：创建标准数据加载器 ====================
        # 创建训练数据加载器
        trainloader = torch.utils.data.DataLoader(
            trainset, 
            batch_size=trn_batch_size, 
            sampler=batch_sampler(trainset, trn_batch_size),
            shuffle=False,      # 使用采样器时不能同时shuffle
            pin_memory=True,    # 将数据加载到固定内存中，加速GPU传输
            collate_fn=collate_fn, 
            drop_last=drop_last
        )

        # 创建验证数据加载器
        valloader = torch.utils.data.DataLoader(
            validset, 
            batch_size=val_batch_size, 
            sampler=batch_sampler(validset, val_batch_size),
            shuffle=False, 
            pin_memory=True, 
            collate_fn=collate_fn, 
            drop_last=drop_last
        )

        # 创建测试数据加载器
        testloader = torch.utils.data.DataLoader(
            testset, 
            batch_size=tst_batch_size, 
            sampler=batch_sampler(testset, tst_batch_size),
            shuffle=False, 
            pin_memory=True, 
            collate_fn=collate_fn, 
            drop_last=drop_last
        )
        
        # 创建评估用的数据加载器（使用更大的批次大小以加速评估）
        train_eval_loader = torch.utils.data.DataLoader(
            trainset, 
            batch_size=trn_batch_size * 20,  # 评估时使用20倍的批次大小
            sampler=batch_sampler(trainset, trn_batch_size),
            shuffle=False, 
            pin_memory=True, 
            collate_fn=collate_fn, 
            drop_last=drop_last
        )

        val_eval_loader = torch.utils.data.DataLoader(
            validset, 
            batch_size=val_batch_size * 20, 
            sampler=batch_sampler(validset, val_batch_size),
            shuffle=False, 
            pin_memory=True, 
            collate_fn=collate_fn, 
            drop_last=drop_last
        )

        test_eval_loader = torch.utils.data.DataLoader(
            testset, 
            batch_size=tst_batch_size * 20, 
            sampler=batch_sampler(testset, tst_batch_size),
            shuffle=False, 
            pin_memory=True, 
            collate_fn=collate_fn, 
            drop_last=drop_last
        )

        # ==================== 第四部分：初始化训练指标记录列表 ====================
        substrn_losses = list()    # 子集训练损失记录
        trn_losses = list()        # 训练损失记录
        val_losses = list()        # 验证损失记录
        tst_losses = list()        # 测试损失记录
        subtrn_losses = list()     # 子训练损失记录
        timing = []                # 时间记录
        trn_acc = list()           # 训练准确率记录
        val_acc = list()           # 验证准确率记录
        tst_acc = list()           # 测试准确率记录
        best_acc = list()          # 最佳准确率记录
        curr_best_acc = 0          # 当前最佳准确率
        subtrn_acc = list()        # 子训练准确率记录

        # ==================== 第五部分：检查点文件配置 ====================
        # 获取检查点目录的绝对路径
        checkpoint_dir = osp.abspath(osp.expanduser(self.cfg.ckpt.dir))
        
        # 根据数据选择策略类型生成子集选择名称
        if self.cfg.dss_args.type in ['StochasticGreedyExploration', 'WeightedRandomExploration', 'SGE', 'WRE']:
            # 对于SGE和WRE策略，包含子模块函数和关键字参数
            subset_selection_name = (self.cfg.dss_args.type + "_" + 
                                   self.cfg.dss_args.submod_function + "_" + 
                                   str(self.cfg.dss_args.kw))
        elif self.cfg.dss_args.type in ['MILO']:
            # 对于MILO策略，包含子模块函数、梯度压缩比例和关键字参数
            subset_selection_name = (self.cfg.dss_args.type + "_" + 
                                   self.cfg.dss_args.submod_function + "_" + 
                                   str(self.cfg.dss_args.gc_ratio) + "_" + 
                                   str(self.cfg.dss_args.kw))
        else:
            # 其他策略直接使用策略类型名称
            subset_selection_name = self.cfg.dss_args.type
        
        # 构建完整的检查点目录路径
        ckpt_dir = os.path.join(
            checkpoint_dir, 
            self.cfg.setting,                    # 实验设置
            self.cfg.dataset.name,               # 数据集名称
            subset_selection_name,               # 子集选择策略名称
            self.cfg.model.architecture,         # 模型架构
            str(self.cfg.dss_args.fraction),     # 数据选择比例
            str(self.cfg.dss_args.select_every), # 选择频率
            str(self.cfg.train_args.run)         # 运行编号
        )
        
        # 设置检查点文件路径并创建目录
        checkpoint_path = os.path.join(ckpt_dir, 'model.pt')
        os.makedirs(ckpt_dir, exist_ok=True)
        
        # 保存当次训练使用的验证集
        validset_path = os.path.join(ckpt_dir, 'validset.pt')
        torch.save(validset, validset_path)
        logger.info(f"验证集已保存到: {validset_path}")
        logger.info(f"验证集大小: {len(validset)} 个样本")

        # ==================== 第六部分：模型创建和初始化 ====================
        # 创建模型实例
        model = self.create_model()
        
        # 如果启用了Weights & Biases监控，则监控模型
        if self.cfg.train_args.wandb:
            wandb.watch(model)

        # 设置初始检查点目录
        init_ckpt_dir = os.path.abspath(os.path.expanduser("checkpoints"))
        os.makedirs(init_ckpt_dir, exist_ok=True)
        
        # 根据模型配置生成模型名称
        model_name = ""
        for key in self.cfg.model.keys():
            # 排除包含路径分隔符的配置项
            if r"/" not in str(self.cfg.model[key]):
                model_name += (str(self.cfg.model[key]) + "_")

        # 移除末尾的下划线
        if model_name[-1] == "_":
            model_name = model_name[:-1]
            
        # 检查是否存在预训练模型
        init_model_path = os.path.join(init_ckpt_dir, model_name + ".pt")
        if not os.path.exists(init_model_path):
            # 如果不存在，保存初始模型状态
            ckpt_state = {'state_dict': model.state_dict()}
            self.save_ckpt(ckpt_state, init_model_path)
        else:
            # 如果存在，加载预训练模型
            checkpoint = torch.load(init_model_path)
            model.load_state_dict(checkpoint['state_dict'])

        # ==================== 第七部分：损失函数和优化器配置 ====================
        # 创建损失函数（带reduction和不带reduction两个版本）
        criterion, criterion_nored = self.loss_function()

        # 为余弦退火调度器配置最大步数
        if self.cfg.scheduler.type == "cosine_annealing_step":
            if self.cfg.dss_args.type == "Full":
                # 对于Full策略，使用完整数据集计算步数
                self.cfg.scheduler.max_steps = math.ceil(
                    len(list(dataloader.batch_sampler)) * self.cfg.train_args.num_epochs
                )
            else:
                # 对于其他策略，使用子集数据计算步数
                self.cfg.scheduler.max_steps = math.ceil(
                    len(list(dataloader.subset_loader.batch_sampler)) * self.cfg.train_args.num_epochs
                )

        # 创建优化器和学习率调度器
        optimizer, scheduler = self.optimizer_with_scheduler(model)

        # ==================== 第八部分：自定义数据加载器创建 ====================
        """
        根据配置的数据选择策略类型，创建相应的自适应数据加载器。
        每种策略都有其特定的参数配置和优化目标。
        """
        
        # 设置默认的数据整理函数
        if 'collate_fn' not in self.cfg.dss_args:
            self.cfg.dss_args.collate_fn = None

        # GradMatch策略：基于梯度匹配的数据选择
        if self.cfg.dss_args.type in ['GradMatch', 'GradMatchPB', 'GradMatch-Warm', 'GradMatchPB-Warm']:
            """
            GradMatch数据加载器配置：
            - 通过匹配训练数据和验证数据的梯度来选择最有价值的训练样本
            - 支持PerBatch和PerClass两种选择模式
            - 支持预热(Warm)版本，在训练初期使用全部数据
            """
            self.cfg.dss_args.model = model                        # 模型实例
            self.cfg.dss_args.loss = criterion_nored               # 不带reduction的损失函数
            self.cfg.dss_args.eta = self.cfg.optimizer.lr          # 学习率
            self.cfg.dss_args.num_classes = self.cfg.model.numclasses  # 类别数量
            self.cfg.dss_args.num_epochs = self.cfg.train_args.num_epochs  # 训练轮数
            self.cfg.dss_args.device = self.cfg.train_args.device  # 计算设备

            dataloader = GradMatchDataLoader(
                trainloader, valloader, self.cfg.dss_args, logger,
                batch_size=self.cfg.dataloader.batch_size,
                shuffle=self.cfg.dataloader.shuffle,
                pin_memory=self.cfg.dataloader.pin_memory,
                collate_fn=self.cfg.dss_args.collate_fn
            )

        # GLISTER策略：基于子模块优化的数据选择
        elif self.cfg.dss_args.type in ['GLISTER', 'GLISTER-Warm', 'GLISTERPB', 'GLISTERPB-Warm']:
            """
            GLISTER数据加载器配置：
            - 使用子模块函数优化来选择训练数据子集
            - 目标是最大化验证集上的性能
            - 支持多种子模块函数（如设施位置、图割等）
            """
            self.cfg.dss_args.model = model
            self.cfg.dss_args.loss = criterion_nored
            self.cfg.dss_args.eta = self.cfg.optimizer.lr
            self.cfg.dss_args.num_classes = self.cfg.model.numclasses
            self.cfg.dss_args.num_epochs = self.cfg.train_args.num_epochs
            self.cfg.dss_args.device = self.cfg.train_args.device
            
            dataloader = GLISTERDataLoader(
                trainloader, valloader, self.cfg.dss_args, logger,
                batch_size=self.cfg.dataloader.batch_size,
                shuffle=self.cfg.dataloader.shuffle,
                pin_memory=self.cfg.dataloader.pin_memory,
                collate_fn=self.cfg.dss_args.collate_fn
            )

        # CRAIG策略：基于核心集的数据选择
        elif self.cfg.dss_args.type in ['CRAIG', 'CRAIG-Warm', 'CRAIGPB', 'CRAIGPB-Warm']:
            """
            CRAIG数据加载器配置：
            - 通过构建核心集来选择代表性的训练样本
            - 使用梯度信息来衡量样本的重要性
            - 适用于大规模数据集的高效训练
            """
            self.cfg.dss_args.model = model
            self.cfg.dss_args.loss = criterion_nored
            self.cfg.dss_args.num_classes = self.cfg.model.numclasses
            self.cfg.dss_args.num_epochs = self.cfg.train_args.num_epochs
            self.cfg.dss_args.device = self.cfg.train_args.device

            dataloader = CRAIGDataLoader(
                trainloader, valloader, self.cfg.dss_args, logger,
                batch_size=self.cfg.dataloader.batch_size,
                shuffle=self.cfg.dataloader.shuffle,
                pin_memory=self.cfg.dataloader.pin_memory,
                collate_fn=self.cfg.dss_args.collate_fn
            )

        elif self.cfg.dss_args.type in ['Random', 'Random-Warm']:
            """
            ############################## Random Dataloader Additional Arguments ##############################
            """
            self.cfg.dss_args.device = self.cfg.train_args.device
            self.cfg.dss_args.num_epochs = self.cfg.train_args.num_epochs

            dataloader = RandomDataLoader(trainloader, self.cfg.dss_args, logger,
                                          batch_size=self.cfg.dataloader.batch_size,
                                          shuffle=self.cfg.dataloader.shuffle,
                                          pin_memory=self.cfg.dataloader.pin_memory, 
                                          collate_fn = self.cfg.dss_args.collate_fn)

        elif self.cfg.dss_args.type in ['AdaptiveRandom', 'AdaptiveRandom-Warm']:
            """
            ############################## AdaptiveRandom Dataloader Additional Arguments ##############################
            """
            self.cfg.dss_args.device = self.cfg.train_args.device
            self.cfg.dss_args.num_epochs = self.cfg.train_args.num_epochs

            dataloader = AdaptiveRandomDataLoader(trainloader, self.cfg.dss_args, logger,
                                            batch_size=self.cfg.dataloader.batch_size,
                                            shuffle=self.cfg.dataloader.shuffle,
                                            pin_memory=self.cfg.dataloader.pin_memory,
                                            collate_fn = self.cfg.dss_args.collate_fn)

        elif self.cfg.dss_args.type in ['MILOFixed', 'MILOFixed-Warm']:
            """
            ############################## MILOFixed Dataloader Additional Arguments ##############################
            """
            self.cfg.dss_args.device = self.cfg.train_args.device
            self.cfg.dss_args.num_epochs = self.cfg.train_args.num_epochs

            dataloader = MILOFixedDataLoader(trainloader, self.cfg.dss_args, logger,
                                          batch_size=self.cfg.dataloader.batch_size,
                                          shuffle=self.cfg.dataloader.shuffle,
                                          pin_memory=self.cfg.dataloader.pin_memory, 
                                          collate_fn = self.cfg.dss_args.collate_fn)

        elif self.cfg.dss_args.type in ['WeightedRandomExploration', 'WeightedRandomExploration-Warm', 'WRE', 'WRE-Warm']:
            """
            ############################## WeightedRandomDataloader Additional Arguments ##############################
            """
            self.cfg.dss_args.device = self.cfg.train_args.device
            self.cfg.dss_args.num_epochs = self.cfg.train_args.num_epochs

            dataloader = WeightedRandomDataLoader(trainloader, self.cfg.dss_args, logger,
                                            batch_size=self.cfg.dataloader.batch_size,
                                            shuffle=self.cfg.dataloader.shuffle,
                                            pin_memory=self.cfg.dataloader.pin_memory,
                                            collate_fn = self.cfg.dss_args.collate_fn)

        elif self.cfg.dss_args.type in ['StochasticGreedyExploration', 'StochasticGreedyExploration-Warm', 'SGE', 'SGE-Warm']:
            """
            ############################## StochasticGreedyDataloader Additional Arguments ##############################
            """
            self.cfg.dss_args.device = self.cfg.train_args.device
            self.cfg.dss_args.num_epochs = self.cfg.train_args.num_epochs

            dataloader = StochasticGreedyDataLoader(trainloader, self.cfg.dss_args, logger,
                                            batch_size=self.cfg.dataloader.batch_size,
                                            shuffle=self.cfg.dataloader.shuffle,
                                            pin_memory=self.cfg.dataloader.pin_memory,
                                            collate_fn = self.cfg.dss_args.collate_fn)

        elif self.cfg.dss_args.type in ['MILO']:
            """
            ############################## MILODataloader Additional Arguments ##############################
            """
            self.cfg.dss_args.device = self.cfg.train_args.device
            self.cfg.dss_args.num_epochs = self.cfg.train_args.num_epochs

            dataloader = MILODataLoader(trainloader, self.cfg.dss_args, logger,
                                            batch_size=self.cfg.dataloader.batch_size,
                                            shuffle=self.cfg.dataloader.shuffle,
                                            pin_memory=self.cfg.dataloader.pin_memory,
                                            collate_fn = self.cfg.dss_args.collate_fn)
        
        elif self.cfg.dss_args.type == 'FacLoc':
            """
            ############################## Facility Location Dataloader Additional Arguments ##############################
            """
            wt_trainset = WeightedSubset(trainset, list(range(len(trainset))), [1] * len(trainset))
            self.cfg.dss_args.device = self.cfg.train_args.device
            self.cfg.dss_args.model = model
            self.cfg.dss_args.data_type = self.cfg.dataset.type
            
            dataloader = FacLocDataLoader(trainloader, valloader, self.cfg.dss_args, logger, 
                                          batch_size=self.cfg.dataloader.batch_size,
                                          shuffle=self.cfg.dataloader.shuffle,
                                          pin_memory=self.cfg.dataloader.pin_memory, 
                                          collate_fn = self.cfg.dss_args.collate_fn)
        elif self.cfg.dss_args.type == 'Full':
            """
            ############################## Full Dataloader Additional Arguments ##############################
            """
            wt_trainset = WeightedSubset(trainset, list(range(len(trainset))), [1] * len(trainset))

            dataloader = torch.utils.data.DataLoader(wt_trainset,
                                                     batch_size=self.cfg.dataloader.batch_size,
                                                     shuffle=self.cfg.dataloader.shuffle,
                                                     pin_memory=self.cfg.dataloader.pin_memory,
                                                     collate_fn=self.cfg.dss_args.collate_fn)

        elif self.cfg.dss_args.type in ['SELCON']:
            """
            ############################## SELCON Dataloader Additional Arguments ##############################
            """
            self.cfg.dss_args.model = model
            self.cfg.dss_args.lr = self.cfg.optimizer.lr
            self.cfg.dss_args.loss = criterion_nored # doubt: or criterion
            self.cfg.dss_args.device = self.cfg.train_args.device
            self.cfg.dss_args.optimizer = optimizer
            self.cfg.dss_args.criterion = criterion
            self.cfg.dss_args.num_classes = self.cfg.model.numclasses
            self.cfg.dss_args.batch_size = self.cfg.dataloader.batch_size
            
            # todo: not done yet
            self.cfg.dss_args.delta = torch.tensor(self.cfg.dss_args.delta)
            # self.cfg.dss_args.linear_layer = self.cfg.dss_args.linear_layer # already there, check glister init
            self.cfg.dss_args.num_epochs = self.cfg.train_args.num_epochs
            
            dataloader = SELCONDataLoader(trainset, validset, trainloader, valloader, self.cfg.dss_args, logger,
                                           batch_size=self.cfg.dataloader.batch_size,
                                           shuffle=self.cfg.dataloader.shuffle,
                                           pin_memory=self.cfg.dataloader.pin_memory)

        else:
            raise NotImplementedError

        if self.cfg.dss_args.type in ['SELCON']:        
            is_selcon = True
        else:
            is_selcon = False


        """
        ################################################# Checkpoint Loading #################################################
        """

        if self.cfg.ckpt.is_load:
            start_epoch, model, optimizer, ckpt_loss, load_metrics = self.load_ckpt(checkpoint_path, model, optimizer)
            logger.info("Loading saved checkpoint model at epoch: {0:d}".format(start_epoch))
            for arg in load_metrics.keys():
                if arg == "val_loss":
                    val_losses = load_metrics['val_loss']
                if arg == "val_acc":
                    val_acc = load_metrics['val_acc']
                if arg == "tst_loss":
                    tst_losses = load_metrics['tst_loss']
                if arg == "tst_acc":
                    tst_acc = load_metrics['tst_acc']
                    best_acc = load_metrics['best_acc']
                if arg == "trn_loss":
                    trn_losses = load_metrics['trn_loss']
                if arg == "trn_acc":
                    trn_acc = load_metrics['trn_acc']
                if arg == "subtrn_loss":
                    subtrn_losses = load_metrics['subtrn_loss']
                if arg == "subtrn_acc":
                    subtrn_acc = load_metrics['subtrn_acc']
                if arg == "time":
                    timing = load_metrics['time']
        else:
            start_epoch = 0

        """
        ################################################# Training Loop #################################################
        """
        train_time = 0
        for epoch in range(start_epoch, self.cfg.train_args.num_epochs+1):
            """
            ################################################# Evaluation Loop #################################################
            """
            print_args = self.cfg.train_args.print_args
            if (epoch % self.cfg.train_args.print_every == 0) or (epoch == self.cfg.train_args.num_epochs) or (epoch == 0):
                trn_loss = 0
                trn_correct = 0
                trn_total = 0
                val_loss = 0
                val_correct = 0
                val_total = 0
                tst_correct = 0
                tst_total = 0
                tst_loss = 0
                model.eval()
                logger_dict = {}
                if ("trn_loss" in print_args) or ("trn_acc" in print_args):
                    samples=0
		            
                    with torch.no_grad():
                        for _, data in enumerate(train_eval_loader):
                            if is_selcon:
                                inputs, targets, _ = data
                            else:
                                inputs, targets = data

                            inputs, targets = inputs.to(self.cfg.train_args.device), \
                                              targets.to(self.cfg.train_args.device, non_blocking=True)
                            outputs = model(inputs)
                            loss = criterion(outputs, targets)
                            trn_loss += (loss.item() * train_eval_loader.batch_size)
                            samples += targets.shape[0]
                            if "trn_acc" in print_args:
                                if is_selcon: predicted = outputs
                                else: _, predicted = outputs.max(1)
                                trn_total += targets.size(0)
                                trn_correct += predicted.eq(targets).sum().item()
                        trn_loss = trn_loss/samples
                        trn_losses.append(trn_loss)
                        logger_dict['trn_loss'] = trn_loss
                    if "trn_acc" in print_args:
                        trn_acc.append(trn_correct / trn_total)
                        logger_dict['trn_acc'] = trn_correct / trn_total

                if ("val_loss" in print_args) or ("val_acc" in print_args):
                    samples =0
                    with torch.no_grad():
                        for _, data in enumerate(val_eval_loader):
                            if is_selcon:
                                inputs, targets, _ = data
                            else:
                                inputs, targets = data

                            inputs, targets = inputs.to(self.cfg.train_args.device), \
                                              targets.to(self.cfg.train_args.device, non_blocking=True)
                            outputs = model(inputs)
                            loss = criterion(outputs, targets)
                            val_loss += (loss.item() * val_eval_loader.batch_size)
                            samples += targets.shape[0]
                            if "val_acc" in print_args:
                                if is_selcon: predicted = outputs
                                else: _, predicted = outputs.max(1)
                                val_total += targets.size(0)
                                val_correct += predicted.eq(targets).sum().item()
                        val_loss = val_loss/samples
                        val_losses.append(val_loss)
                        logger_dict['val_loss'] = val_loss

                    if "val_acc" in print_args:
                        val_acc.append(val_correct / val_total)
                        logger_dict['val_acc'] = val_correct / val_total

                if ("tst_loss" in print_args) or ("tst_acc" in print_args):
                    samples =0
                    with torch.no_grad():
                        for _, data in enumerate(test_eval_loader):
                            if is_selcon:
                                inputs, targets, _ = data
                            else:
                                inputs, targets = data

                            inputs, targets = inputs.to(self.cfg.train_args.device), \
                                              targets.to(self.cfg.train_args.device, non_blocking=True)
                            outputs = model(inputs)
                            loss = criterion(outputs, targets)
                            tst_loss += (loss.item() * test_eval_loader.batch_size)
                            samples += targets.shape[0]
                            if "tst_acc" in print_args:
                                if is_selcon: predicted = outputs
                                else: _, predicted = outputs.max(1)
                                tst_total += targets.size(0)
                                tst_correct += predicted.eq(targets).sum().item()
                        tst_loss = tst_loss/samples
                        tst_losses.append(tst_loss)
                        logger_dict['tst_loss'] = tst_loss

                    if (tst_correct/tst_total) > curr_best_acc:
                        curr_best_acc = (tst_correct/tst_total)

                    if "tst_acc" in print_args:
                        tst_acc.append(tst_correct / tst_total)
                        best_acc.append(curr_best_acc)
                        logger_dict['tst_acc'] = tst_correct / tst_total
                        logger_dict['best_acc'] = curr_best_acc

                if "subtrn_acc" in print_args:
                    if epoch == 0:
                        subtrn_acc.append(0)
                        logger_dict['subtrn_acc'] = 0
                    else:    
                        subtrn_acc.append(subtrn_correct / subtrn_total)
                        logger_dict['subtrn_acc'] = subtrn_correct / subtrn_total

                if "subtrn_losses" in print_args:
                    if epoch == 0:
                        subtrn_losses.append(0)
                        logger_dict['subtrn_loss'] = 0
                    else: 
                        subtrn_losses.append(subtrn_loss)
                        logger_dict['subtrn_loss'] = subtrn_loss

                print_str = "Epoch: " + str(epoch)
                logger_dict['Epoch'] = epoch
                logger_dict['Time'] = train_time
                timing.append(train_time)
                
                if self.cfg.train_args.wandb:
                    wandb.log(logger_dict)

                """
                ################################################# Results Printing #################################################
                """

                for arg in print_args:
                    if arg == "val_loss":
                        print_str += " , " + "Validation Loss: " + str(val_losses[-1])

                    if arg == "val_acc":
                        print_str += " , " + "Validation Accuracy: " + str(val_acc[-1])

                    if arg == "tst_loss":
                        print_str += " , " + "Test Loss: " + str(tst_losses[-1])

                    if arg == "tst_acc":
                        print_str += " , " + "Test Accuracy: " + str(tst_acc[-1])
                        print_str += " , " + "Best Accuracy: " + str(best_acc[-1])

                    if arg == "trn_loss":
                        print_str += " , " + "Training Loss: " + str(trn_losses[-1])

                    if arg == "trn_acc":
                        print_str += " , " + "Training Accuracy: " + str(trn_acc[-1])

                    if arg == "subtrn_loss":
                        print_str += " , " + "Subset Loss: " + str(subtrn_losses[-1])

                    if arg == "subtrn_acc":
                        print_str += " , " + "Subset Accuracy: " + str(subtrn_acc[-1])

                    if arg == "time":
                        print_str += " , " + "Timing: " + str(timing[-1])

                # report metric to ray for hyperparameter optimization
                if 'report_tune' in self.cfg and self.cfg.report_tune and len(dataloader) and epoch > 0:
                    tune.report(mean_accuracy=np.array(val_acc).max())

                logger.info(print_str)

            subtrn_loss = 0
            subtrn_correct = 0
            subtrn_total = 0
            model.train()
            start_time = time.time()

            # 遍历数据加载器中的每个批次数据
            # dataloader 返回三元组：(输入数据, 目标标签, 样本权重)
            # 使用 enumerate 获取批次索引，但这里用 _ 忽略索引值

            ### ！！！这里就是我们算法的重点
            for batch_idx, (inputs, targets, weights) in enumerate(dataloader):
                # 将输入数据移动到指定的计算设备（CPU 或 GPU）
                inputs = inputs.to(self.cfg.train_args.device)
                
                # 将目标标签移动到指定设备，non_blocking=True 允许异步传输以提高效率
                targets = targets.to(self.cfg.train_args.device, non_blocking=True)
                
                # 将样本权重移动到指定设备
                weights = weights.to(self.cfg.train_args.device)
                
                # 清零优化器中所有参数的梯度，为当前批次的反向传播做准备
                optimizer.zero_grad()
                
                # 前向传播：将输入数据通过模型得到预测输出
                outputs = model(inputs)
                
                # 计算每个样本的损失值（不进行reduction，保持样本维度）
                # criterion_nored 是不带reduction的损失函数，返回每个样本的损失
                losses = criterion_nored(outputs, targets)
                
                # 计算加权损失：使用样本权重对损失进行加权平均
                # torch.dot 计算两个向量的点积
                # weights / (weights.sum()) 将权重归一化，确保权重和为1
                loss = torch.dot(losses, weights / (weights.sum()))
                
                # 反向传播：计算损失相对于模型参数的梯度
                loss.backward()

                # 梯度记录钩子（仅当子类启用时）
                try:
                    if hasattr(self, 'record_gradients') and getattr(self, 'enable_gradient_recording', False):
                        batch_indices_list = None
                        try:
                            batch_indices_list = getattr(dataloader, 'batch_wise_indices', None)
                        except Exception:
                            batch_indices_list = None
                        if batch_indices_list is None:
                            try:
                                batch_indices_list = list(dataloader.batch_sampler)
                            except Exception:
                                batch_indices_list = None

                        data_indices = []
                        if batch_indices_list is not None:
                            internal_idxs = batch_indices_list[batch_idx]
                            ds = dataloader.dataset
                            if hasattr(ds, 'indices'):
                                data_indices = [ds.indices[i] for i in internal_idxs]
                            else:
                                data_indices = list(internal_idxs)
                        else:
                            data_indices = list(range(targets.size(0)))

                        batch_acc_val = None
                        if not self.cfg.is_reg:
                            with torch.no_grad():
                                _, pred_tmp = outputs.max(1)
                                batch_acc_val = float(pred_tmp.eq(targets).sum().item() / targets.size(0))

                        self.record_gradients(model, epoch, batch_idx, data_indices, accuracy=batch_acc_val, budget=len(data_indices))
                except Exception:
                    pass
                
                # 累加当前批次的损失值，用于统计整个epoch的平均损失
                subtrn_loss += loss.item()
                
                # 执行优化步骤：根据计算出的梯度更新模型参数
                optimizer.step()
                
                # 如果使用余弦退火步进调度器，在每个批次后更新学习率
                if self.cfg.scheduler.type == "cosine_annealing_step":
                    scheduler.step()
                
                # 如果不是回归任务（即分类任务），计算准确率统计
                if not self.cfg.is_reg:
                    # 获取预测概率最大的类别作为预测结果
                    _, predicted = outputs.max(1)
                    
                    # 累加当前批次的样本总数
                    subtrn_total += targets.size(0)
                    
                    # 累加预测正确的样本数量
                    # predicted.eq(targets) 返回布尔张量，.sum().item() 统计True的数量
                    subtrn_correct += predicted.eq(targets).sum().item()
            
            # 计算当前epoch的训练时间
            epoch_time = time.time() - start_time
            
            # 如果调度器存在且不是余弦退火步进类型，在epoch结束后更新学习率
            if (scheduler is not None) and (self.cfg.scheduler.type != "cosine_annealing_step"):
                scheduler.step()
            
            # 注释掉的代码：原本用于记录每个epoch的时间
            # timing.append(epoch_time)
            
            # 累加总的训练时间
            train_time += epoch_time
            

            """
            ################################################# Checkpoint Saving #################################################
            """

            if ((epoch + 1) % self.cfg.ckpt.save_every == 0) and self.cfg.ckpt.is_save:

                metric_dict = {}

                for arg in print_args:
                    if arg == "val_loss":
                        metric_dict['val_loss'] = val_losses
                    if arg == "val_acc":
                        metric_dict['val_acc'] = val_acc
                    if arg == "tst_loss":
                        metric_dict['tst_loss'] = tst_losses
                    if arg == "tst_acc":
                        metric_dict['tst_acc'] = tst_acc
                        metric_dict['best_acc'] = best_acc
                    if arg == "trn_loss":
                        metric_dict['trn_loss'] = trn_losses
                    if arg == "trn_acc":
                        metric_dict['trn_acc'] = trn_acc
                    if arg == "subtrn_loss":
                        metric_dict['subtrn_loss'] = subtrn_losses
                    if arg == "subtrn_acc":
                        metric_dict['subtrn_acc'] = subtrn_acc
                    if arg == "time":
                        metric_dict['time'] = timing

                ckpt_state = {
                    'epoch': epoch + 1,
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'loss': self.loss_function(),
                    'metrics': metric_dict
                }

                # save checkpoint
                self.save_ckpt(ckpt_state, checkpoint_path)
                logger.info("Model checkpoint saved at epoch: {0:d}".format(epoch + 1))

        """
        ################################################# Results Summary #################################################
        """
        original_idxs = set([x for x in range(len(trainset))])
        encountered_idxs = []
        if self.cfg.dss_args.type != 'Full':
            for key in dataloader.selected_idxs.keys():
                encountered_idxs.extend(dataloader.selected_idxs[key])
            encountered_idxs = set(encountered_idxs)
            rem_idxs = original_idxs.difference(encountered_idxs)
            encountered_percentage = len(encountered_idxs)/len(original_idxs)

            logger.info("Selected Indices: ") 
            logger.info(dataloader.selected_idxs)
            logger.info("Percentages of data samples encountered during training: %.2f", encountered_percentage)
            logger.info("Not Selected Indices: ")
            logger.info(rem_idxs)

            if self.cfg.train_args.wandb:
                wandb.log({
                           "Data Samples Encountered(in %)": encountered_percentage
                           })
                           
        logger.info(self.cfg.dss_args.type + " Selection Run---------------------------------")
        logger.info("Final SubsetTrn: {0:f}".format(subtrn_loss))
        if "val_loss" in print_args:
            if "val_acc" in print_args:
                logger.info("Validation Loss: %.2f , Validation Accuracy: %.2f", val_loss, val_acc[-1])
            else:
                logger.info("Validation Loss: %.2f", val_loss)

        if "tst_loss" in print_args:
            if "tst_acc" in print_args:
                logger.info("Test Loss: %.2f, Test Accuracy: %.2f, Best Accuracy: %.2f", tst_loss, tst_acc[-1], best_acc[-1])
            else:
                logger.info("Test Data Loss: %f", tst_loss)
        logger.info('---------------------------------------------------------------------')
        logger.info(self.cfg.dss_args.type)
        logger.info('---------------------------------------------------------------------')

        """
        ################################################# Final Results Logging #################################################
        """

        if "val_acc" in print_args:
            val_str = "Validation Accuracy: "
            for val in val_acc:
                if val_str == "Validation Accuracy: ":
                    val_str = val_str + str(val)
                else:
                    val_str = val_str + " , " + str(val)
            logger.info(val_str)

        if "tst_acc" in print_args:
            tst_str = "Test Accuracy: "
            for tst in tst_acc:
                if tst_str == "Test Accuracy: ":
                    tst_str = tst_str + str(tst)
                else:
                    tst_str = tst_str + " , " + str(tst)
            logger.info(tst_str)

            tst_str = "Best Accuracy: "
            for tst in best_acc:
                if tst_str == "Best Accuracy: ":
                    tst_str = tst_str + str(tst)
                else:
                    tst_str = tst_str + " , " + str(tst)
            logger.info(tst_str)

        if "time" in print_args:
            time_str = "Time: "
            for t in timing:
                if time_str == "Time: ":
                    time_str = time_str + str(t)
                else:
                    time_str = time_str + " , " + str(t)
            logger.info(time_str)

        omp_timing = np.array(timing)
        # omp_cum_timing = list(self.generate_cumulative_timing(omp_timing))
        logger.info("Total time taken by %s = %.4f ", self.cfg.dss_args.type, omp_timing[-1])
        return trn_acc, val_acc, tst_acc, best_acc, omp_timing
