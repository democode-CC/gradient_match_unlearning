# Parameter Gradient Recording Configuration for MNIST
# This configuration enables detailed parameter gradient recording for each data index

config = dict(
    setting="SL",
    is_reg=False,
    
    dataset=dict(
        name="mnist",
        datadir="../data",
        feature="dss",
        type="image"
    ),

    dataloader=dict(
        shuffle=True,
        batch_size=128,
        pin_memory=True
    ),

    model=dict(
        architecture='MnistNet',
        type='pre-defined',
        numclasses=10
    ),

    ckpt=dict(
        is_load=False,
        is_save=True,
        dir='results/',
        save_every=20
    ),

    loss=dict(
        type='CrossEntropyLoss',
        use_sigmoid=False
    ),

    optimizer=dict(
        type="sgd",
        momentum=0.9,
        lr=0.05,
        weight_decay=5e-4,
        nesterov=True
    ),

    scheduler=dict(
        type="cosine_annealing",
        T_max=200,
        stepsize=20,
        gamma=0.1
    ),

    dss_args=dict(
        type="ParameterGradient",  # 使用参数梯度记录版本
        fraction=0.02,  # 较小的fraction以减少计算量
        select_every=1,
        lam=0,
        selection_type='PerClass',
        v1=True,
        eps=1e-4,
        valid=True,
        
        # 参数梯度记录配置
        record_parameter_gradients=True,  # 启用参数梯度记录
        parameter_results_dir='gradmatch_results0',  # 结果保存目录
        save_full_gradients=True,  # 保存完整梯度向量
        results_dir='gradmatch_results0'
    ),

    train_args=dict(
        num_epochs=10,  # 较少的epoch用于测试
        device="cuda",
        print_every=2,
        run=0,
        wandb=False,
        print_args=["trn_loss", "trn_acc", "val_loss", "val_acc", "tst_loss", "tst_acc", "time"]
    )
)