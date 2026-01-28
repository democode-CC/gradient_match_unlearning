import torch
from cords.utils.models.resnet164 import ResNet_Cifar, BasicBlock

# 测试模型加载
model_path = r"C:\Users\14159\Desktop\初步代码结果\cords\results\SL\cifar10\GradMatchPB\ResNet18\0.1\1\1\model_checkpoint.pth"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

try:
    # 加载检查点
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    print("检查点加载成功")
    
    # 创建模型
    model = ResNet_Cifar(BasicBlock, [2, 2, 2, 2], num_classes=10)
    print("模型创建成功")
    
    # 加载状态字典
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
        print("状态字典加载成功")
    else:
        model.load_state_dict(checkpoint)
        print("直接加载状态字典成功")
        
    model.to(device)
    model.eval()
    print(f"模型已成功加载到 {device}")
    
    # 测试模型前向传播
    test_input = torch.randn(1, 3, 32, 32).to(device)
    with torch.no_grad():
        output = model(test_input)
    print(f"模型输出形状: {output.shape}")
    
except Exception as e:
    print(f"错误: {e}")