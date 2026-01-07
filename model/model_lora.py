import torch
from torch import optim, nn


# 定义Lora网络结构
class LoRA(nn.Module):
    def __init__(self, in_features, out_features, rank):
        super().__init__()
        self.rank = rank  # LoRA的秩（rank），控制低秩矩阵的大小
        self.A = nn.Linear(in_features, rank, bias=False)  # 低秩矩阵A
        self.B = nn.Linear(rank, out_features, bias=False)  # 低秩矩阵B
        # 矩阵A高斯初始化
        self.A.weight.data.normal_(mean=0.0, std=0.02)
        # 矩阵B全0初始化
        self.B.weight.data.zero_()

    def forward(self, x):
        return self.B(self.A(x))


def apply_lora(model, rank=8):
    for name, module in model.named_modules():
        #这个判断其实有点针对特定模型了，因为在这里我只针对线性层且输入输出维度相等的层加了lora，就是Q,K,V以及最后concat经过的O矩阵
        if isinstance(module, nn.Linear) and module.weight.shape[0] == module.weight.shape[1]:
            lora = LoRA(module.weight.shape[0], module.weight.shape[1], rank=rank).to(model.device)
            #给对应的module添加lora属性
            setattr(module, "lora", lora)
            original_forward = module.forward

            # 显式绑定,因为这里的函数是在循环里定义的，如果不用显式绑定吗，
            # 那么循环结束的时候，所有的module.forward都会指向最后一个forward_with_lora函数
            #这里这么写的话因为layer1和layer2是显式传入的，所以forward_with_lora也是不同的
            def forward_with_lora(x, layer1=original_forward, layer2=lora):
                return layer1(x) + layer2(x)

            module.forward = forward_with_lora

#这段没有合并参数，只是把lora参数保存到文件中，然后加载
def load_lora(model, path):
    state_dict = torch.load(path, map_location=model.device)
    
    # 兼容DDP训练保存的权重（带有module.前缀），去除前缀以匹配当前模型
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    state_dict = new_state_dict

    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            lora_state = {k.replace(f'{name}.lora.', ''): v for k, v in state_dict.items() if f'{name}.lora.' in k}
            module.lora.load_state_dict(lora_state)
            
def merge_lora(model, path):
    state_dict = torch.load(path, map_location=model.device)
    # 移除可能的module前缀，确保key与模型层级名称一致
    state_dict = {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            key_A = f"{name}.lora.A.weight"
            key_B = f"{name}.lora.B.weight"
            if key_A in state_dict and key_B in state_dict:
                # 直接合并权重: W_new = W_old + B @ A
                module.weight.data += state_dict[key_B] @ state_dict[key_A]

def save_lora(model, path):
    state_dict = {}
    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            lora_state = {f'{name}.lora.{k}': v for k, v in module.lora.state_dict().items()}
            state_dict.update(lora_state)
    torch.save(state_dict, path)
