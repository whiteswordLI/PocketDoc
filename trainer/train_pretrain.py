import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import time
import warnings
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_minimind import MiniMindConfig
from dataset.lm_dataset import PretrainDataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler

warnings.filterwarnings('ignore')

#标准的train_epoch函数
def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    #初始化一个交叉熵函数，reduction设为'none'就是保留一个Batch里所有样本的Loss而非计算平均loss
    #redction->归约
    loss_fct = nn.CrossEntropyLoss(reduction='none')
    start_time = time.time()
    #enumerate函数用于将一个可遍历的数据对象(如列表、元组或字符串)组合为一个索引序列，同时列出数据和数据下标，一般用在for循环当中。
    #这里enumerate的start参数指定从start_step + 1开始计数
    #同时loader被的写法模式匹配拆解，enumerate里面就变成(编号, (X, Y, loss_mask))
    #和左边一一对应上了
    #loss_mask:因为不同长度的句子为了对齐存在padding，同时有时候输入是包含问题的
    #因此需要对这些不需要学的东西进行mask
    for step, (X, Y, loss_mask) in enumerate(loader, start=start_step + 1):
        X = X.to(args.device)
        Y = Y.to(args.device)
        loss_mask = loss_mask.to(args.device)
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
        #optimizer是优化器对象，这个里面是adamW
        #这个地方能成功定义的原因在于，if __name__ == "__main__": 里面定义了optimizer
        #和c++不同的是，只要在同一个文件里，只有class、def才是封闭的
        # 其他if、for、with等都不是封闭的,也就是说，在里面写的命名的内容都算是当前作用域的全局变量
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        with autocast_ctx:
            #前向传播一次
            res = model(X)
            #计算交叉熵损失，假设预测值logits的shape是(b,l,v)
            #标签Y的shape是(b,l)，loss_mask的shape是(b,l)
            #这里res被review了一下，变成了(b*l,v)
            #Y变成了(b*l)
            #loss算出来是(b*l)，还原成(b,l)
            loss = loss_fct(
                res.logits.view(-1, res.logits.size(-1)),
                Y.view(-1)
            ).view(Y.size())
            #点乘，其实就是mask为0的位置loss变0
            loss = (loss * loss_mask).sum() / loss_mask.sum()
            #这里应该是模型前向传播会存进去的，MoE损失
            loss += res.aux_loss

            loss = loss / args.accumulation_steps
        #如果模型用的是float16，可能会梯度很小导致被忽略，这里通过scaler进行放大然后计算梯度
        #这里的梯度计算loss.backward()完以后自动贴到了model.layer.weight.grad上
        scaler.scale(loss).backward()
        #如果到了该更新的步数
        if (step + 1) % args.accumulation_steps == 0:
             #然后optimizer初始化的时候是塞了model.parameters()进去的，所以这里塞optimizer就可以
            scaler.unscale_(optimizer)
            #这里是按范数裁剪，计算整个范围的范数长度然后计算缩放比例，把整体范数长度缩放到grad_clip以内
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            #混合精度的优化器更新，通过优化器去修改模型参数，这里由于用了scaler要这么写，检查其中的梯度是否存在无效
            #如果有Inf or NaN就跳过这次更新
            scaler.step(optimizer)
            #scaler自行更新缩放大小
            scaler.update()
            #清空梯度，直接把梯度置为None可以节省一点内存
            optimizer.zero_grad(set_to_none=True)
            #释放显存
            torch.cuda.empty_cache()

        #每隔log_interval或最后一步打印一次日志
        if step % args.log_interval == 0 or step == iters - 1:
            spend_time = time.time() - start_time
            #steps的梯度之和
            current_loss = loss.item() * args.accumulation_steps
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / (step + 1) * iters // 60 - spend_time // 60
            
            Logger(f'Epoch:[{epoch+1}/{args.epochs}]({step}/{iters}) loss:{current_loss:.6f} lr:{current_lr:.12f} epoch_Time:{eta_min}min:')
            #记录到wandb，炼丹神器
            if wandb: wandb.log({"loss": current_loss, "lr": current_lr, "epoch_Time": eta_min})

        #存储模型，is_main_process():保证分布式只有一个进程会存储模型，避免冲突
        if (step % args.save_interval == 0 or step == iters - 1) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            #如果用DDP包装过得多卡，就要取module
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                state_dict = model.module.state_dict()
            else:
                state_dict = model.state_dict()
            #存成半精度的权重文件，节省空间
            state_dict = {k: v.half().cpu() for k, v in state_dict.items()}
            #这个存的是模型权重，存的内容是不能续训的
            torch.save(state_dict, ckp)
            #自定义的函数，存了很多其他参数，可以用来续训
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')
            model.train()
            del state_dict

        del X, Y, loss_mask, res, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind Pretraining")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='pretrain', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数（建议1轮zero或2-6轮充分训练）")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="初始学习率")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=1, help="数据加载线程数")
    #梯度累计，当gpu不够用的时候，跑8次小batch再更新一次参数，相当于一个batch_size = 8 * batch_size
    parser.add_argument("--accumulation_steps", type=int, default=8, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=100, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=512, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=512, type=int, help="训练的最大截断长度")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument("--data_path", type=str, default="../dataset/pretrain_hq.jsonl", help="预训练数据路径")
    parser.add_argument('--from_weight', default='none', type=str, help="基于哪个权重训练，为none则从头开始")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Pretrain", help="wandb项目名")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    #这个地方根据init_distributed_mode()的内容去对线程号进行修改，分配到对应的卡
    local_rank = init_distributed_mode()
    #dist.is_initialized()查看之前是否启用了init_process_group
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    #如果是恢复训练的话就读取一下之前的权重
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None
    
    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    #如果是cpu就不采用上下文管理，否则
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. 配wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"MiniMind-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. 定义模型、数据、优化器 ==========
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    #分布式数据采样器，把train_ds按照卡数分到不同的进程里
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    #相当于一个float16才启动的自动放大器
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    # ========== 6. 从ckp恢复状态 ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
    
    # ========== 7. DDP包模型 ==========
    if dist.is_initialized():
        #忽略列表，在分布式训练的时候不需要同步这些参数，每个进程独立
        model._ddp_params_and_buffers_to_ignore = {"freqs_cos", "freqs_sin"}
        #把模型包装成DDP
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # ========== 8. 开始训练 ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        if epoch == start_epoch and start_step > 0: # 第一个epoch且存在检查点，是的如果是恢复训练，从检查点开始就要跳批次
            batch_sampler = SkipBatchSampler(train_sampler or range(len(train_ds)), args.batch_size, start_step + 1)
            loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
            train_epoch(epoch, loader, len(loader) + start_step + 1, start_step, wandb)
        else: # 默认从头开始
            loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=(train_sampler is None), sampler=train_sampler, num_workers=args.num_workers, pin_memory=True)
            train_epoch(epoch, loader, len(loader), 0, wandb)
