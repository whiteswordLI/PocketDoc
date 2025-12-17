# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘
#                                             MiniMind Config
# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘

from transformers import PretrainedConfig


class MiniMindConfig(PretrainedConfig):
    model_type = "minimind"
    def __init__(
            self,
            dropout: float = 0.0,
            bos_token_id: int = 1,
            eos_token_id: int = 2,
            hidden_act: str = 'silu',
            hidden_size: int = 512,
            intermediate_size: int = None,
            max_position_embeddings: int = 32768,
            num_attention_heads: int = 8,
            num_hidden_layers: int = 8,
            num_key_value_heads: int = 2,
            vocab_size: int = 6400,
            rms_norm_eps: float = 1e-05,
            rope_theta: int = 1000000.0,
            inference_rope_scaling: bool = False,
            flash_attn:bool = True,
            _attn: bool = True,
            ####################################################
            # Here are the specific configurations of MOE
            # When use_moe is false, the following is invalid
            ####################################################
            use_moe: bool = False,
            num_experts_per_tok: int = 2,
            n_routed_experts: int = 4,
            n_shared_experts: int = 1,
            scoring_func: str = 'softmax',
            aux_loss_alpha: float = 0.01,
            seq_aux: bool = True,
            norm_topk_prob: bool = True,
            **kwargs
    ):
        super().__init__(**kwargs)
        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling
        # 外推长度 = factor * original_max_position_embeddings = 32768
        self.rope_scaling = {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 2048,
            "attention_factor": 1.0,
            "type": "yarn"
        } if self.inference_rope_scaling else None
        self.flash_attn = flash_attn
        ####################################################
        # Here are the specific configurations of MOE
        # When use_moe is false, the following is invalid
        ####################################################
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok  # 每个token选择的专家数量
        self.n_routed_experts = n_routed_experts  # 总的专家数量
        self.n_shared_experts = n_shared_experts  # 共享专家
        self.scoring_func = scoring_func  # 评分函数，默认为'softmax'
        self.aux_loss_alpha = aux_loss_alpha  # 辅助损失的alpha参数
        self.seq_aux = seq_aux  # 是否在序列级别上计算辅助损失
        self.norm_topk_prob = norm_topk_prob  # 是否标准化top-k概率


# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘
#                                             MiniMind Model
# 📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘📘

import math
import torch
import torch.nn.init as init
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from typing import Optional, Tuple, List, Union
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

#RMSNorm和layernorm相比少了均值归一化
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        #rsqrt平方根的导数
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return self.weight * self._norm(x.float()).type_as(x)

#实现YaRN位置编码
def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6,
                         rope_scaling: Optional[dict] = None):
    #基础频率计算，算出\theta，同时算了0到end位置的频率，attn  factor默认为1.0,温度系数
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None:
        #设定rope_scaling参数，把rope_scaling中的参数取出来,如果没有就是括号后面的默认值
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        #当前长度超过了原始最大位置编码长度，进行YaRN缩放
        if end / orig_max > 1.0:
            # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp
            #定义一个反函数inv_dim，计算对应频率的维度位置,算出低频区高频区中频区两个分界点的位置
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            #生成一个ramp渐变系数条，左边部分是0，中间部分0-1，右边部分是1，中间部分=(当前位置-低频区分界点)/(高频区分界点-低频区分界点)
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)
            freqs = freqs * (1 - ramp + ramp / factor)

    t = torch.arange(end, device=freqs.device)
    #outer是外积，算出每个位置对应的频率
    freqs = torch.outer(t, freqs).float()
    #这里的cat涉及到后面的优化技巧
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin

#实际的位置编码函数运算，这里是计算q和k带旋转编码后的结果
def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    def rotate_half(x):
        #ellipsis语法[...., :],表示除了最后一个维度，其他维度都取，因此就是把最后一个维度切开,前后交换，并且后半截取负
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    #这里面的unsqueeze_dim是为了适应不同形状的q和k，一般是1，q和k的形状是(batch_size, seq_len, num_heads, head_dim)
    #cos和sin的形状是(seq_len, head_dim)，需要在第1维增加一个维度变成(seq_len, 1, head_dim)以便广播
    #根据广播机制，在不同张量做乘法的时候，二者会先进行向右对齐，即靠最右边进行对其，如果维度不够就在左边插入1维度，因此cos,sin会被扩展成(1，seq_len, 1, head_dim)
    #然后再进行乘法运算，两个张量乘法的要求是要么维度长度相同，要么其中一个是1
    #比如[B,L,num,C] * [L,1,C] -> [B,L,num,C]，在实际运算的时候会不断复制[L,1,C]变成[B,L,num,C]再做乘法
    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))
    return q_embed, k_embed

#GQA和MQA所需的，GQA:把Q分组，同一组的Q用同一套K和V，因此需要复制；MQA:极端情况的GQA，只有一组Q，都用同一套K和V
#这里的def写法，首先输入的x:这个意思是标注x的输入类型，但是不会强制检查和报错。->则是表明输出的内容
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim)
    )


class Attention(nn.Module):
    def __init__(self, args: MiniMindConfig):
        super().__init__()
        #如果num_key_value_heads没有指定，说明是MHA，否则就是GQA/MQA
        self.num_key_value_heads = args.num_attention_heads if args.num_key_value_heads is None else args.num_key_value_heads
        #要能被整除，否则不能正确分组
        assert args.num_attention_heads % self.num_key_value_heads == 0
        self.n_local_heads = args.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        #n_rep表示每个kv_head对应多少个q_head
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        #维度被头数均分乘多少维
        self.head_dim = args.hidden_size // args.num_attention_heads
        self.q_proj = nn.Linear(args.hidden_size, args.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        #这个是用来多头concat以后还原成原维度的线性变换矩阵
        self.o_proj = nn.Linear(args.num_attention_heads * self.head_dim, args.hidden_size, bias=False)
        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        #dropout:float概率
        self.dropout = args.dropout
        #查看pytorch版本是否支持flash attention，有的话就等于args.flash_attn，否则就是False
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and args.flash_attn
        # print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")

    def forward(self,
                x: torch.Tensor,
                position_embeddings: Tuple[torch.Tensor, torch.Tensor],  # 修改为接收cos和sin
                past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, #past_key_value实现缓存
                use_cache=False,
                attention_mask: Optional[torch.Tensor] = None):
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)

        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos[:seq_len], sin[:seq_len])

        # kv_cache实现,因为当前token还要看前面token的k和v，所以是拼接在后面
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None

        xq, xk, xv = (
            xq.transpose(1, 2),
            repeat_kv(xk, self.n_rep).transpose(1, 2),
            repeat_kv(xv, self.n_rep).transpose(1, 2)
        )
        # xq, xk, xv的形状都是(bsz, num_heads, seq_len, head_dim)，为了让每个头的进行独立并行计算所以要换维度
        
        #不带mask的flash attention
        if self.flash and seq_len > 1 and (attention_mask is None or torch.all(attention_mask == 1)):
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        #手算attention,这里的@或者torch.matmul是矩阵乘法，默认是只处理最后两个维度的
        else:
            #前面的[B,num_heads]被当成批次放着不动
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            #triu:保留上三角，diagonal=1表示主对角线以上一格开始保留，上面全是-inf,直接整个因果掩码，让当前token看不见后面
            scores = scores + torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=scores.device),
                diagonal=1
            ).unsqueeze(0).unsqueeze(0)  # scores+mask
            #每个token都是定长的，但是实际输入的长度可能不一样，所以要mask掉padding部分，比如可能一个短token，其后面的位置全是padding
            if attention_mask is not None:
                extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
                extended_attention_mask = (1.0 - extended_attention_mask) * -1e9
                scores = scores + extended_attention_mask
            #把score的类型强行转换为float32，防止数值不稳定，再转换成xq的数据类型
            #这里的数据类型应该默认是float16，但是softmax的时候可能会溢出，所以转换成float32再转回去
            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            scores = self.attn_dropout(scores)
            output = scores @ xv

        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv

#FFN但是这里是大模型标配的SwiGLU结构
#传统FFN就是放大维度以后然后过一个激活函数然后再还原维度
#这里是SwiGLU，放大维度的x和门控逐元素相乘然后过激活函数再还原
class FeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        if config.intermediate_size is None:
            #计算基础膨胀维度，这里的8/3是工业习惯，为了和传统FFN保持参数量大致持平
            intermediate_size = int(config.hidden_size * 8 / 3)
            #向上取整到64的倍数，保证能被矩阵优化
            config.intermediate_size = 64 * ((intermediate_size + 64 - 1) // 64)
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        #这个ACT2FN是一个字典，里面包含了各种激活函数，这里根据config.hidden_act取出来对应的函数
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.dropout(self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x)))


class MoEGate(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        #用前k个专家进行诊断
        self.top_k = config.num_experts_per_tok
        #专家池大小
        self.n_routed_experts = config.n_routed_experts
        #打分函数
        self.scoring_func = config.scoring_func
        #负载均衡损失的权重，这个是用来平衡模型训练的，因为有些专家可能被用的少，有些被用的多
        #所以需要加一个损失来平衡，这个alpha就是用来控制这个损失的权重
        self.alpha = config.aux_loss_alpha
        #是否在序列级别上计算负载均衡损失，True表示在序列级别上计算，False表示在token级别上计算
        self.seq_aux = config.seq_aux
        #topk的专家概率是否需要再次归一化
        self.norm_topk_prob = config.norm_topk_prob
        #门控维度
        self.gating_dim = config.hidden_size
        #门控网络的权重矩阵
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, self.gating_dim)))
        #init的时候初始化了的
        self.reset_parameters()

    #何凯明初始化，给门控网络的权重矩阵随机初始化
    def reset_parameters(self) -> None:
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        bsz, seq_len, h = hidden_states.shape
        hidden_states = hidden_states.view(-1, h)
        # hidden_states @ W^T = logits 的形状是(bsz*seq_len, n_experts)
        logits = F.linear(hidden_states, self.weight, None)
        if self.scoring_func == 'softmax':
            scores = logits.softmax(dim=-1)
        else:
            raise NotImplementedError(f'insupportable scoring function for MoE gating: {self.scoring_func}')

        #统计每个token的前k个专家的具体分数和下标，两个的形状都是[bsz*seq_len, k]
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)

        #再归一化
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator
        #计算负载均衡损失
        if self.training and self.alpha > 0.0:
            scores_for_aux = scores
            aux_topk = self.top_k
            #每个batch中，每个专家被用的次数
            topk_idx_for_aux_loss = topk_idx.view(bsz, -1)
   
            if self.seq_aux:
                scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)
                ce = torch.zeros(bsz, self.n_routed_experts, device=hidden_states.device)
                ce.scatter_add_(1, topk_idx_for_aux_loss,
                                torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device)).div_(
                    seq_len * aux_topk / self.n_routed_experts)
                aux_loss = (ce * scores_for_seq_aux.mean(dim=1)).sum(dim=1).mean() * self.alpha
            #batch均衡模式,不区分token属于哪句话，只看在哪个Batch里面，每个专家被用的次数
            else:
                #mask_ce的形状是[bsz*seq_len, n_experts]，表示每个token被top_k专家选中的情况
                #比如token0被专家0选中，那么mask_ce[0,0]=1，其他位置都是0
                mask_ce = F.one_hot(topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts)
                #ce的形状是[n_experts]，表示每个专家被用的次数
                #比如专家0被用的次数是50，那么ce[0]=50
                ce = mask_ce.float().mean(0)
                #PI的形状是[n_experts]，表示每个token被每个专家选中的概率
                Pi = scores_for_aux.mean(0)
                #fi的形状是[n_experts]，表示每个专家被用的次数
                fi = ce * self.n_routed_experts
                #mask_ce是筛了前k个专家后的结果，
                #loss越小说明越接近均匀分布，说明模型在均匀使用各个专家
                aux_loss = (Pi * fi).sum() * self.alpha
        else:
            aux_loss = 0
        return topk_idx, topk_weight, aux_loss

#最新的MoE视线有门控路由专家也有共享专家，这里实现了一个共享专家的MoE，其中包含了门控路由和共享专家
class MOEFeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.experts = nn.ModuleList([
            FeedForward(config)
            for _ in range(config.n_routed_experts)
        ])
        self.gate = MoEGate(config)
        if config.n_shared_experts > 0:
            self.shared_experts = nn.ModuleList([
                FeedForward(config)
                for _ in range(config.n_shared_experts)
            ])

    def forward(self, x):
        identity = x
        orig_shape = x.shape
        bsz, seq_len, _ = x.shape
        # 使用门控机制选择专家
        topk_idx, topk_weight, aux_loss = self.gate(x)
        x = x.view(-1, x.shape[-1])
        #把topk_idx展平，形状是[bsz*seq_len*k]，比如token0被专家0，2选中，那么flat_topk_idx[0]=1，flat_topk_idx[1]=2
        flat_topk_idx = topk_idx.view(-1)
        if self.training:
            #交织复制，把x复制config.num_experts_per_tok次，并且复制和repeat不一样，这个复制两次是这样的
            # [ Token A ]  <-- A 的第 1 份副本 (准备给第 1 个专家)
            # [ Token A ]  <-- A 的第 2 份副本 (准备给第 2 个专家)
            # [ Token B ]
            # [ Token B ]
            # [ Token C ]
            # [ Token C ]
            #x的形状是[B*seq,dim]
            x = x.repeat_interleave(self.config.num_experts_per_tok, dim=0)
            #x的形状是[B*seq*k,dim]
            #y和x形状相同但未初始化
            y = torch.empty_like(x, dtype=x.dtype)
            #这个y是存对应的token被对应的专家的输出的结果，比如token0被专家2选中，那么y[0]就是专家2处理token0后的输出
            #flat_topk_idx[0]=1，flat_topk_idx[1]=2，那么y[0]就是专家1处理token0后的输出，y[1]就是专家2处理token0后的输出,[bsz*seq_len*k]形状
            #也就是y是等于是[N,dim],而flat_topk_idx是一个[N]，然后去里面bool索引出对应的行号组成小Batch输入到expert中再输出填到原先对应的行号中
            for i, expert in enumerate(self.experts):
                y[flat_topk_idx == i] = expert(x[flat_topk_idx == i]).to(y.dtype)  # 确保类型一致
            #这里的*是解包，把shape给解成两个值，第一个view完y被修改为[B*seq,k,dim]，按概率权重输出一下
            y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
            y = y.view(*orig_shape)
        else:
            #推理的时候用更快的方式
            y = self.moe_infer(x, flat_topk_idx, topk_weight.view(-1, 1)).view(*orig_shape)
        #然后还要过一下共享专家
        if self.config.n_shared_experts > 0:
            for expert in self.shared_experts:
                y = y + expert(identity)
        self.aux_loss = aux_loss
        return y

    #不利于算梯度和并行，虽然很快，但不适合训练，所以只在推理时使用
    @torch.no_grad()
    def moe_infer(self, x, flat_expert_indices, flat_expert_weights):
        expert_cache = torch.zeros_like(x)
        #排序后的索引
        idxs = flat_expert_indices.argsort()
        tokens_per_expert = flat_expert_indices.bincount().cpu().numpy().cumsum(0)
        token_idxs = idxs // self.config.num_experts_per_tok
        # 当tokens_per_expert = [6, 15, 20, 26]，tokens_per_expert.shape[0]即为专家数量（此时为4）
        # 且token_idxs = [3, 7, 19, 21, 24, 25,  4,  5,  6, 10, 11, 12...] 时
        # 意味token_idxs[:6] -> [3, 7, 19, 21, 24, 25]这6个位置属于专家0处理的token（每个token有可能被多个专家处理，这取决于num_experts_per_tok）
        # 接下来9个位置token_idxs[6:15] -> [4,  5,  6, 10, 11, 12...]属于专家1处理的token...依此类推
        for i, end_idx in enumerate(tokens_per_expert):
            start_idx = 0 if i == 0 else tokens_per_expert[i - 1]
            if start_idx == end_idx:
                continue
            expert = self.experts[i]
            exp_token_idx = token_idxs[start_idx:end_idx]
            expert_tokens = x[exp_token_idx]
            expert_out = expert(expert_tokens).to(expert_cache.dtype)
            expert_out.mul_(flat_expert_weights[idxs[start_idx:end_idx]])
            expert_cache.scatter_add_(0, exp_token_idx.view(-1, 1).repeat(1, x.shape[-1]), expert_out)

        return expert_cache


#整体就是先RMSNorm再过attention，再RMSNorm过FFN，这就是一个attention的块
class MiniMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: MiniMindConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.self_attn = Attention(config)

        self.layer_id = layer_id
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            #pre-norm
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        hidden_states += residual
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value

#这个model没完全结束，最后返回的是present_key_value和隐藏状态
class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        #通过词索引把token转成hidden_size的向量，把[N,1]的id_inputs转换成[N,hidden_size]
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.hidden_size // config.num_attention_heads,
                                                    end=config.max_position_embeddings, rope_base=config.rope_theta,
                                                    rope_scaling=config.rope_scaling)
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
                use_cache: bool = False,
                **kwargs):
        #这个input是一个batch_size*seq_len的矩阵，里面是token在词表中的id
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values, 'layers'): 
            past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        #表明当前已经读到序列的哪个位置了，比如已经读到第10个token了，那么start_pos=10
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0

        hidden_states = self.dropout(self.embed_tokens(input_ids))

        position_embeddings = (
            self.freqs_cos[start_pos:start_pos + seq_length],
            self.freqs_sin[start_pos:start_pos + seq_length]
        )

        presents = []
        for layer_idx, (layer, past_key_value) in enumerate(zip(self.layers, past_key_values)):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)

        hidden_states = self.norm(hidden_states)

        #如果对应的layer选择了MOEFeedForward，那么会返回一个aux_loss，否则返回0 
        aux_loss = sum(
            layer.mlp.aux_loss
            for layer in self.layers
            if isinstance(layer.mlp, MOEFeedForward)
        )

        return hidden_states, presents, aux_loss


class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MiniMindConfig

    def __init__(self, config: MiniMindConfig = None):
        self.config = config or MiniMindConfig()
        super().__init__(self.config)
        self.model = MiniMindModel(self.config)
        #接的下游任务是语言模型，所以接了一个线性层，把hidden_size的向量转成vocab_size的向量
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.model.embed_tokens.weight = self.lm_head.weight

    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
                use_cache: bool = False,
                logits_to_keep: Union[int, torch.Tensor] = 0,
                **args):
        hidden_states, past_key_values, aux_loss = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **args
        )
        #最后保留多少个token的logits，比如只保留最后一个token的logits，那么logits_to_keep=1
        #这里如果logits_to_keep是int，那么slice_indices就是从倒数第logits_to_keep个token开始到结束的一个切片对象
        #如果logits_to_keep是张量，那么slice_indices就是这个张量的值
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        #官方结构CausalLMOutputWithPast，里面包含logits和past_key_values等
        output = CausalLMOutputWithPast(logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)
        output.aux_loss = aux_loss
        return output
