import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ActionChunkFlowMatching(nn.Module):
    """
    PiZero动作块流匹配模块（论文第4章）
    输入: 
        noisy_actions - 带噪声的动作块 [b, H, d_a]，H: 代表动作块的长度/动作块连续时间步数（chunk length）； d_a: 机械臂动作的维度/自由度个数（action dimension）。
        observations_embed - 条件嵌入 [b, num_tokens, 2048]（固定值O_t）
        timesteps - 时间步τ ∈ [0,1] [b,]
    输出:
        pred_flow - 预测的流向量场 [b, H, d_a]
    """
    def __init__(
        self,
        action_dim: int,
        chunk_length: int = 50,    # H=50 动作块长度
        feature_dim: int = 2048,   # 条件嵌入维度（O_t）
        time_embed_dim: int = 256, # 时间嵌入维度
        hidden_dim: int = 1024,    # Transformer隐藏维度
        num_heads: int = 8,        # 注意力头数
        num_layers: int = 4,       # Transformer层数
        dropout: float = 0.1,
        time_embd_index: int = 1   # 新增参数：时间嵌入方式选择（1=可学习时间嵌入，2=正余弦编码）
    ):
        super().__init__()
        self.action_dim = action_dim
        self.chunk_length = chunk_length
        self.time_embd_index = time_embd_index  # 存储时间嵌入方式选择
        
        # ===== 时间嵌入 =====
        if time_embd_index == 1:
            # 可学习的时间嵌入表（100个离散时间步）
            self.time_embed = nn.Embedding(100, time_embed_dim)  # Flow-Matching中归一化时间t∈[0,1],时间步均分为100份
            nn.init.normal_(self.time_embed.weight, std=0.02)    # 正态分布初始化
        
        # 时间编码MLP（两种嵌入方式共用）
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )
        
        # ===== 动作块处理 =====
        # 动作嵌入层
        self.action_embed = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # ===== 条件处理系统 =====
        # 条件投影（O_t → 共用特征空间）
        self.cond_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # ===== Transformer编码器 =====  
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim*4,
            dropout=dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # ===== 输出层系统 =====
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(
        self,
        noisy_actions: torch.Tensor,        # [b, H：动作块维度, d_a：机械臂自由度个数]
        observations_embed: torch.Tensor,   # [b, num_tokens, 2048] (O_t)
        timesteps: torch.Tensor             # [b,] τ ∈ [0,1]
    ) -> torch.Tensor:
        # 1. 时间步处理（根据time_embd_index选择嵌入方式）
        if self.time_embd_index == 1:
            # 可学习嵌入方式
            time_indices = (timesteps * 99).long().clamp(0, 99)  # 生成0-99整数嵌入表索引， [b,] → [b]
            time_emb = self.time_embed(time_indices)             # [b] → [b,256]
        else:
            # 正余弦编码方式
            # 使用正弦位置编码生成连续时间嵌入
            time_emb = torch.zeros(timesteps.size(0), self.time_mlp[0].in_features, device=timesteps.device)
            position = timesteps.unsqueeze(1) * 10000  # 缩放时间步范围
            
            # 生成正余弦位置编码
            div_term = torch.exp(torch.arange(0, self.time_mlp[0].in_features, 2, device=timesteps.device) *
                                -(math.log(10000.0) / self.time_mlp[0].in_features))
            time_emb[:, 0::2] = torch.sin(position * div_term)
            time_emb[:, 1::2] = torch.cos(position * div_term)
        
        # 两种方式共用后续处理
        time_emb = self.time_mlp(time_emb)                   # [b,256] → [b,256]
        
        # 2. 条件嵌入处理（O_t平均池化+投影）
        cond_pooled = observations_embed.mean(dim=1)   # [b,2048]
        cond_embed = self.cond_proj(cond_pooled)       # [b,1024]
        
        # 3. 动作块嵌入
        action_emb = self.action_embed(noisy_actions)  # [b,50,d_a] → [b,50,1024]
        
        # 4. 特征融合（动作+条件+时间）
        cond_embed = cond_embed.unsqueeze(1)  # [b,1024] → [b,1,1024]
        time_emb = time_emb.unsqueeze(1)      # [b,256] → [b,1,256]
        # 时间嵌入投影到动作空间
        time_proj = nn.Linear(time_emb.size(-1), action_emb.size(-1))(time_emb)
        # 条件融合
        fused_emb = action_emb + cond_embed + time_proj
        
        # 5. Transformer编码（动作块间双向注意力） # 关键修改点
        encoded = self.encoder(fused_emb)  # [b,50,1024] → [b,50,1024]
        
        # 6. 预测流向量场
        pred_flow = self.output_layer(encoded)  # [b,50,1024] → [b,50,d_a]
        return pred_flow
    

################################################################################################

def test_action_chunk_flow_matching():
    """ 动作块流匹配模块测试函数 """
    print("===== 开始 ActionChunkFlowMatching 测试 =====")
    
    # 1. 初始化模块（测试两种时间嵌入方式）
    action_dim = 7  # 机械臂关节维度
    
    print("\n=== 测试可学习时间嵌入 (time_embd_index=1) ===")
    model_learnable = ActionChunkFlowMatching(
        action_dim=action_dim,
        chunk_length=50,
        feature_dim=2048,
        time_embd_index=1  # 可学习嵌入
    )
    print(f"模型参数量: {sum(p.numel() for p in model_learnable.parameters()):,}")
    
    print("\n=== 测试正余弦时间嵌入 (time_embd_index=2) ===")
    model_sinusoidal = ActionChunkFlowMatching(
        action_dim=action_dim,
        chunk_length=50,
        feature_dim=2048,
        time_embd_index=2  # 正余弦编码
    )
    print(f"模型参数量: {sum(p.numel() for p in model_sinusoidal.parameters()):,}")
    
    # 2. 创建模拟输入数据
    batch_size = 2
    # 带噪声的动作块 (τA_t + (1-τ)ε)
    noisy_actions = torch.randn(batch_size, 50, action_dim)
    # 条件嵌入 (固定值O_t)
    obs_embed = torch.randn(batch_size, 200, 2048)  # 200=视觉196+文本3+关节1
    # 时间步τ (均匀采样)
    timesteps = torch.rand(batch_size)  # [0,1]范围内随机值
    
    # 3. 前向传播测试（两种模型）
    print("\n=== 可学习嵌入模型前向测试 ===")
    pred_flow_learn = model_learnable(noisy_actions, obs_embed, timesteps)
    print(f"输出维度: {pred_flow_learn.shape}")
    
    print("\n=== 正余弦嵌入模型前向测试 ===")
    pred_flow_sin = model_sinusoidal(noisy_actions, obs_embed, timesteps)
    print(f"输出维度: {pred_flow_sin.shape}")
    
    # 4. 损失计算测试 (Flow Matching目标)
    target_actions = torch.randn_like(noisy_actions)  # 真实动作A_t
    noise = torch.randn_like(noisy_actions)           # 噪声ε
    target_flow = target_actions - noise              # 目标流场
    
    print("\n=== 可学习嵌入模型损失测试 ===")
    loss_learn = F.mse_loss(pred_flow_learn, target_flow)
    print(f"Flow Matching损失: {loss_learn.item():.4f}")
    
    print("\n=== 正余弦嵌入模型损失测试 ===")
    loss_sin = F.mse_loss(pred_flow_sin, target_flow)
    print(f"Flow Matching损失: {loss_sin.item():.4f}")
    
    # 5. 反向传播测试
    print("\n=== 可学习嵌入模型梯度测试 ===")
    loss_learn.backward()
    grad_norm_learn = sum(p.grad.norm() for p in model_learnable.parameters() if p.grad is not None)
    print(f"梯度范数: {grad_norm_learn:.4f}")
    
    print("\n=== 正余弦嵌入模型梯度测试 ===")
    loss_sin.backward()
    grad_norm_sin = sum(p.grad.norm() for p in model_sinusoidal.parameters() if p.grad is not None)
    print(f"梯度范数: {grad_norm_sin:.4f}")
    
    # 6. 推理模式测试
    print("\n=== 可学习嵌入模型推理测试 ===")
    model_learnable.eval()
    with torch.no_grad():
        eval_output_learn = model_learnable(noisy_actions, obs_embed, timesteps)
        print(f"输出范围: [{eval_output_learn.min():.4f}, {eval_output_learn.max():.4f}]")
    
    print("\n=== 正余弦嵌入模型推理测试 ===")
    model_sinusoidal.eval()
    with torch.no_grad():
        eval_output_sin = model_sinusoidal(noisy_actions, obs_embed, timesteps)
        print(f"输出范围: [{eval_output_sin.min():.4f}, {eval_output_sin.max():.4f}]")
    
    print("===== 测试成功完成 =====")


#########################################################################################

# 执行测试
if __name__ == "__main__":
    test_action_chunk_flow_matching()