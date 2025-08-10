import os
import torch
import torch.nn as nn
from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor
from PIL import Image
import numpy as np

class PiZeroConditionalEncoder(nn.Module):
    """ Pi0条件嵌入模块（论文III.B和IV节） """
    def __init__(self, joint_dim=7, project_dim=2048, 
                 model_id="google/paligemma-3b-mix-224", 
                 hf_token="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",
                 embd_is_trainable=False):   # 编码器后续特征投影部分是否可训练
        super().__init__()
        
        self.hf_token = hf_token
        self.model_id = model_id
        self.embd_is_trainable = embd_is_trainable
        
        # 1. 设备初始化
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"初始化设备: {self.device}")
        
        # 2. 处理模型加载
        self._load_model()
        
        # 3. 初始化处理器
        self.processor = PaliGemmaProcessor.from_pretrained(
            model_id, 
            token=self.hf_token,
            use_fast=False
        )
        
        # 4. 条件嵌入维度
        self.vision_hidden_size = self.vlm.config.vision_config.hidden_size
        self.text_hidden_size = self.vlm.config.text_config.hidden_size
        
        print(f"视觉编码器隐藏层大小: {self.vision_hidden_size}")
        print(f"文本编码器隐藏层大小: {self.text_hidden_size}")
        
        # 5. 视觉/文本特征投影
        self.visual_proj = nn.Sequential(
            nn.LayerNorm(self.vision_hidden_size),
            nn.Linear(self.vision_hidden_size, project_dim)
        ).to(self.device)
        
        # 为充分利用预训练VLM编码器部分的能力（同时也节省算力），把最终目标的特征空间定为视觉/语言特征空间中维度较大的一个，其余部分（包括关节角）统一嵌入到该空间中，最终整合为完整条件嵌入。
        self.text_proj = nn.Sequential(
            nn.Identity()
        ).to(self.device)
        
        # 6. 机械臂状态嵌入
        self.joint_encoder = nn.Sequential(
            nn.Linear(joint_dim, 256),
            nn.ReLU(),
            nn.Linear(256, project_dim)
        ).to(self.device)
        
        # 7. 计算视觉token数量
        image_size = self.vlm.config.vision_config.image_size
        patch_size = 16
        self.num_patches = (image_size // patch_size) ** 2
        
        print(f"Pi0条件嵌入模块初始化完成! 模型ID: {model_id}")
        print(f"视觉token数量: {self.num_patches} (14x14特征图)")
        print(f"所有组件已部署到设备: {self.device}")

    def _load_model(self):
        """加载预训练模型到指定设备"""
        cache_path = f"models/{self.model_id.replace('/', '_')}"
        
        try:
            if os.path.exists(cache_path):
                print(f"从本地缓存加载模型: {cache_path}")
                self.vlm = PaliGemmaForConditionalGeneration.from_pretrained(
                    cache_path, 
                    local_files_only=True
                ).to(self.device)
            else:
                print(f"使用Token下载模型: {self.model_id}")
                self.vlm = PaliGemmaForConditionalGeneration.from_pretrained(
                    self.model_id,
                    token=self.hf_token
                ).to(self.device)
                os.makedirs(cache_path, exist_ok=True)
                self.vlm.save_pretrained(cache_path)
                print(f"模型已保存到本地: {cache_path}")
            
            self.vlm.eval()
            print(f"模型已加载到设备: {self.vlm.device}")
            
        except Exception as e:
            print("="*80)
            print("模型加载失败! 可能原因:")
            print(f"- 无效的Token: {self.hf_token}")
            print(f"- 无模型访问权限: https://huggingface.co/{self.model_id}")
            print(f"- 网络连接问题")
            print(f"完整错误: {str(e)}")
            print("="*80)
            raise

    def _prepare_images(self, images):
        """准备图像输入（兼容所有类型）"""
        prepared_images = []
        
        for img in images:
            if isinstance(img, Image.Image):
                if img.size != (224, 224):
                    img = img.resize((224, 224))
                prepared_images.append(img)
            
            elif isinstance(img, torch.Tensor):
                if img.min() < 0 or img.max() > 1:
                    img = (img - img.min()) / (img.max() - img.min())
                
                img_np = img.permute(1, 2, 0).cpu().numpy() * 255
                img_np = img_np.astype(np.uint8)
                prepared_images.append(Image.fromarray(img_np))
            
            elif isinstance(img, np.ndarray):
                if img.min() < 0 or img.max() > 255:
                    img = (img - img.min()) / (img.max() - img.min()) * 255
                img = img.astype(np.uint8)
                
                if img.shape[0] == 3:
                    img = img.transpose(1, 2, 0)
                
                prepared_images.append(Image.fromarray(img))
            
            else:
                raise ValueError(f"不支持的图像类型: {type(img)}")
        
        return prepared_images

    def forward(self, images, texts, joint_states):
        """多模态条件嵌入前向传播"""
        # 0. 关节角：(Batch_Size, num_joints)
        joint_states = joint_states.to(self.device)
        
        # 1. 图像预处理
        prepared_images = self._prepare_images(images)
        
        # 2. 添加图像标记到文本
        processed_texts = [f"<image>{text}" for text in texts]
        
        # 3. 处理输入
        with torch.no_grad():
            inputs = self.processor(
                text=processed_texts, 
                images=prepared_images,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)
            
            # 4. 提取视觉特征: PaliGemma视觉编码器隐藏层维度: 1152
            pixel_values = inputs["pixel_values"]
            vision_outputs = self.vlm.vision_tower(pixel_values)
            visual_emb = vision_outputs.last_hidden_state  # (B, num_patches, 1152)仅使用预训练模型中的视觉编码器部分，后续特征维度对齐分为两种方案：1.沿用冻结的预训练特征投影层。2.可训练的特征投影层。

            # 5. 提取文本特征: PaliGemma文本编码器隐藏层维度: 2048
            input_ids = inputs["input_ids"]
            attention_mask = inputs["attention_mask"]
            text_emb = self.vlm.language_model(
                input_ids=input_ids,
                attention_mask=attention_mask
            ).last_hidden_state
            
            # 打印特征形状（调试）
            print(f"视觉特征形状: {visual_emb.shape} (B, num_patches, vision_hidden_size)")
            print(f"文本特征形状: {text_emb.shape} (B, seq_len, text_hidden_size)")
        
        # 6. 特征维度对齐：是否采用冻结的预训练特征投影层。
        if self.embd_is_trainable:
            visual_emb = self.visual_proj(visual_emb)   # (Batch_Size, patch^2, project_dim=2048)
        else:
            with torch.no_grad():
                visual_emb = self.vlm.multi_modal_projector(visual_emb)   # (Batch_Size, patch^2, project_dim=2048)
        
        # 7. 机械臂状态嵌入
        joint_emb = self.joint_encoder(joint_states)   # (Batch_Size, num_joints) -->> (Batch_Size, project_dim)
        joint_emb = joint_emb.unsqueeze(1)   # (Batch_Size, project_dim) -->> (Batch_Size, 1, project_dim)
        
        # 8. 多模态拼接: (Batch_Size, patch^2 + seq_len +1, project_dim)
        # ！！！完整条件嵌入O_t = (I_1_t,..., I_n_t, L_t, q_t)，其中I_k_t表示第k个摄像头的视觉嵌入，本代码中展示有单个视角的情况。（关节角条件嵌入的特征通道数是否太少了？）
        # 完整条件嵌入O_t维度：(Batch_Size, n_camera * patch^2 + seq_len + 1, project_dim)
        embeddings = torch.cat([visual_emb, text_emb, joint_emb], dim=1)
        
        return embeddings.to(joint_states.device)

if __name__ == "__main__":
    # test_1
    print("初始化Pi0条件嵌入模块...")
    model = PiZeroConditionalEncoder(
        hf_token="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"
    )
    
    # 创建样本数据
    from PIL import Image
    #images = [
    #    Image.new('RGB', (224, 224), color='red'),
    #    Image.new('RGB', (224, 224), color='blue')
    #]
    # 图片路径
    image_path1 = "C:/Users/1/Desktop/pi-zero-pytorch-main/My_code/cat.jpg"
    image_path2 = "C:/Users/1/Desktop/pi-zero-pytorch-main/My_code/dog.jpg"

    img1 = Image.open(image_path1).convert('RGB')
    img2 = Image.open(image_path2).convert('RGB')

    # 如果图片尺寸不满足模型输入要求224x224，则调整尺寸
    if img1.size != (224, 224):
        img1 = img1.resize((224, 224))
    if img2.size != (224, 224):
        img2 = img2.resize((224, 224))
            
    images = [img1, img2]

    
    texts = ["Pick up the red block", "Place the cup on the table"]
    joint_states = torch.randn(2, 7).to(model.device)
    
    print("\n输入数据示例:")
    print(f"图像类型: {type(images[0]).__name__}")
    print(f"图像尺寸: {images[0].size}")
    print(f"文本指令: {texts}")
    print(f"关节状态设备: {joint_states.device}")
    
    # 前向传播
    print("\n运行前向传播...")
    embeddings = model(images, texts, joint_states)
    
    # 输出结果
    print("\n输出结果:")
    print(f"嵌入尺寸: {tuple(embeddings.shape)} (batch, tokens, features)")
    print(f"设备: {embeddings.device}")
    
    # 模型信息
    trainable_params = sum(
        p.numel() for module in [
            model.visual_proj, 
            model.text_proj, 
            model.joint_encoder
        ] 
        for p in module.parameters() if p.requires_grad
    )
    
    print(f"总参数: {sum(p.numel() for p in model.parameters()):,}")
    print(f"可训练参数: {trainable_params:,} (仅2/3个特征投影层)")