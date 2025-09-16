import os
import torch
import wandb
from torch import nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import time

from LoadData.loadData import load_and_preprocess_data,create_sample_data,train_sentencepiece_models,clean_text,TranslationDataset
from NeuralNetwork.TransformNet.Transform import Transformer
import IO.io as IO
class Train:
    def __init__(self,data_path,epoch=0,project_name=None,wandb_used=None):
        self.data_path=data_path
        self.project_name=project_name
        self.model = None
        self.epoch = epoch
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.src_sentences=None 
        self.tgt_sentences=None
        self.src_sp_model=None
        self.tgt_sp_model=None
        self.io=None
        self.batch_size=0
        self.Wandb_used=wandb_used
    def wandb_use(self):
        wandb.init(
            project=self.project_name, 
            # name=run_name
            config={
                "d_model": 512,
                'n_head': 8,
                "d_ff": 2068,
                "dropout": 0.1,
                "learning_rate": 0.0,  # 初始学习率，由调度器控制
                "n_epochs": self.epoch,
                "device": self.device,
            }  
        )
    #训练相关函数,建立掩码
   # /**
   # * 创建掩码
   # * @param src 源序列
   # * @param tgt 目标序列
   # * @param src_pad_token 源序列填充标记
   # * @param tgt_pad_token 目标序列填充标记
   # * @param device 设备
   # * @return 源序列掩码和目标序列掩码
   # */
    @staticmethod
    def create_masks(src, tgt, src_pad_token, tgt_pad_token, device='cpu'):
        # 源序列掩码（用于编码器）
        src_mask = (src != src_pad_token).unsqueeze(1).unsqueeze(2)

        # 目标序列掩码（用于解码器）
        tgt_mask = (tgt != tgt_pad_token).unsqueeze(1).unsqueeze(2)
        seq_length = tgt.size(1)

        # 创建前瞻掩码（防止看到未来信息）
        nopeak_mask = (1 - torch.triu(torch.ones(1, seq_length, seq_length, device=device), diagonal=1)).bool()

        # 确保两个掩码在同一个设备上
        tgt_mask = tgt_mask.to(device)
        nopeak_mask = nopeak_mask.to(device)

        # 合并掩码
        tgt_mask = tgt_mask & nopeak_mask

        return src_mask, tgt_mask

    def train_transformer(self,train_loader, val_loader, src_pad_token, tgt_pad_token):
        # 初始化 WandB
        if self.Wandb_used is not None:
            self.wandb_use()
        # 监控模型
        wandb.watch(self.model, log="all", log_freq=100)

        # 定义损失函数和优化器
        criterion = nn.CrossEntropyLoss(ignore_index=tgt_pad_token, label_smoothing=0.1)
        optimizer = optim.Adam(self.model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9, weight_decay=1e-4)
        scheduler = WarmupScheduler(optimizer, self.model.d_model, warmup_steps=8000, init_lr=1e-7)

        self.model.to(self.device)
        self.model.train()

        train_losses = []
        val_losses = []
        best_val_loss = float('inf')

        for epoch in range(self.epoch):
            start_time = time.time()
            total_loss = 0

            for batch_idx, (src, tgt) in enumerate(train_loader):
                src, tgt = src.to(self.device), tgt.to(self.device)
               
                # 创建掩码
                src_mask, tgt_mask = self.create_masks(src, tgt, src_pad_token, tgt_pad_token)

                # 前向传播
                optimizer.zero_grad()
                output = self.model(src, tgt[:, :-1], src_mask, tgt_mask[:, :, :-1, :-1])

                # 计算损失
                loss = criterion(output.contiguous().view(-1, output.size(-1)),
                             tgt[:, 1:].contiguous().view(-1))

                # 反向传播
                loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                # 更新参数
                optimizer.step()
                scheduler.step()

                total_loss += loss.item()

                # 记录批次损失和学习率
                if batch_idx % 100 == 0:
                    current_lr = scheduler.optimizer.param_groups[0]["lr"]
                    print(f'Epoch: {epoch + 1}/{self.epoch} | Batch: {batch_idx}/{len(train_loader)} | '
                      f'Loss: {loss.item():.4f} | LR: {current_lr:.6f}')

                wandb.log({
                    "epoch": epoch,
                    "batch_loss": loss.item(),
                    "learning_rate": current_lr
                })

            # 计算平均训练损失
            avg_train_loss = total_loss / len(train_loader)
            train_losses.append(avg_train_loss)

            # 验证
            avg_val_loss = self.evaluate(val_loader, criterion, src_pad_token, tgt_pad_token)
            val_losses.append(avg_val_loss)

            # 记录epoch指标
            current_lr = scheduler.optimizer.param_groups[0]["lr"]
            wandb.log({
                "epoch": epoch,
                "avg_train_loss": avg_train_loss,
                "avg_val_loss": avg_val_loss,
                "learning_rate": current_lr
            })

            # 保存最佳模型
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                self.save_bast_model(epoch,optimizer,scheduler,best_val_loss)
            epoch_time = time.time() - start_time
            print(f'Epoch: {epoch + 1}/{self.epoch} | Time: {epoch_time:.2f}s | '
                f'Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}')

        # # 记录一些翻译示例
        # log_translation_examples(model, val_loader.dataset, src_pad_token, tgt_pad_token, device)
        wandb.finish()
        return train_losses, val_losses
    # 保存最佳模型
    def save_bast_model(self,epoch,optimizer,scheduler,best_val_loss):
        checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler': scheduler,
                    'loss': best_val_loss,
                }
        torch.save(checkpoint, 'transformer_model.pth')

         # wandb.save('best_transformer_model.pth')
    def create_model(self):
        # 创建模型
        self.model = Transformer(
            src_vocab_size=self.src_sp_model.get_piece_size(),
            tgt_vocab_size=self.tgt_sp_model.get_piece_size(),
            d_model=1024,
            n_head=8,
            num_encoder_layers=16,
            num_decoder_layers=16,
            d_ff=2048,
            max_seq_length=5000,
            dropout=0.1
        )
    def create_train_data(self):
        if self.src_sp_model and self.tgt_sp_model is not None:
            # 创建数据集
            dataset = TranslationDataset(
                self.src_sentences, self.tgt_sentences, self.src_sp_model, self.tgt_sp_model, max_len=100
            )
        # else:
            
        # 划分训练集和验证集
        train_size = int(0.9 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )

        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        return train_loader,val_loader
    def train_setting(self,batch_size):
        # 设置设备
        print(f"使用设备: {self.device}")
        
        # 检查数据目录是否存在
        # if not os.path.exists(self.data_path):
        #     os.makedirs(self.data_path)
        #     print(f"创建数据目录: {self.data_path}")

        # 检查数据目录是否为空
        # if not os.listdir(self.data_path):
        #     print("数据目录为空，创建示例数据...")
        #     create_sample_data(self.data_path, num_samples=1000000)

        # 加载和预处理数据 (英中翻译)
        self.src_sentences, self.tgt_sentences = load_and_preprocess_data(
            self.data_path, src_lang="en", tgt_lang="zh", max_samples=1400000
        )

        # 如果没有加载到数据，使用示例数据
        if len(self.src_sentences) == 0:
            raise ValueError("未能从文件加载数据")
            # sample_pairs = create_sample_data(self.data_path, num_samples=100000)
            # self.src_sentences = [pair[0] for pair in sample_pairs]
            # self.tgt_sentences = [pair[1] for pair in sample_pairs]

        # 预处理句子
        # print("预处理句子...")
        # src_sentences = preprocess_sentences(src_sentences)
        # tgt_sentences = preprocess_sentences(tgt_sentences)

        # 确保句子对仍然对齐
        # min_len = min(len(self.src_sentences), len(self.tgt_sentences))
        # self.src_sentences = self.src_sentences[:min_len]
        # self.tgt_sentences = self.tgt_sentences[:min_len]

        print(f"预处理后保留 {len(self.src_sentences)} 个句子对")

        # 检查是否有足够的数据
        if len(self.src_sentences) == 0:
            raise ValueError("没有可用的训练数据，请检查数据目录和文件格式")
        
        # 训练SentencePiece模型
        print("训练SentencePiece模型...")
        self.src_sp_model, self.tgt_sp_model = train_sentencepiece_models(
            self.src_sentences, self.tgt_sentences, "my_sp_model", vocab_size=9000
        )
        self.batch_size=batch_size
    def test_translate(self):
         # 测试翻译
        test_sentences = [
            "I love machine learning",
            "The weather is nice today",
            "How are you doing?"
        ]

        for test_sentence in test_sentences:
            translation = self.io.translate(test_sentence, self.src_sp_model, self.tgt_sp_model,
                src_pad_token=0, tgt_pad_token=0)
            print(f"源: {test_sentence}")
            print(f"翻译: {translation}")
    #评估函数
    def evaluate(self,data_loader, criterion, src_pad_token, tgt_pad_token):
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for src, tgt in data_loader:
                src, tgt = src.to(self.device), tgt.to(self.device)

                # 创建掩码
                src_mask, tgt_mask = self.create_masks(src, tgt, src_pad_token, tgt_pad_token, self.device)

                # 前向传播
                output = self.model(src, tgt[:, :-1], src_mask, tgt_mask[:, :, :-1, :-1])

                # 计算损失
                loss = criterion(output.contiguous().view(-1, output.size(-1)),
                                tgt[:, 1:].contiguous().view(-1))

                total_loss += loss.item()

        avg_loss = total_loss / len(data_loader)
        self.model.train()
        return avg_loss

    def train(self):
        self.train_setting(16)
        self.create_model()
        self.io = IO.IO(self.model)

        # 创建数据
        train_loader, val_loader = self.create_train_data()

        # 训练模型
        train_losses, val_losses = self.train_transformer(
            train_loader,val_loader,
            src_pad_token = 0,tgt_pad_token = 0
        )
class WarmupScheduler:
    def __init__(self, optimizer, d_model, warmup_steps=4000, init_lr=1e-7):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.current_step = 0
        self.init_lr = init_lr

    def step(self):
        self.current_step += 1
        if self.current_step < self.warmup_steps:
            # 预热阶段：线性增加学习率
            lr = self.init_lr + (self.d_model ** (-0.5) - self.init_lr) * (self.current_step / self.warmup_steps)
        else:
            # 正常阶段：按照论文公式
            lr = self.d_model ** (-0.5) * min(
                self.current_step ** (-0.5),
                self.current_step * self.warmup_steps ** (-1.5)
            )

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def zero_grad(self):
        self.optimizer.zero_grad()
