import torch 
import numpy as np
class IO():
    def __init__(self,model=None,device='cuda',max_len=100):
        self.model=model
        self.device=device
        self.max_len=max_len
      
    def translate(self, sentence, src_sp_model, tgt_sp_model,   
                                            src_pad_token, tgt_pad_token):
        self.model.eval()

        # 将句子转换为索引
        src_ids=src_sp_model.encode_as_ids(sentence)
        src_ids=[src_sp_model.bos_id()]+src_ids+[src_sp_model.eos_id()]
        src_tensor=torch.tensor(src_ids).unsqueeze(0).to(self.device)

        # 创建源序列掩码
        src_mask=(src_tensor!=src_pad_token).unsqueeze(1).unsqueeze(2).to(self.device)

        # 初始化目标序列
        tgt_tensor=torch.tensor([tgt_sp_model.bos_id()]).to(self.device)

        with torch.no_grad():
            for i in range(self.max_len):
                # 创建目标序列掩码
                tgt_mask=(tgt_tensor!=tgt_pad_token).unsqueeze(1).unsqueeze(2)
                seq_length=tgt_tensor.size(1)
                nopeak_mask=(1-torch.triu(torch.ones((1,seq_length,seq_length), device=self.device), diagonal=1)).bool()
                tgt_mask=tgt_mask & nopeak_mask

                #预测下一个词
                output=self.model(src_tensor,tgt_tensor,src_mask,tgt_mask)
                next_word_probs=output[:,-1,:]
                next_word=torch.argmax(next_word_probs,dim=-1).item()

                # 添加到目标序列
                next_word_tensor=torch.tensor([[next_word]]).to(self.device)
                tgt_tensor=torch.cat([tgt_tensor,next_word_tensor],dim=1)

                if next_word==tgt_sp_model.eos_id():
                    break

        # 将索引转换回文本
        tgt_ids=tgt_tensor.squeeze().tolist()

        # 移除特殊标记
        tgt_ids = [id for id in tgt_ids if id not in [tgt_sp_model.bos_id(), tgt_sp_model.eos_id(), tgt_pad_token]]
        translation = tgt_sp_model.decode_ids(tgt_ids)

        return translation
    def log_translation_examples(self,dataset, src_pad_token, tgt_pad_token, device, num_examples=5):
        #"""记录一些翻译示例到WandB"""
        self.model.eval()
        examples = []

        # 随机选择几个样本
        indices = np.random.choice(len(dataset), num_examples, replace=False)

        for idx in indices:
            src, tgt = dataset[idx]
            src_sentence = dataset.src_sp_model.decode_ids(
                [i for i in src.tolist() if i not in [0, 2, 3]])  # 移除pad, bos, eos
            expected_translation = dataset.tgt_sp_model.decode_ids([i for i in tgt.tolist() if i not in [0, 2, 3]])

            predicted_translation = self.translate(src_sentence, dataset.src_sp_model, dataset.tgt_sp_model,
                                                                                src_pad_token, tgt_pad_token                
                                                                                                            )

            examples.append([src_sentence, expected_translation, predicted_translation])

        # 创建一个WandB Table来记录
        # translation_table = wandb.Table(columns=["Source", "Target", "Predicted"], data=examples)
        # wandb.log({"translation_samples": translation_table})

        self.model.train()



