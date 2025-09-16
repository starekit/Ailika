from datasets import load_dataset
import sentencepiece as spm
import tempfile
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import wandb
from DataProcessing.DataProcess import (load_and_preprocess_data,preprocess_sentences,
                                        train_sentencepiece_models,clean_text)

# 1. 数据准备和预处理
def prepare_local_datasets(data_dir, src_lang="en", tgt_lang="zh", max_samples=50000):
    """
    从本地文件准备数据集
    """
    print(f"从 {data_dir} 加载数据...")

    # 加载原始数据
    src_sentences, tgt_sentences = load_and_preprocess_data(
        data_dir, src_lang, tgt_lang, max_samples
    )

    # 预处理句子
    print("预处理句子...")
    src_sentences = preprocess_sentences(src_sentences)
    tgt_sentences = preprocess_sentences(tgt_sentences)

    # 确保句子对仍然对齐
    min_len = min(len(src_sentences), len(tgt_sentences))
    src_sentences = src_sentences[:min_len]
    tgt_sentences = tgt_sentences[:min_len]

    print(f"预处理后保留 {len(src_sentences)} 个句子对")
    return src_sentences, tgt_sentences
# 2. 数据集类 (与之前相同)
class TranslationDataset(Dataset):
    def __init__(self, src_sentences, tgt_sentences, src_sp_model, tgt_sp_model, max_len=100):
        self.src_sentences = src_sentences
        self.tgt_sentences = tgt_sentences
        self.src_sp_model = src_sp_model
        self.tgt_sp_model = tgt_sp_model
        self.max_len = max_len

        # 特殊标记
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3

    def __len__(self):
        return len(self.src_sentences)

    def __getitem__(self, idx):
        src_sentence = self.src_sentences[idx]
        tgt_sentence = self.tgt_sentences[idx]

        # 使用SentencePiece进行分词
        src_ids = self.src_sp_model.encode_as_ids(src_sentence)
        tgt_ids = self.tgt_sp_model.encode_as_ids(tgt_sentence)

        # 添加特殊标记
        src_ids = [self.bos_id] + src_ids + [self.eos_id]
        tgt_ids = [self.bos_id] + tgt_ids + [self.eos_id]

        # 填充或截断到固定长度
        src_ids = self.pad_or_truncate(src_ids, self.max_len, self.pad_id)
        tgt_ids = self.pad_or_truncate(tgt_ids, self.max_len, self.pad_id)

        return torch.tensor(src_ids), torch.tensor(tgt_ids)

    def pad_or_truncate(self, sequence, max_len, pad_token):
        if len(sequence) < max_len:
            return sequence + [pad_token] * (max_len - len(sequence))
        else:
            return sequence[:max_len]

def train_sentencepiece_model(sentences, model_prefix, vocab_size=8000):
    """
    训练SentencePiece模型用于子词分词
    """
    # 将句子写入临时文件
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
        for sentence in sentences:
            f.write(sentence + '\n')
        temp_file = f.name

    # # 训练SentencePiece模型
    # spm.SentencePieceTrainer.train(
    #     f'--input={temp_file} --model_prefix={model_prefix} --vocab_size={vocab_size} '
    #     '--model_type=bpe --character_coverage=1.0 '
    #     '--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3'
    # )
    spm.SentencePieceTrainer.train(
        f'--input={temp_file} --model_prefix={model_prefix}_src --vocab_size=300 '  # 降低vocab_size
        '--model_type=unigram --character_coverage=1.0 '  # 改为 unigram
        '--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3'
    )

    # 清理临时文件
    os.unlink(temp_file)

    # 加载训练好的模型
    sp_model = spm.SentencePieceProcessor()
    sp_model.load(f'{model_prefix}.model')

    return sp_model

def create_sample_data(data_dir, num_samples=1000):
    """
        创建英中示例数据用于测试
        """
    os.makedirs(data_dir, exist_ok=True)

    # 创建示例英中句子对
    sample_pairs = [
        ("I love machine learning", "我喜欢机器学习"),
        ("The weather is nice today", "今天天气很好"),
        ("How are you doing?", "你好吗？"),
        ("This is a test sentence", "这是一个测试句子"),
        ("Natural language processing is fascinating", "自然语言处理很有趣"),
        ("Deep learning requires large datasets", "深度学习需要大量数据集"),
        ("AI will change the world", "人工智能将改变世界"),
        ("Neural networks learn patterns", "神经网络学习模式"),
        ("I enjoy studying AI", "我喜欢研究人工智能"),
        ("Machine translation is challenging", "机器翻译具有挑战性"),
    ]

    # 扩展样本数量
    expanded_pairs = []
    for i in range(num_samples):
        base_pair = sample_pairs[i % len(sample_pairs)]
        # 添加一些变化
        if i % 5 == 0:
            expanded_pairs.append((base_pair[0] + " really", base_pair[1] + "真的"))
        elif i % 7 == 0:
            expanded_pairs.append(("Actually, " + base_pair[0], "实际上，" + base_pair[1]))
        else:
            expanded_pairs.append(base_pair)

    # 保存到分开的文件
    src_file = os.path.join(data_dir, "sample.en-zh.en")
    tgt_file = os.path.join(data_dir, "sample.en-zh.zh")

    with open(src_file, 'w', encoding='utf-8') as f:
        for src, _ in expanded_pairs:
            f.write(f"{src}\n")

    with open(tgt_file, 'w', encoding='utf-8') as f:
        for _, tgt in expanded_pairs:
            f.write(f"{tgt}\n")

    print(f"创建了 {len(expanded_pairs)} 个示例句子对")

    # 返回句子对列表
    return [(src, tgt) for src, tgt in expanded_pairs]
