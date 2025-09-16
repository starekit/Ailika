import os
import re
import random
from collections import Counter
import sentencepiece as spm
import tempfile


def load_and_preprocess_data(data_dir, src_lang="en", tgt_lang="zh", max_samples=50000):
    """
    从本地文件加载和预处理翻译数据
    """
    src_sentences = []
    tgt_sentences = []

    print(f"搜索目录: {data_dir}")
    print(f"文件列表: {os.listdir(data_dir)}")

    # 查找匹配的源语言文件和目标语言文件
    src_files = []
    tgt_files = []

    for filename in os.listdir(data_dir):
        # 查找源语言文件
        if f".{src_lang}" in filename:
            src_files.append(filename)
        # 查找目标语言文件
        if f".{tgt_lang}" in filename:
            tgt_files.append(filename)

    print(f"找到源语言文件: {src_files}")
    print(f"找到目标语言文件: {tgt_files}")

    # 确保找到匹配的文件对
    if not src_files or not tgt_files:
        print("未找到匹配的源语言或目标语言文件")
        return [], []

    # 尝试找到对应的文件对
    file_pairs = []
    for src_file in src_files:
        # 移除语言扩展名，找到基础文件名
        base_name = src_file.replace(f".{src_lang}", "")
        # 查找对应的目标语言文件
        matching_tgt_files = [f for f in tgt_files if f.startswith(base_name)]

        if matching_tgt_files:
            # 假设第一个匹配的文件是正确的
            tgt_file = matching_tgt_files[0]
            file_pairs.append((src_file, tgt_file))

    print(f"找到文件对: {file_pairs}")

    # 处理每个文件对
    for src_file, tgt_file in file_pairs:
        src_path = os.path.join(data_dir, src_file)
        tgt_path = os.path.join(data_dir, tgt_file)

        print(f"处理文件对: {src_file} 和 {tgt_file}")

        # 读取源语言文件
        with open(src_path, 'r', encoding='utf-8') as f:
            src_lines = [line.strip() for line in f if line.strip()]
            print(f"从 {src_file} 读取了 {len(src_lines)} 行")

        # 读取目标语言文件
        with open(tgt_path, 'r', encoding='utf-8') as f:
            tgt_lines = [line.strip() for line in f if line.strip()]
            print(f"从 {tgt_file} 读取了 {len(tgt_lines)} 行")

        # 确保两个文件的行数相同
        min_lines = min(len(src_lines), len(tgt_lines))
        if len(src_lines) != len(tgt_lines):
            print(f"警告: {src_file} 和 {tgt_file} 行数不匹配 ({len(src_lines)} vs {len(tgt_lines)})")
            print("将使用较短的文件长度")

        # 添加对齐的句子对
        for i in range(min_lines):
            src_sentences.append(src_lines[i])
            tgt_sentences.append(tgt_lines[i])

        print(f"从 {src_file} 和 {tgt_file} 添加了 {min_lines} 个句子对")

    # 限制样本数量
    if max_samples and len(src_sentences) > max_samples:
        indices = random.sample(range(len(src_sentences)), max_samples)
        src_sentences = [src_sentences[i] for i in indices]
        tgt_sentences = [tgt_sentences[i] for i in indices]
        print(f"限制样本数量为 {max_samples}")

    print(f"总共加载了 {len(src_sentences)} 个句子对")
    return src_sentences, tgt_sentences

def clean_text(text):
    def clean_text(text):
        """
        清理文本数据（支持中文和英文）
        """
        if not text or not isinstance(text, str):
            return ""

        # 移除多余的空格
        text = re.sub(r'\s+', ' ', text)
        # 移除特殊字符（保留中文、英文、数字和基本标点）
        text = re.sub(r'[^\u4e00-\u9fff\w\s\.\,\!\?\'\-\:；：，。！？]', '', text)
        # 标准化引号
        text = text.replace('"', '').replace("''", "'")
        # 转换为小写（只对英文部分）
        # 对于中文，我们不转换大小写
        text = text.lower()
        return text.strip()

def preprocess_sentences(sentences):
    """
       预处理句子列表
       """
    cleaned_sentences = []
    for sentence in sentences:
        cleaned = clean_text(sentence)
        # 对于中文，我们检查字符数而不是单词数
        if cleaned and len(cleaned) >= 1:  # 至少1个字符
            cleaned_sentences.append(cleaned)

    print(f"预处理: 输入 {len(sentences)} 个句子, 输出 {len(cleaned_sentences)} 个句子")

    # 打印一些示例
    if cleaned_sentences:
        print("预处理示例:")
        for i in range(min(3, len(cleaned_sentences))):
            print(f"  原始: {sentences[i] if i < len(sentences) else 'N/A'}")
            print(f"  清理后: {cleaned_sentences[i]}")
            print()

    return cleaned_sentences

def train_sentencepiece_models(src_sentences, tgt_sentences, model_prefix, vocab_size):
    """
    训练源语言和目标语言的SentencePiece模型
    """
    # 创建临时文件
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', delete=False, suffix='.txt') as src_file:
        for sentence in src_sentences:
            src_file.write(sentence + '\n')
        src_temp = src_file.name

    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', delete=False, suffix='.txt') as tgt_file:
        for sentence in tgt_sentences:
            tgt_file.write(sentence + '\n')
        tgt_temp = tgt_file.name

    # 训练源语言模型
    spm.SentencePieceTrainer.train(
        f'--input={src_temp} --model_prefix={model_prefix}_src --vocab_size={vocab_size} '
        '--model_type=bpe --character_coverage=1.0 '
        '--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3'
    )

    # 训练目标语言模型
    spm.SentencePieceTrainer.train(
        f'--input={tgt_temp} --model_prefix={model_prefix}_tgt --vocab_size={vocab_size} '
        '--model_type=bpe --character_coverage=1.0 '
        '--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3'
    )

    # 清理临时文件
    os.unlink(src_temp)
    os.unlink(tgt_temp)

    # 加载训练好的模型
    src_sp_model = spm.SentencePieceProcessor()
    src_sp_model.load(f'{model_prefix}_src.model')

    tgt_sp_model = spm.SentencePieceProcessor()
    tgt_sp_model.load(f'{model_prefix}_tgt.model')

    return src_sp_model, tgt_sp_model