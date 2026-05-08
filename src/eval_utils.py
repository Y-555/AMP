
import re
import numpy as np


def extract_spans_para(seq, seq_type):
    """从输入序列中提取四元组(ac, at, sp, ot)
    
    参数:
        seq: 输入字符串序列，使用[SSEP]分隔不同句子
        seq_type: 序列类型('gold'或'pred')，用于错误提示
        
    返回:
        包含四元组的列表，每个四元组格式为(ac, at, sp, ot)
    """
    quads = []
    # 分割输入序列为多个句子
    sents = [s.strip() for s in seq.split('[SSEP]')]
    for s in sents:
        try:
            # 定义需要查找的标记列表
            tok_list = ["[C]", "[S]", "[A]", "[O]"]

            # 确保所有标记都存在，不存在则添加"null"
            for tok in tok_list:
                if tok not in s:
                    s += " {} null".format(tok)
                    
            # 获取各标记在字符串中的位置
            index_ac = s.index("[C]")
            index_sp = s.index("[S]")
            index_at = s.index("[A]")
            index_ot = s.index("[O]")

            # 对标记位置进行排序，确定提取顺序
            combined_list = [index_ac, index_sp, index_at, index_ot]
            arg_index_list = list(np.argsort(combined_list))

            # 按标记顺序提取各部分内容
            result = []
            for i in range(len(combined_list)):
                start = combined_list[i] + 4  # +4跳过标记本身(如"[C] ")
                sort_index = arg_index_list.index(i)
                if sort_index < 3:
                    next_ = arg_index_list[sort_index + 1]
                    re = s[start:combined_list[next_]]
                else:
                    re = s[start:]
                result.append(re.strip())

            ac, sp, at, ot = result

            # 如果aspect term是"it"，视为隐式，设为null
            if at.lower() == 'it':
                at = 'null'
        except ValueError:
            try:
                print(f'In {seq_type} seq, cannot decode: {s}')
                pass
            except UnicodeEncodeError:
                print(f'In {seq_type} seq, a string cannot be decoded')
                pass
            ac, at, sp, ot = '', '', '', ''

        quads.append((ac, at, sp, ot))

    return quads


def compute_f1_scores(pred_pt, gold_pt, verbose=True):
    """计算预测结果和标准答案之间的F1分数
    
    参数:
        pred_pt: 预测的四元组列表
        gold_pt: 标准答案的四元组列表
        verbose: 是否打印详细统计信息
        
    返回:
        包含precision、recall和f1分数的字典(百分比形式)
    """
    # 初始化统计量：真正例数、标准答案数、预测数
    n_tp, n_gold, n_pred = 0, 0, 0

    for i in range(len(pred_pt)):
        n_gold += len(gold_pt[i])
        n_pred += len(pred_pt[i])

        # 统计真正例数
        for t in pred_pt[i]:
            if t in gold_pt[i]:
                n_tp += 1

    if verbose:
        print(
            f"number of gold spans: {n_gold}, predicted spans: {n_pred}, hit: {n_tp}"
        )

    # 计算precision、recall和f1分数
    precision = float(n_tp) / float(n_pred) if n_pred != 0 else 0
    recall = float(n_tp) / float(n_gold) if n_gold != 0 else 0
    f1 = 2 * precision * recall / (
        precision + recall) if precision != 0 or recall != 0 else 0
    scores = {
        'precision': precision * 100,
        'recall': recall * 100,
        'f1': f1 * 100
    }

    return scores


def compute_scores(pred_seqs, gold_seqs, verbose=True):
    """计算模型性能指标
    
    参数:
        pred_seqs: 预测序列列表
        gold_seqs: 标准答案序列列表
        verbose: 是否打印详细信息
        
    返回:
        scores: 性能指标字典
        all_labels: 所有标准答案四元组
        all_preds: 所有预测四元组
    """
    # 验证输入长度一致
    assert len(pred_seqs) == len(gold_seqs), (len(pred_seqs), len(gold_seqs))
    num_samples = len(gold_seqs)

    all_labels, all_preds = [], []

    for i in range(num_samples):
        # 从序列中提取四元组
        gold_list = extract_spans_para(gold_seqs[i], 'gold')
        pred_list = extract_spans_para(pred_seqs[i], 'pred')
        
        # 打印前10个样本的详细信息(如果verbose为True)
        if verbose and i < 10:
            print("gold ", gold_seqs[i])
            print("pred ", pred_seqs[i])
            print()

        all_labels.append(gold_list)
        all_preds.append(pred_list)

    # 计算F1分数
    scores = compute_f1_scores(all_preds, all_labels)

    return scores, all_labels, all_preds
