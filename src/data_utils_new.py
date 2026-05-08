import random
import json
import numpy as np
from itertools import permutations
import torch
from torch.utils.data import Dataset
# from transformers import AdamW, T5Tokenizer, T5ForConditionalGeneration

from t5_score import MyT5ForConditionalGenerationScore
from const_new import *

"""
1.看核心数据结构
    read_line_examples_from_file(): 从文件中读取数据并解析成结构化格式
    支持多种任务格式(aste/tasd/asqp/aocs)的统一处理
2.元素顺序处理
    get_element_tokens(): 获取不同任务对应的元素标记
    get_orders(): 根据策略(rank/rand/heuristic)获取元素顺序
    choose_best_order_global(): 全局选择最优顺序
3.数据转换
    get_para_targets(): 生成转述范式下的目标句子
    get_transformed_io(): 主转换函数，根据任务类型转换输入输出
4.数据集类
    ABSADataset: 继承自PyTorch的Dataset类，构建情感分析数据集
    支持tokenization和batch处理
"""

def get_element_tokens(task):
    dic = {
        "aste":
            ["[A]", "[O]", "[S]"],
        "tasd":
            ["[A]", "[C]", "[S]"],
        "aocs":
        ["[A]", "[O]", "[C]", "[S]"],
        "asqp":
            ["[A]", "[O]", "[C]", "[S]"],
    }
    return dic[task]


def get_orders(task, data, args, sents, labels):
    """根据不同的排序策略来获取元素顺序：
    1. rank: 使用预训练模型计算所有可能的顺序，并选择最优顺序
    2. rand: 从最优顺序中随机选择一个顺序
    3. heuristic: 使用预定义的启发式顺序"""
    ## uncomment to calculate orders from scratch
    # if torch.cuda.is_available():
    #     device = torch.device('cuda:0')
    # else:
    #     device = torch.device("cpu")
    # tokenizer = T5Tokenizer.from_pretrained("t5-base").to(device)
    # model = MyT5ForConditionalGenerationScore.from_pretrained(
    #     "t5-base").to(device)
    # optim_orders_all = choose_best_order_global(sents, labels, model,
    #                                         tokenizer, device,
    #                                         args.task)

    if args.single_view_type == 'rank':
        orders = optim_orders_all[task][data]
    elif args.single_view_type == 'rand':
        orders = [random.Random(args.seed).choice(
            optim_orders_all[task][data])]
    elif args.single_view_type == "heuristic":
        orders = heuristic_orders[task]
        
    return orders

# 读取原始数据
def read_line_examples_from_file(data_path,
                                 task_name,
                                 data_name,
                                 lowercase,  # 是否文本转为小写
                                 silence=True):  # 是否静默模式（不打印统计信息）
    """
    每行格式: sent####labels（句子和标签用####隔开）
    Return List[List[word]], List[Tuple]
    从文件中读取数据并解析成结构化格式
    """
    tasks, datas = [], []
    sents, labels = [], []
    with open(data_path, 'r', encoding='UTF-8') as fp:
        words, labels = [], []
        for line in fp:
            line = line.strip()  # 去除首尾空白
            if lowercase:   # 如果需要小写化就转换
                line = line.lower()
            if "unified" in task_name:
                _task, _data, line = line.split("\t")
                tasks.append(_task)
                datas.append(_data)
            else:
                tasks.append(task_name)
                datas.append(data_name)
            if line != '':  # 非空行
                words, tuples = line.split('####')  # 按####分割句子和标签
                sents.append(words.split())  # 句子按空格分词
                labels.append(eval(tuples))  # 标签转换为元组
    if silence:  # 非静默模式打印统计信息
        print(f"Total examples = {len(sents)}")
    return tasks, datas, sents, labels


def cal_entropy(inputs, preds, model_path, tokenizer, device=torch.device('cuda:0')):
    """计算输入和预测之间的熵值
    处理流程：
     1. 加载预训练模型
     2. 批量处理输入和预测（，序列转为字符串）
     3. 计算并返回熵值列表"""

    all_entropy = []  # 用于存储所有熵值
    # 加载预训练模型并移动到指定设备
    model = MyT5ForConditionalGenerationScore.from_pretrained(model_path).to(
        device)
    batch_size = 8
    # 将输入和预测序列转为字符串 形式
    _inputs = [' '.join(s) for s in inputs]
    _preds = [' '.join(s) for s in preds]

    # 分批处理数据
    for id in range(0, len(inputs), batch_size):
        # 获取当前批次的输入和预测
        in_batch = _inputs[id: min(id + batch_size, len(inputs))]
        pred_batch = _preds[id: min(id + batch_size, len(inputs))]
        assert len(in_batch) == len(pred_batch)  # 确保输入和预测数量匹配

        # 编码输入和预测序列
        tokenized_input = tokenizer.batch_encode_plus(in_batch,
                                                      max_length=200,
                                                      padding="max_length",
                                                      truncation=True,
                                                      return_tensors="pt")
        tokenized_target = tokenizer.batch_encode_plus(pred_batch,
                                                       max_length=200,
                                                       padding="max_length",
                                                       truncation=True,
                                                       return_tensors="pt")

        # 处理目标 序列（将填充标记替换为-100）
        target_ids = tokenized_target["input_ids"].to(device)
        target_ids[target_ids[:, :] == tokenizer.pad_token_id] = -100

        # 模型前向计算
        outputs = model(
            input_ids=tokenized_input["input_ids"].to(device),
            attention_mask=tokenized_input["attention_mask"].to(device),
            labels=target_ids,
            decoder_attention_mask=tokenized_target["attention_mask"].to(device))

        loss, entropy = outputs[0]  # 获取损失和熵值
        all_entropy.extend(entropy)  # 收集当前批次的熵值
    return all_entropy


def order_scores_function(quad_list, cur_sent, model, tokenizer, device, task):
    """计算所有可能顺序的得分（损失和熵）
    quad_list: List[Dict], 每个元素是一个四元组的所有排列组合
    cur_sent: List[str], 当前句子的词列表
    model: 预训练模型
    tokenizer: 预训练模型的分词器
    device: 计算设备（如cuda或cpu）
    task: 任务名称（用于获取元素令牌）"""

    # 获取任务相关的元素token
    q = get_element_tokens(task)

    # 生成所有可能的顺序排列
    all_orders = permutations(q)
    all_orders_list = []

    # 准备模型输入
    all_targets = []
    all_inputs = []
    cur_sent = " ".join(cur_sent)  # 将句子列表转为字符串

    # 为每种顺序生成输入和目标
    for each_order in all_orders:
        cur_order = " ".join(each_order)
        all_orders_list.append(cur_order)
        cur_target = []
        # 为每个元组获取当前顺序对应的内容
        for each_q in quad_list:
            cur_target.append(each_q[cur_order][0])

        # 收集输入和目标
        all_inputs.append(cur_sent)
        all_targets.append(" ".join(cur_target))

    # 编码输入和目标序列
    tokenized_input = tokenizer.batch_encode_plus(all_inputs,
                                                  max_length=200,
                                                  padding="max_length",
                                                  truncation=True,
                                                  return_tensors="pt")
    tokenized_target = tokenizer.batch_encode_plus(all_targets,
                                                   max_length=200,
                                                   padding="max_length",
                                                   truncation=True,
                                                   return_tensors="pt")
    
    # 处理目标序列（将填充标记替换为-100）
    target_ids = tokenized_target["input_ids"].to(device)

    target_ids[target_ids[:, :] == tokenizer.pad_token_id] = -100
    
    # 模型前向计算
    outputs = model(
        input_ids=tokenized_input["input_ids"].to(device),
        attention_mask=tokenized_input["attention_mask"].to(device),
        labels=target_ids,
        decoder_attention_mask=tokenized_target["attention_mask"].to(device))

    # 获取损失和熵值
    loss, entropy = outputs[0]
    
    # 收集结果
    results = {}
    for i, _ in enumerate(all_orders_list):
        cur_order = all_orders_list[i]
        results[cur_order] = {"loss": loss[i], "entropy": entropy[i]}
    # print(best_quad)
    return results


def choose_best_order_global(sents, labels, model, tokenizer, device, task):
    """全局选择最优元素顺序
    Args:
        sents: 句子列表
        labels: 标签列表
        model: 预训练模型
        tokenizer: 分词器
        device: 计算设备
        task: 任务名称
    Returns:
        排序后的元素顺序列表
    """
    # 获取当前任务的所有元素token
    q = get_element_tokens(task)
    # 生成所有可能的顺序排列
    all_orders = permutations(q)
    all_orders_list = []
    scores = []  # 用于存储每个顺序的总分

    # 初始化所有可能的顺序
    for each_order in all_orders:
        cur_order = " ".join(each_order)  # 将顺序转换为字符串形式
        all_orders_list.append(cur_order)
        scores.append(0)  # 初始化分数为0

    # 遍历每个句子和标签
    for i in range(len(sents)):
        label = labels[i]
        sent = sents[i]

        quad_list = []  # 存储当前句子的所有四元组排列
        
        # 处理每个标签
        for _tuple in label:
            # ASTE任务需要特殊解析
            if task == "aste":
                _tuple = parse_aste_tuple(_tuple, sent)

            # 获取四元组元素
            at, ac, sp, ot = get_task_tuple(_tuple, task)

            # 构建元素字典
            element_dict = {"[A]": at, "[O]": ot, "[C]": ac, "[S]": sp}
            element_list = []
            # 生成带标记的元素列表
            for key in q:
                element_list.append("{} {}".format(key, element_dict[key]))

            # 生成所有可能的元素排列
            x = permutations(element_list)
            permute_object = {}

            # 为每种排列创建映射关系
            for each in x:
                order = []
                content = []
                for e in each:
                    order.append(e[0:4])  # 提取标记部分(如"[A]")
                    content.append(e[4:])  # 提取内容部分
                order_name = " ".join(order)  # 组合成顺序key
                content = " ".join(content)  # 组合成内容
                permute_object[order_name] = [content, " ".join(each)]

            quad_list.append(permute_object)

        # 计算当前句子所有顺序的得分
        order_scores = order_scores_function(quad_list, sent, model, tokenizer,
                                             device, task)
        
        # 累加每个顺序的得分
        for e in order_scores:
            index = all_orders_list.index(e)
            scores[index] += order_scores[e]['entropy']

    # 根据得分排序
    indexes = np.argsort(np.array(scores))  # 获取排序后的索引
    returned_orders = []
    for i in indexes:
        returned_orders.append(all_orders_list[i])

    print("Orders:", returned_orders)
    return returned_orders

# 解析ASTE标签
def parse_aste_tuple(_tuple, sent):
    """解析ASTE任务的标签元组，支持两种格式：
    1. 直接文本格式: ["aspect", "opinion", "sentiment"]
    2. 位置索引格式: [[aspect_start, aspect_end], [opinion_start, opinion_end], "sentiment"]
        索引从0开始：Python风格的索引，第一个词的位置是0
        闭区间：包含起始和结束位置的词
        单词语义：当aspect或opinion是单个词时，可以简写为单个数字
    
    Args:
        _tuple: 待解析的标签元组
        sent: 原始句子(List[str]格式)
        
    Returns:
        解析后的标准三元组格式[aspect, opinion, sentiment]
        
    Raises:
        NotImplementedError: 遇到不支持的数据格式时抛出异常
    """
    if isinstance(_tuple[0], str):
        # 直接文本格式，直接返回
        res = _tuple
    elif isinstance(_tuple[0], list):
        # 位置索引格式，需要从句子中提取文本
        
        # 解析aspect term
        start_idx = _tuple[0][0]  # 起始位置
        end_idx = _tuple[0][-1] if len(_tuple[0]) > 1 else start_idx  # 结束位置
        at = ' '.join(sent[start_idx:end_idx + 1])  # 提取aspect文本
                          # sent[start_idx:end_idx + 1] 是Python列表切片操作：
                          # 获取从start_idx到end_idx(包含)的所有单词
                          # end_idx + 1 因为Python切片是左闭右开区间     
                          # ' '.join() 将切出的单词列表合并成一个字符串         

        # 解析opinion term  
        start_idx = _tuple[1][0]  # 起始位置
        end_idx = _tuple[1][-1] if len(_tuple[1]) > 1 else start_idx  # 结束位置
        ot = ' '.join(sent[start_idx:end_idx + 1])  # 提取opinion文本
        
        res = [at, ot, _tuple[2]]  # 组合成标准三元组
    else:
        print(_tuple)
        raise NotImplementedError("不支持的标签格式")
    return res


def get_task_tuple(_tuple, task):
    if task == "aste":
        at, ot, sp = _tuple
        ac = None
    elif task == "tasd":
        at, ac, sp = _tuple
        ot = None
    elif task in ["asqp", "acos"]:
        at, ac, sp, ot = _tuple
    else:
        raise NotImplementedError

    if sp:
        sp = sentword2opinion[sp.lower()] if sp in sentword2opinion \
            else senttag2opinion[sp.lower()]  # 'POS' -> 'good'
    if at and at.lower() == 'null':  # for implicit aspect term
        at = 'it'

    return at, ac, sp, ot


def add_prompt(sent, orders, task, data_name, args):
    """为输入句子添加提示(prompt)
    Args:
        sent: 原始句子(List[str]格式)
        orders: 元素顺序列表
        task: 任务名称
        data_name: 数据集名称 
        args: 配置参数
    Returns:
        添加提示后的句子(List[str]格式)
    """
    if args.multi_task:
        # 多任务模式下，添加任务和数据集前缀
        sent = [task, ":", data_name, ":"] + sent

    # 根据ctrl_token参数添加控制标记
    if args.ctrl_token == "none":
        pass  # 不添加任何标记
    elif args.ctrl_token == "post":
        sent = sent + orders  # 在句子后添加顺序标记
    elif args.ctrl_token == "pre":
        sent = orders + sent  # 在句子前添加顺序标记
    else:
        raise NotImplementedError
    return sent

# 生成训练目标
def get_para_targets(sents, labels, data_name, data_type, top_k, task, args):
    """生成转述范式下的目标句子
    Args:
        sents: 句子列表(List[List[str]])
        labels: 标签列表(List[List[Tuple]])
        data_name: 数据集名称
        data_type: 数据类型(train/dev/test)
        top_k: 保留的top顺序数
        task: 任务名称
        args: 配置参数
    Returns:
        new_sents: 添加提示后的新句子列表
        targets: 生成的目标句子列表
    """
    targets = []
    new_sents = []
    if task in ['aste', 'tasd']:
        # 对于三元组任务(aste/tasd)，最多保留5种顺序
        # top_k = min(5, top_k)
        top_k = top_k

    # 获取优化后的元素顺序(取前top_k个)
    # optim_orders = get_orders(task, data_name, args, sents, labels)[:top_k]
    # 注意：这里我们获取全部需要的顺序new
    optim_orders = get_orders(task, data_name, args, sents, labels)

    if data_type == "train":
        print(f"[DEBUG] optim_orders({task}/{data_name}) = {optim_orders}")

    # 遍历每个句子和对应的标签
    for i in range(len(sents)):
        label = labels[i]
        cur_sent = sents[i]
        cur_sent_str = " ".join(cur_sent)  # 将句子转为字符串

        # ASTE任务需要特殊解析
        if task == 'aste':
            assert len(label[0]) == 3   # 确保是三元组 
            parsed_label = []
            for _tuple in label:
                # 解析ASTE元组(支持文本和位置索引两种格式)
                parsed_tuple = parse_aste_tuple(_tuple, sents[i])
                parsed_label.append(parsed_tuple)
            label = parsed_label

        # 如果需要按出现顺序排序标签（aste任务也需要，如果需要排序）
        # 排序ASTE任务中的标签，通过元素在句子中的位置来排序
        if args.sort_label and len(label) > 1:
            label_pos = {}
            for _tuple in label:
                # 获取四元组元素(aspect, opinion等)
                at, ac, sp, ot = get_task_tuple(_tuple, task)

                # 计算aspect/opinion在句子中的最后出现位置
                # find（）函数计算的是字符位置，而不是单词位置
                # index（）函数计算单词位置
                at_pos = cur_sent_str.find(at) if at else -1
                ot_pos = cur_sent_str.find(ot) if ot else -1
                last_pos = max(at_pos, ot_pos)
                last_pos = 1e4 if last_pos < 0 else last_pos  # 处理未找到的情况
                label_pos[tuple(_tuple)] = last_pos
            
            # 按出现位置排序标签
            new_label = [
                list(k)
                for k, _ in sorted(label_pos.items(), key=lambda x: x[1])
            ]
            label = new_label

        # 为每个标签生成所有可能的排列组合,结果存在quad_list中
        quad_list = []
        for _tuple in label:
            at, ac, sp, ot = get_task_tuple(_tuple, task)
            element_dict = {"[A]": at, "[O]": ot, "[C]": ac, "[S]": sp}
            token_end = 3  # 标记长度(如"[A]"长度为3)

            # 生成带标记的元素列表
            element_list = []
            for key in optim_orders[0].split(" "):  # 按照最优顺序生成元素，.split(" ")是将字符串按照空格分割成列表
                element_list.append("{} {}".format(key, element_dict[key]))  # 对于每个标记key，从element_dict中获取对应的元素值

            # 生成所有排列组合
            x = permutations(element_list)   # 是python的一个函数，用于生成列表的所有排列组合
            permute_object = {}  # 存储当前标签的所有排列组合结果
            for each in x:   # 遍历每种排列组合
                order = []   # 存储标记顺序
                content = []   # 存储内容部分
                for e in each:
                    order.append(e[0:token_end])  # 提取标记部分
                    content.append(e[token_end:])  # 提取内容部分
                order_name = " ".join(order)  # 组合顺序作为key
                content = " ".join(content)  # 组合内容
                permute_object[order_name] = [content, " ".join(each)]

            quad_list.append(permute_object)

        # 为每种优化顺序  o  生成目标和添加提示后的句子
        # for o in optim_orders:
        #     tar = []  # 初始化空列表用于存储当前顺序下的目标内容
        #     for each_q in quad_list:    # 遍历quad_list 中的每个四元组排列组合 each_q[o][1]
        #         tar.append(each_q[o][1])  # 获取对应顺序的内容

        #     targets.append(" [SSEP] ".join(tar))  # 用分隔符连接多个四元组并添加到targets列表
        #     # 添加提示(prompt)
        #     new_sent = add_prompt(cur_sent, o.split(), task, data_name, args)
        #     new_sents.append(new_sent)


        # # === 核心修复：锚点+随机增强策略 (Anchor + Random Augmentation) ===
        
        # if data_type == 'train':
        #     # 训练阶段：
        #     # 1. 始终保留 Rank-1 (Anchor)，保证基础语义学习的稳定性
        #     selected_orders = [optim_orders[0]]
            
        #     # 2. 如果 K>1，额外随机采样 1 个辅助视图 (Auxiliary)，提升对 Prompt 的鲁棒性
        #     # 相比全量增强(x6)，这种 x2 的策略能有效防止 Laptop14 过拟合
        #     if top_k > 1:
        #         # 从剩下的视图中随机选一个
        #         candidates = optim_orders[1:top_k]
        #         if candidates:
        #             selected_orders.append(random.choice(candidates))
        # else:
        #     # 测试/验证阶段：始终使用全部 Top-K 视图，用于投票
        #     selected_orders = optim_orders[:top_k]

        # === 视图采样策略：由 args.view_sampling 控制 ===
        # 先按 top_k 截一下，避免不必要的视图
        cur_orders = optim_orders[:top_k] if top_k > 0 else optim_orders
        if len(cur_orders) == 0:
            continue

        if data_type != 'train':
            # dev/test：统一用全部 top_k 视图，方便 multi_path + vote
            selected_orders = cur_orders
        else:
            # TRAIN 阶段根据 view_sampling 决定用哪些视图
            vs = getattr(args, "view_sampling", "anchor_rand")

            if vs == "all":
                # 原始 MVP：训练也展开所有 top_k 视图
                selected_orders = cur_orders 
            elif vs == "anchor_only":
                # 只用 rank-1 视图
                selected_orders = [cur_orders[0]]

            elif vs == "anchor_rand":    # 新版：Anchor + 1 random（受 seed 控制）
                selected_orders = [cur_orders[0]]
                if len(cur_orders) > 1:
                    rnd = random.Random(args.seed + i)
                    rand_view = rnd.choice(cur_orders[1:])
                    selected_orders.append(rand_view)

            elif vs == "legacy_anchor_rand":  # 旧版：复刻你之前的 anchor+random
                selected_orders = [cur_orders[0]]
                if top_k > 1:
                    candidates = cur_orders[1:top_k]
                    if candidates:
                        selected_orders.append(random.choice(candidates))


        # 统一生成
        for o in selected_orders:
            tar = []
            for each_q in quad_list:
                tar.append(each_q[o][1])
            targets.append(" [SSEP] ".join(tar))
            new_sent = add_prompt(cur_sent, o.split(), task, data_name, args)
            new_sents.append(new_sent)        
        
    return new_sents, targets


def get_para_targets_dev(sents, labels, data_name, task, args):
    """
    Obtain the target sentence under the paraphrase paradigm
    为训练集和测试集生成转述范式下的目标句子和添加提示后的输入句子
        Args:
        sents: 句子列表(List[List[str]])
        labels: 标签列表(List[List[Tuple]])
        data_name: 数据集名称
        task: 任务名称(aste/tasd/asqp/aocs)
        args: 配置参数
    Returns:
        new_sents: 添加提示后的新句子列表
        targets: 生成的目标句子列表
    """
    new_sents = []
    targets = []
    # 获取优化后的元素顺序（只取第一个最优顺序）
    optim_orders = get_orders(task, data_name, args, sents=None, labels=None)
    top_order = optim_orders[0].split(" ")  # 将最优顺序字符串转换为列表

    # 遍历每个句子和对应的标签
    for sent, label in zip(sents, labels):
        all_quad_sentences = []   # 存储当前句子所有四元组的目标表示

        # 处理每个标签元组
        for _tuple in label:
            # parse ASTE tuple
            if task == "aste":
                _tuple = parse_aste_tuple(_tuple, sent)

            at, ac, sp, ot = get_task_tuple(_tuple, task)

            element_dict = {"[A]": at, "[O]": ot, "[C]": ac, "[S]": sp}
            element_list = []

            # 按照最优顺序生成带标记的元素列表
            for key in top_order:
                element_list.append("{} {}".format(key, element_dict[key]))

            # 将当前四元组转为字符串形式
            one_quad_sentence = " ".join(element_list)
            all_quad_sentences.append(one_quad_sentence)
        
        # 用分隔符连接所有的四元组作为最终目标
        target = ' [SSEP] '.join(all_quad_sentences)
        targets.append(target)

        # add prompt
        sent = add_prompt(sent, top_order, task, data_name, args)

        new_sents.append(sent)
    return new_sents, targets


def get_transformed_io(data_path, data_name, data_type, top_k, args):
    """
    主转换函数，根据任务类型转换输入输出
    Args:
        data_path: 数据文件路径
        data_name: 数据集名称
        data_type: 数据类型(train/dev/test)
        top_k: 保留的top顺序数
        args: 配置参数
    Returns:
        new_inputs: 转换后的输入句子列表
        targets: 转换后的目标句子列表
    """
    # 从文件中读取原始数据
    tasks, datas, sents, labels = read_line_examples_from_file(
        data_path, args.task, args.dataset, args.lowercase)

    # 原始输入就是句子本身(创建副本避免修改原数据)
    inputs = [s.copy() for s in sents]

    # 低资源设置(当data_ratio控制训练数据采样比列的参数，不为1.0则随机采样部分数据)
    if data_type == 'train' and args.data_ratio != 1.0:
        num_sample = int(len(inputs) * args.data_ratio)  # 计算采样数量
        # 随机采样指定数量的样本
        sample_indices = random.sample(list(range(0, len(inputs))), num_sample)  # 随机采样样本索引
        sample_inputs = [inputs[i] for i in sample_indices]  # 获取采样后的输入
        sample_labels = [labels[i] for i in sample_indices]  # 获取采样后的标签
        inputs, labels = sample_inputs, sample_labels   # 替换为采样后的数据
        print(
            f"Low resource: {args.data_ratio}, total train examples = {num_sample}")
        # 如果样本数很少(<=20)，打印标签用于调试
        if num_sample <= 20:
            print("Labels:", sample_labels)

    # 根据数据类型选择不同的转换方式
    if data_type == "train" or args.eval_data_split == "dev" or data_type == "test":
        # 训练集/开发集/测试集使用完整转换(生成多种顺序)
        new_inputs, targets = get_para_targets(inputs, labels, data_name,
                                               data_type, top_k, args.task,
                                               args)
    else:
        # 其他情况使用简化转换(只使用最优顺序)
        new_inputs, targets = get_para_targets_dev(inputs, labels, data_name,
                                                   args.task, args)

    # 打印转换前后的数据量
    print(len(inputs), len(new_inputs), len(targets))
    return new_inputs, targets


def get_transformed_io_unified(data_path, task_name, data_name, data_type,
                               top_k, args):
    """
    统一格式数据的主转换函数，根据任务类型转换输入输出（支持多任务）
    Args:
        data_path: 数据文件路径
        task_name: 任务名称
        data_name: 数据集名称
        data_type: 数据类型(train/dev/test)
        top_k: 保留的top顺序数
        args: 配置参数
    Returns:
        new_inputs: 转换后的输入句子列表
        targets: 转换后的目标句子列表
    """
    # 从文件中读取原始数据（统一格式，每行包含任务和数据名称）
    tasks, datas, sents, labels = read_line_examples_from_file(
        data_path, task_name, data_name, lowercase=args.lowercase)
    
    # 创建句子列表的副本（避免修改原始数据）
    sents = [s.copy() for s in sents]
    
    # 初始化结果列表
    new_inputs, targets = [], []
    
    # 遍历每个样本（任务、数据、句子、标签）
    for task, data, sent, label in zip(tasks, datas, sents, labels):
        # 根据数据类型选择转换方式
        if data_type == "train" or (data_type == "test" and args.multi_path):
            # 训练集或测试集(多路径模式)：使用完整转换(生成多种顺序)
            new_input, target = get_para_targets([sent], [label], data,
                                                 data_type, top_k, task, args)
        else:
            # 其他情况：使用简化转换(只使用最优顺序)
            new_input, target = get_para_targets_dev([sent], [label], data,
                                                     task, args)
        
        # 将结果添加到总列表
        new_inputs.extend(new_input)
        targets.extend(target)

    # 打印转换统计信息
    print("Ori sent size:", len(sents))  # 原始句子数量
    print("Input size:", len(new_inputs), len(targets))  # 转换后的输入/目标数量
    print("Examples:")
    print(new_inputs[:10])  # 打印前10个输入示例
    print(targets[:10])     # 打印前10个目标示例

    return new_inputs, targets

# 构建最终数据集
class ABSADataset(Dataset):
    """情感分析数据集类，继承自PyTorch的Dataset
    功能：
    1. 加载和预处理数据
    2. 将文本转换为模型可处理的token IDs
    3. 支持批量处理和迭代
    """

    def __init__(self,
                 tokenizer,
                 task_name,
                 data_name,
                 data_type,
                 top_k,
                 args,
                 max_len=128):
        """初始化数据集
        Args:
            tokenizer: 预训练模型的分词器
            task_name: 任务名称(如aste/tasd/asqp/aocs)
            data_name: 数据集名称
            data_type: 数据类型(train/dev/test)
            top_k: 保留的top顺序数
            args: 配置参数对象
            max_len: 最大序列长度(默认128)
        """
        # 构建数据文件路径
        self.data_path = f'{args.data_path}/{task_name}/{data_name}/{data_type}.txt'
        self.max_len = max_len  # 序列最大长度
        self.tokenizer = tokenizer  # 分词器
        self.task_name = task_name  # 任务名称
        self.data_name = data_name  # 数据集名称
        self.data_type = data_type  # 数据类型
        self.args = args  # 配置参数
        self.top_k = top_k  # 保留的顺序数

        # 初始化存储容器
        self.inputs = []  # 存储tokenized后的输入
        self.targets = []  # 存储tokenized后的目标

        # 构建数据集
        self._build_examples()

    def __len__(self):
        """返回数据集大小"""
        return len(self.inputs)

    def __getitem__(self, index):
        """获取单个样本
        Args:
            index: 样本索引
        Returns:
            包含以下字段的字典:
            - source_ids: 输入序列的token IDs
            - source_mask: 输入序列的attention mask
            - target_ids: 目标序列的token IDs
            - target_mask: 目标序列的attention mask
        """
        # 获取输入和目标数据
        source_ids = self.inputs[index]["input_ids"].squeeze()
        target_ids = self.targets[index]["input_ids"].squeeze()

        # 获取attention masks(可能需要压缩维度)
        src_mask = self.inputs[index]["attention_mask"].squeeze()
        target_mask = self.targets[index]["attention_mask"].squeeze()

        return {
            "source_ids": source_ids,
            "source_mask": src_mask,
            "target_ids": target_ids,
            "target_mask": target_mask
        }
            
    def _build_examples(self):
        """构建数据集的核心方法
        1. 根据是否多任务选择不同的数据转换函数
        2. 对每个样本进行tokenization
        3. 存储处理后的结果
        """
        # 根据是否多任务选择数据转换函数
        if self.args.multi_task:
            inputs, targets = get_transformed_io_unified(
                self.data_path, self.task_name, self.data_name, self.data_type,
                self.top_k, self.args)
        else:
            inputs, targets = get_transformed_io(
                self.data_path, self.data_name,
                self.data_type, self.top_k, self.args)

        # 对每个样本进行tokenization
        for i in range(len(inputs)):
            input = ' '.join(inputs[i])  # 将输入列表转为字符串
            target = targets[i]  # 获取目标字符串

            # 对输入进行tokenization
            tokenized_input = self.tokenizer.batch_encode_plus(
                [input],
                max_length=self.max_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt")
            
            # 设置目标序列的最大长度(测试集使用更长长度)
            target_max_length = 1024 if self.data_type == "test" else self.max_len

            # 对目标进行tokenization
            tokenized_target = self.tokenizer.batch_encode_plus(
                [target],
                max_length=target_max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt")

            # 存储处理结果
            self.inputs.append(tokenized_input)
            self.targets.append(tokenized_target)

