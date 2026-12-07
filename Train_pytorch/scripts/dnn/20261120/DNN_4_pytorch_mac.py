#------DNN_4_pytorch_mac.py------
#------2026_11_20_Brinley_Hong------
import datetime  # 导入日期时间模块，用于按当前日期命名模型保存目录
import glob  # 通配符匹配文件路径（脚本中预留，暂未直接使用）
import os  # 读写环境变量（如 TRAIN_CSV）及进行路径相关操作
import pickle  # 序列化保存 LabelEncoder 等推理必需对象
import random  # 用于设置 Python 内置随机种子
from pathlib import Path  # 面向对象的路径处理，用于获取脚本所在目录


#rasterio 仅在推理/坐标变换时需要，训练阶段不使用；缺失时不应阻塞训练
try:  # 尝试导入栅格库
    import rasterio  # 栅格数据处理库（用于 CRS/坐标变换，当前脚本预留）
    from rasterio.crs import CRS  # 导入坐标系（CRS）类
    from rasterio.warp import transform  # 导入坐标变换函数
except ModuleNotFoundError:  # 未安装 rasterio 时给出提示而不中断训练
    rasterio = None  # 置空，训练流程不受影响
    CRS = None  # 置空
    transform = None  # 置空
    print("[提示] 未安装 rasterio，训练流程不受影响；仅推理/坐标变换功能不可用")  # 打印提示
from sklearn.preprocessing import LabelEncoder  # 标签编码器，将类别字符串映射为整数编号
from sklearn.utils.class_weight import compute_class_weight  # 计算类别权重（balanced 策略）
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score  # 训练结束后评估用指标

import numpy as np  # 数值计算库
import pandas as pd  # 表格数据处理库
import torch  # PyTorch 深度学习框架
import torch.nn as nn  # 神经网络模块（层、损失、容器等）
import torch.nn.functional as F  # 函数式接口（one_hot 等）

#随机种子参数42
SEED = 42  # 全局随机种子取值，保证实验可复现
random.seed(SEED)  # 设置 Python 内置 random 的随机种子
np.random.seed(SEED)#numpy随机种子
torch.manual_seed(SEED)#cpu随机种子，无条件设置


#检测设备：本脚本仅在 macOS Apple Silicon 的 MPS 上运行
_mps = getattr(torch.backends, "mps", None)#getattr()函数用于获取对象的属性值
if _mps is None or not _mps.is_available():  # 无 MPS 后端或不可用
    raise RuntimeError("未检测到可用的 MPS 后端：请在 Apple Silicon macOS 上运行本脚本")
DEVICE = torch.device("mps")  # 固定使用 MPS，不再回退 CUDA/CPU
torch.mps.manual_seed(SEED)  # 设置 MPS 侧随机种子（仅影响 MPS 上的随机算子）

#把 Keras 里的超参集中成字典
CONFIG = {  # 集中管理所有超参数，便于统一调整
    "hidden_dims": [256, 128, 64, 32],  # 隐藏层各层神经元数量，逐层递减
    "dropout": 0.3,  # Dropout 丢弃概率
    "l2": 0.001,#L2正则化参数
    "bn_momentum": 0.01,#BatchNorm的momentum参数
    "bn_eps": 1e-3, #BatchNorm的epsilon参数
    "lr": 1e-3,#学习率
    "adam_eps": 1e-7,#Adam的epsilon参数
    "batch_size": 64,#批量大小，代表每次训练时使用的样本数量，默认64
    "max_epochs": 500,#最大轮数，默认500轮
    "early_stop_patience": 30,#早停耐心轮数，默认30轮
    "early_stop_mode": "min",#早停模式，默认min，即最小化损失函数
    "early_stop_best": True,#是否保存最佳模型，默认True
    "early_stop_verbose": 1,#早停是否打印信息，默认1，即打印早停信息
    "lr_patience": 10,#学习率衰减耐心轮数，默认10轮
    "lr_factor": 0.5,#学习率衰减因子，默认0.5
    "focal_gamma": 2,#Focal Loss的gamma参数，默认2.0
    "focal_alpha": 0.25,#Focal Loss的alpha参数，默认0.25
}

#定义MLP模型
#MLP模型的前向传播函数
class MLP(nn.Module):  # 多层感知机模型，继承 nn.Module
    def __init__(self, input_dim, num_classes, hidden_dims, dropout, bn_momentum, bn_eps):
        super().__init__()#初始化父类的__init__方法
        layers = []  # 用于顺序存放各网络层的列表
        prev_dim = input_dim#输入维度
        #循环遍历hidden_dims列表，构建隐藏层（共len(hidden_dims)个层）
        for hidden_dim in hidden_dims:  # 逐层构建隐藏层
            layers.append(nn.Linear(prev_dim, hidden_dim))#全连接层
            layers.append(nn.ReLU())#ReLU激活函数
            layers.append(nn.BatchNorm1d(hidden_dim, momentum=bn_momentum, eps=bn_eps))#BatchNorm层
            layers.append(nn.Dropout(dropout))#dropout层
            prev_dim = hidden_dim#更新prev_dim为当前hidden_dim
        layers.append(nn.Linear(prev_dim, num_classes))#输出层，先不放softmax层，L2正则化也未添加
        self.net = nn.Sequential(*layers)#将所有层组合成一个Sequential模型
        self._init_weights()  # 按 Keras Dense 默认方式初始化权重

    def _init_weights(self):  # 对齐 Keras：kernel_initializer='glorot_uniform'，bias_initializer='zeros'
        for m in self.modules():  # 遍历所有子模块
            if isinstance(m, nn.Linear):  # 仅处理全连接层
                nn.init.xavier_uniform_(m.weight)  # Glorot 均匀分布，等价 keras glorot_uniform
                nn.init.zeros_(m.bias)  # 偏置初始化为 0

    def forward(self, x):  # 定义前向传播
        return self.net(x)#返回模型的前向传播结果

#定义模型构建函数
def build_model(input_dim, num_classes):  # 根据输入维度与类别数构建 MLP 模型
    return MLP(  # 返回实例化的 MLP 模型
        input_dim = input_dim,  # 输入特征维度
        num_classes = num_classes,  # 输出类别数
        hidden_dims = CONFIG["hidden_dims"],  # 隐藏层结构取自配置
        dropout = CONFIG["dropout"],  # Dropout 概率取自配置
        bn_momentum = CONFIG["bn_momentum"],  # BatchNorm momentum 取自配置
        bn_eps = CONFIG["bn_eps"],  # BatchNorm eps 取自配置
    )

#定义MultiCategoryFocalLoss损失函数
class MultiCategoryFocalLoss(nn.Module):  # 多类别 Focal Loss，缓解类别不平衡
    def __init__(self, gamma = 2.0, alpha = 0.25, class_weights = None, epsilon = 1e-7):
        super().__init__()#初始化父类的__init__方法
        self.gamma = float(gamma)  # 聚焦参数 gamma，控制对难易样本的调节力度
        self.alpha = float(alpha)  # 平衡参数 alpha，调节正负样本权重
        self.epsilon = float(epsilon)  # 数值稳定的小量，防止 log(0)
        if class_weights is not None:  # 若提供了类别权重
            weights = np.array(  # 构造权重数组
                [class_weights.get(i,1.0) for i in range(len(class_weights))],  # 按类别索引取权重，缺省为 1.0
                dtype=np.float32,  # 统一为 float32
            )#将class_weights转换为numpy数组
            self.register_buffer("class_weights", torch.tensor(weights))#将class_weights注册为模型的缓冲区，用于在前向传播中使用
        else:  # 未提供类别权重
            self.register_buffer("class_weights", None)  # 注册为空的缓冲区

    def forward(self, logits, target):  # 前向计算损失
        num_classes = logits.size(1)#获取类别数量
        probs = torch.softmax(logits, dim=1)#将logits转换为概率分布
        y_true = F.one_hot(target, num_classes = num_classes).float()#将target转换为one-hot编码
        y_pred = torch.clamp(probs, self.epsilon, 1.0 - self.epsilon)#将概率分布限制在(self.epsilon, 1.0 - self.epsilon)之间，避免log(0)错误
        alpha_t = y_true * self.alpha + (1.0 - y_true) * (1.0 - self.alpha)#alpha_t代表每个样本的权重，用于调整损失函数的敏感度
        y_t = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)#y_t代表每个样本的预测概率，用于计算Focal Loss
        ce = -torch.log(y_t)#计算交叉熵损失
        weight = torch.pow(1.0 - y_t, self.gamma)#这里和alpha_t的区别是，
        #这里对预测概率y_t进行指数衰减，
        #用于调整损失函数的敏感度，对预测概率低的样本进行惩罚
        fl = alpha_t * weight * ce#计算Focal Loss
        if self.class_weights is not None:  # 若存在类别权重
            fl = fl * self.class_weights#将Focal Loss乘以class_weights，用于调整不同类别的损失  
        return fl.mean()#返回平均损失值

#定义L2正则化损失函数
def l2_penalty(model, l2_lambda):  # 计算隐藏层权重的 L2 正则化惩罚项
    #获取模型的所有全连接层（不包括输出层）
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]  # 收集所有 nn.Linear 层
    #初始化L2正则化损失为0
    #将penalty的设备设置为模型参数的设备，确保在训练时使用相同的设备
    penalty = torch.zeros((), device = next(model.parameters()).device)  # 初始化标量惩罚为 0，并放到模型所在设备
    #循环遍历所有全连接层（不包括输出层）
    for layer in linear_layers[:-1]:  # 排除最后一层（输出层），仅正则化隐藏层
        penalty += torch.sum(layer.weight ** 2)  # 累加各层权重平方和
    return l2_lambda * penalty  # 乘以正则化系数后返回

### 训练并评估单个模型（早停、学习率衰减监控训练） ###
def train_and_evaluate(x_train, y_train, num_classes):  # 训练单个模型并返回
    class_counts = np.unique(y_train, return_counts=True)[1]  # 统计各类别样本数量
    baseline_acc = np.max(class_counts) / len(y_train)  # 盲猜最大类别的基准准确率
    print(f" [基准提示] 全猜样本量最大类别的准确率（dummy baseline）应为：{baseline_acc:.4f}")  # 打印基准准确率
    print(f"[训练开始] 样本数={len(y_train)}, 特征数={np.asarray(x_train).shape[1]}, 类别数={num_classes}, batch={CONFIG['batch_size']}, 最大轮数={CONFIG['max_epochs']}", flush=True)  # 打印本次训练规模

    class_weights_array = compute_class_weight(class_weight='balanced', classes = np.arange(num_classes), y = y_train)  # 计算 balanced 类别权重
    class_weights = dict(enumerate(class_weights_array))  # 将权重数组转为 {类别索引: 权重} 字典

    #将训练数据转换为torch张量
    #将x_train和y_train转换为float32和int64类型，分别表示输入特征和目标标签
    x_tensor = torch.tensor(np.asarray(x_train, dtype=np.float32)).to(DEVICE)  # 先在 CPU 建 float32 张量再搬到 MPS（MPS 不支持 float64）
    y_tensor = torch.tensor(np.asarray(y_train, dtype=np.int64)).to(DEVICE)  # 标签同样先建 CPU 张量再搬到 MPS

    #构建模型
    model = build_model(x_tensor.shape[1], num_classes).to(DEVICE)  # 按特征维度与类别数构建并迁移到设备
    #定义损失函数
    criterion = MultiCategoryFocalLoss(gamma=CONFIG["focal_gamma"], alpha=CONFIG["focal_alpha"], class_weights=class_weights).to(DEVICE)#损失函数需搬到 MPS：class_weights 是注册缓冲区，不搬会与 logits 设备不一致
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"], betas=(0.9, 0.999), eps=CONFIG["adam_eps"])#betas/eps 与 Keras Adam 默认值一致
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=CONFIG["lr_factor"], patience=CONFIG["lr_patience"], threshold=0.0, threshold_mode="abs", cooldown=0, min_lr=0.0)#threshold=0 且绝对比较，等价 Keras 的 min_delta=0
    #其中，mode="min"表示监控最小损失，factor=CONFIG["lr_factor"]表示学习率衰减因子，patience=CONFIG["lr_patience"]表示学习率衰减的耐心轮数

    #初始化训练参数
    best_loss = np.inf  # 最佳（最小）损失，初始为无穷大
    best_state = None  # 最佳模型权重快照
    patience_cnt = 0  # 早停计数器
    n_epochs = 0  # 实际训练轮数
    final_loss = np.nan  # 最终损失
    final_acc = np.nan  # 最终精度

    ### 最重要一环，对于每个训练轮数，训练模型 ###
    for epoch in range(CONFIG["max_epochs"]):  # 遍历最大轮数
        model.train()  # 切换到训练模式（启用 Dropout/BatchNorm）
        perm = np.random.permutation(len(x_tensor))  # 打乱样本顺序
        epoch_loss = 0.0  # 初始化累计本轮损失
        correct = 0  # 初始化累计预测正确数
        batches = [perm[s:s + CONFIG["batch_size"]] for s in range(0, len(perm), CONFIG["batch_size"])]  # 按 batch_size 切分索引

        #尾批只有1个样本时BatchNorm1d会报错，合并到上一批
        if len(batches) > 1 and len(batches[-1]) == 1:  # 若最后一个 batch 只有 1 个样本
            batches[-2] = np.concatenate([batches[-2], batches[-1]])  # 合并到倒数第二个 batch
            batches.pop()  # 移除最后的单样本 batch
        for idx in batches:  # 遍历每个 batch 的样本索引
            idx_t = torch.as_tensor(idx, device=DEVICE)  # 索引张量必须与数据同设备，否则 MPS 高级索引会报错
            xb = x_tensor[idx_t]  # 取出当前 batch 特征
            yb = y_tensor[idx_t]  # 取出当前 batch 标签
            optimizer.zero_grad()#清空梯度
            logits = model(xb)  # 前向传播得到 logits
            loss = criterion(logits, yb) + l2_penalty(model, CONFIG["l2"])  # 总损失 = Focal Loss + L2 正则
            loss.backward()  # 反向传播计算梯度
            optimizer.step()  # 更新模型参数
            epoch_loss += loss.item() * len(idx)  # 累加加权损失
            correct += (logits.argmax(dim=1) == yb).sum().item()  # 累计正确预测数
        epoch_loss /= len(x_tensor)  # 计算本轮平均损失
        epoch_acc = correct / len(x_tensor)  # 计算本轮准确率
        scheduler.step(epoch_loss)  # 依据本轮损失更新学习率

        n_epochs = epoch + 1  # 记录当前轮数
        final_loss = epoch_loss  # 更新最终损失
        final_acc = epoch_acc  # 更新最终精度

        if epoch_loss < best_loss:  # 若本轮损失更优
            best_loss = epoch_loss  # 更新最佳损失
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}  # 保存最佳权重快照
            patience_cnt = 0  # 重置早停计数
        else:  # 若未改善
            patience_cnt += 1  # 早停计数加 1
            if patience_cnt >= CONFIG["early_stop_patience"]:  # 达到耐心阈值（等价 Keras patience=30）
                if CONFIG["early_stop_verbose"]:  # 对应 Keras EarlyStopping(verbose=1)
                    print(f"早停触发：连续 {patience_cnt} 轮损失未改善，停止于第 {n_epochs} 轮")  # 打印早停信息
                break  # 提前停止训练

    if CONFIG["early_stop_best"] and best_state is not None:  # 对应 Keras restore_best_weights=True
        model.load_state_dict(best_state)  # 回滚到最佳权重

    improvement = final_acc - baseline_acc  # 相对基准的改进量
    print(f"训练轮数: {n_epochs}, 最终训练精度: {final_acc:.4f}, 较baseline改进: {improvement:.4f}, 最终损失: {final_loss:.4f}")  # 打印训练结果

    #训练结束后评估：仅做前向推理，不参与训练，因此不会改变模型精度
    model.eval()  # 切到推理模式，关闭 Dropout 并使用 BatchNorm 滑动统计量
    with torch.no_grad():  # 评估不需要梯度
        train_pred = model(x_tensor).argmax(dim=1).cpu().numpy()  # 全部训练样本的预测类别
    train_true = y_tensor.cpu().numpy()  # 真实标签
    acc = accuracy_score(train_true, train_pred)  # 训练集准确率
    macro_f1 = f1_score(train_true, train_pred, average='macro', zero_division=0)  # 宏平均 F1（对不平衡更敏感）
    print(f"[训练集评估] accuracy={acc:.4f}, macro-F1={macro_f1:.4f}（这是样本内精度，不代表泛化能力）")  # 打印总体指标
    print(classification_report(train_true, train_pred, zero_division=0))  # 打印各类 precision/recall/F1/support
    print(confusion_matrix(train_true, train_pred))  # 打印混淆矩阵
    return model  # 返回训练好的模型

def save_model(model, save_dir, name, encoder=None):  # 保存 PyTorch 模型权重（对应原脚本的 h5 保存）
    save_dir = Path(save_dir)  # 统一为 Path 对象
    save_dir.mkdir(parents=True, exist_ok=True)  # 确保目录存在
    name = name.replace(' ', '')  # 文件名去空格，与原脚本一致
    ckpt_path = save_dir / f'{name}.pt'  # 权重文件路径
    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}  # 先拷到 CPU 再保存，避免 MPS 张量序列化问题
    torch.save(state_dict, ckpt_path)  # 保存权重
    if encoder is not None:  # 小类模型需同时保存标签编码器
        with open(save_dir / f'{name}_encoder.pkl', 'wb') as f:  # 打开编码器文件
            pickle.dump(encoder, f)  # 序列化保存编码器
    print(f"模型已保存到: {ckpt_path}")  # 打印保存路径
    return ckpt_path  # 返回保存路径

def get_eng_formation_map(class_mapping_path, class_mapping_df):  # 构造 大类中文名 -> 英文名 映射
    if class_mapping_df is None or 'Eng_Formation' not in class_mapping_df.columns:  # 缺少英文名列时重新读取
        class_mapping_df = pd.read_csv(class_mapping_path, encoding='utf-8-sig')  # 读取映射表
    return dict(zip(class_mapping_df['Formation'], class_mapping_df['Eng_Formation']))  # 返回字典映射

def train_and_save_all_models(X_train, num_train, formation_y_train, formation_encoder, eng_formation_map, save_dir):  # 训练并保存大类与小类全部模型
    #全局（所有小类）多数类基准准确率
    all_class_counts = np.unique(num_train, return_counts=True)[1]  # 统计所有小类样本数
    global_majority_count = np.max(all_class_counts)  # 最多类别的样本数
    global_baseline_acc = global_majority_count / len(num_train)  # 全局盲猜基准准确率
    print("="*60)  # 打印分隔线
    print(f"[全局基准提示] 如果将模型视为整体，直接盲猜全样本中数量最大的小类：")  # 提示信息
    print(f"全局最常见小类样本数: {global_majority_count} / 总样本数: {len(num_train)}")  # 打印最多类别样本数与总数
    print(f"全局瞎猜基准准确率 (Overall Baseline): {global_baseline_acc:.4f}")  # 打印全局基准准确率
    print("="*60)  # 打印分隔线

    #训练大类模型
    num_formation_classes = len(np.unique(formation_y_train))  # 大类（Formation）类别数
    print(f"大类（Formation）类别数: {num_formation_classes}")  # 打印大类类别数
    formation_model = train_and_evaluate(X_train, formation_y_train, num_formation_classes)  # 训练大类模型
    print('大类训练结束')  # 打印提示
    save_model(formation_model, save_dir, 'formation_model')  # 保存大类模型

    #训练并保存小类模型
    small_class_models = {}  # 存放各小类模型与编码器的字典
    for idx, formation in enumerate(formation_encoder.classes_):  # 遍历每个大类
        mask = (formation_y_train == idx)  # 属于当前大类的样本掩码
        X_sub = X_train[mask]  # 当前大类对应的特征子集
        y_sub = num_train[mask]  # 当前大类对应的原始小类标签
        num_encoder = LabelEncoder()  # 为当前大类新建小类编码器
        y_sub_encoded = num_encoder.fit_transform(y_sub)  # 编码小类标签为连续整数
        n_classes = len(np.unique(y_sub_encoded))  # 当前大类下的小类数
        if n_classes == 1:  # 若只有一个小类
            print(f"大类[{formation}] 只有一个小类，无需训练模型")  # 提示无需训练
            continue  # 跳过
        print(f"大类[{formation}]，小类数: {n_classes}")  # 打印大类及小类数
        model = train_and_evaluate(X_sub, y_sub_encoded, n_classes)  # 训练该大类的小类模型
        eng_name = eng_formation_map.get(formation, str(formation)).replace(' ', '')  # 取英文名并去除空格用于命名
        save_model(model, save_dir, f'small_class_model_{eng_name}', num_encoder)  # 保存小类模型及编码器
        small_class_models[formation] = (model, num_encoder)  # 记录模型与编码器
    print('全部模型保存完毕')  # 打印提示
    return formation_model, small_class_models  # 返回大类模型与小类模型字典

#读取与预处理数据：训练表已含预提取特征，自动识别特征列并编码大类标签
def load_and_prepare_data(train_csv, class_mapping):  # 读取并预处理训练数据；class_mapping 用于补全标签
    META_COLS = ['Index', 'Alliance', 'X', 'Y']  # 元数据列名列表
    LABEL_COLS = ['Formation', 'num']  # 标签列名列表（大类与小类）

    print(f"读取训练表: {train_csv}")  # 打印读取路径
    df = pd.read_csv(train_csv, encoding='utf-8-sig')  # 读取 CSV（含 BOM 编码）

    if df.empty:  # 若数据为空
        raise ValueError(f"训练表 {train_csv} 为空")  # 抛出异常

    #等价原 notebook 的 merge：训练表只有 Alliance，需按 Alliance 左连接补全 Formation/num
    if any(c not in df.columns for c in LABEL_COLS):  # 仅当训练表缺少标签列时才合并
        n_before = len(df)  # 合并前行数
        df = df.merge(class_mapping[['Alliance', 'num', 'Formation']], on='Alliance', how='left')  # 左连接补全标签
        if len(df) != n_before:  # 映射表 Alliance 有重复会导致样本膨胀
            raise ValueError(f"合并后行数由 {n_before} 变为 {len(df)}，映射表 Alliance 存在重复")  # 抛出异常

    #特征列 = 除元数据列与标签列之外的所有列，严格保持CSV原始列顺序
    feature_cols = [c for c in df.columns if c not in META_COLS and c not in LABEL_COLS]  # 筛选特征列
    if not feature_cols:  # 若没有特征列
        raise ValueError("训练表中未找到特征列")  # 抛出异常
    print(f"特征列nums: {len(feature_cols)}")  # 打印特征列数量

    #标签缺失清洗（原 notebook 无此步；仅在 Alliance 匹配不到映射表时才会删行并打印警告）
    n_missing = int(df['Formation'].isna().sum() + df['num'].isna().sum())  # 统计标签缺失单元格数
    if n_missing:  # 有缺失才处理，正常数据不触发，样本量与原来完全一致
        print(f"警告：有 {n_missing} 个标签缺失（Alliance 未匹配到映射表），将删除对应样本")  # 打印警告
        df = df.dropna(subset=['Formation', 'num']).reset_index(drop=True)  # 删除缺失样本并重置索引
    df['num'] = df['num'].astype(int)  # merge 后 num 可能变 float，转回 int 以与原来一致

    #特征列需为数值， 提前暴露格式错误
    bad_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]  # 找出非数值特征列
    if bad_cols:  # 若存在非数值特征列
        raise ValueError(f"训练表中存在非数值特征列: {', '.join(bad_cols)}")  # 抛出异常

    X_train = df[feature_cols]  # 提取特征矩阵（列顺序与 CSV 一致，保证与影像波段对齐）
    num_train = df['num'].to_numpy()  # 小类标签转 numpy，便于按布尔掩码取子集
    formation_y_train = df['Formation']  # 大类标签（字符串，仅用于编码）

    #编码大类标签
    formation_encoder = LabelEncoder()  # 大类标签编码器
    formation_y_train_encoded = formation_encoder.fit_transform(formation_y_train)  # 编码大类标签
    print(f"最终训练数据构建完成: 样本数 {len(X_train)}, 特征维度 {X_train.shape[1]}")  # 打印样本数与特征维度
    print(f"大类(Formation)类别数: {len(formation_encoder.classes_)}")  # 打印大类类别数
    print(f"小类(num)唯一值数: {len(np.unique(num_train))}")  # 打印小类唯一值数
    print("数据准备完毕，可以开始训练模型。")  # 打印提示
    return X_train, num_train, formation_y_train_encoded, formation_encoder  # 返回特征、小类标签、编码后的大类标签、大类编码器

#若—main.py，执行完整流程：读CSV -> 自动提特征 -> 训练并保存所有模型
if __name__ == "__main__":  # 作为主程序运行时执行以下流程
    print(f"torch version: {torch.__version__}")  # 打印 PyTorch 版本
    print(f"device: {DEVICE}")  # 打印使用的计算设备
    print(f"seed: {SEED}")  # 打印随机种子
    print(f"CONFIG: {CONFIG}")  # 打印超参，便于核对是否与原 Keras 脚本一致

    BASE_DIR = Path(__file__).resolve().parent  # 脚本所在目录作为基准路径
    PROJECT_ROOT = BASE_DIR.parents[3]  # 仓库根目录（.../Eurasia_code）







    #====================配置区====================
    #1.训练表：需包含Index、Alliance、X、Y、Formation、num，其余列自动识别为特征
    #  可用环境变量TRAIN_CSV覆盖，便于换表训练或冒烟测试
    train_csv = Path(os.environ.get('TRAIN_CSV', str(PROJECT_ROOT / 'traindata' / 'XJtraindata20250626_2.csv')))  # 训练表路径（可用环境变量覆盖）
    #2.类别映射表（提供Eng_Formation英文名，用于小类模型文件命名）
    mapping_csv = PROJECT_ROOT / 'traindata' / 'XJtraindata20250626_2_class_mapping.csv'  # 类别映射表路径
    #=============================================

    #先读取类别映射表：load_and_prepare_data 需要用它按 Alliance 补全 Formation/num
    class_mapping = pd.read_csv(mapping_csv, encoding='utf-8-sig')  # 读取类别映射表
    X_train, num_train, formation_y_train, formation_encoder = load_and_prepare_data(train_csv, class_mapping)  # 加载并预处理数据

    #获取英文名映射
    eng_formation_map = get_eng_formation_map(mapping_csv, class_mapping)  # 获取大类英文名映射

    #模型保存目录，与原版一致按日期命名
    save_date = datetime.datetime.now().strftime('%Y%m%d')  # 当前日期字符串（YYYYMMDD）
    model_dir = PROJECT_ROOT / 'results' / f'dnn_{save_date}'  # 模型保存目录
    model_dir.mkdir(parents=True, exist_ok=True)  # 递归创建目录（已存在则不报错）

    formation_model, small_class_models = train_and_save_all_models(  # 训练并保存全部模型
        X_train, num_train, formation_y_train, formation_encoder, eng_formation_map, model_dir  # 传入所需参数
    )
