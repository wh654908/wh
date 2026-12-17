"""
电信客户流失预测
【合并完整版】sklearn实现 + 自编逻辑回归
依赖包：
pandas      数据读取与表格处理
numpy       数值计算、自编算法核心
matplotlib  绘图
seaborn     热力图（混淆矩阵）
scikit-learn 数据集划分、预处理、sklearn模型、评估指标
数据集：WA_Fn-UseC_-Telco-Customer-Churn.csv
输出：控制台打印所有对比表格；项目文件夹自动保存所有图片
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve)
import time
import warnings
warnings.filterwarnings("ignore")

# ---------------------- 绘图全局设置 ----------------------
# windows用SimHei，mac用Arial Unicode MS，不然中文方框乱码
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
FIG_DPI = 120

# ---------------------- 1. 数据加载 + 预处理 ----------------------
print("===== 步骤1：数据加载与预处理 =====")
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print(f"原始数据集形状：{df.shape}")

# customerID只是编号，没有预测意义，直接删掉，避免干扰模型
df = df.drop(["customerID"], axis=1)

# TotalCharges里面有空字符串，转数值会变成NaN，这里强制转换后删除缺失样本
# 缺失样本只有11条，占比很小，删除比填充更稳妥，防止引入错误数据
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()
print(f"删除缺失后数据集形状：{df.shape}")

# IQR四分位法做异常截断，针对在网时长、月消费
def iqr_clip(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return series.clip(lower, upper)

df["tenure"] = iqr_clip(df["tenure"])
df["MonthlyCharges"] = iqr_clip(df["MonthlyCharges"])

# 标签映射，把字符串Yes/No转为0、1，二分类模型要求数值标签
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# 类别特征做one‑hot编码，drop_first=True用来规避虚拟变量多重共线性
X = pd.get_dummies(df.drop("Churn", axis=1), drop_first=True)
y = df["Churn"]
print(f"独热编码后特征维度：{X.shape}")

# 分层划分7:3训练测试集，stratify保证训练、测试集流失客户比例和原始数据一致
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 标准化只能fit训练集，测试集只用transform，防止数据泄露，作业要求注意点
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------- 2. PCA 降维对照实验 ----------------------
print("\n===== 步骤2：PCA降维实验 =====")
# n_components=0.9代表保留90%方差，自动选择主成分数量
pca = PCA(n_components=0.90, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)
print(f"原始特征数量：{X_train_scaled.shape[1]}")
print(f"PCA保留主成分数量：{X_train_pca.shape[1]}")
print(f"累计方差贡献率：{np.sum(pca.explained_variance_ratio_):.4f}")

# 图1：PCA累计方差贡献率曲线
plt.figure(dpi=FIG_DPI)
cum_var = np.cumsum(pca.explained_variance_ratio_)
plt.plot(np.arange(1, len(cum_var)+1), cum_var, label="累计方差贡献率")
plt.axhline(y=0.90, color="r", linestyle="--", label="保留90%方差阈值")
plt.title("PCA累计方差贡献率曲线")
plt.xlabel("主成分数量")
plt.ylabel("累计方差贡献率")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("fig1_pca_variance.png")
plt.close()

# 封装评估函数，减少重复代码，计算指标、5折交叉验证、拟合耗时
def eval_model(model, Xtr, Xte, ytr, yte):
    t0 = time.time()
    model.fit(Xtr, ytr)
    t_cost = time.time() - t0
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]
    acc = accuracy_score(yte, y_pred)
    prec = precision_score(yte, y_pred)
    rec = recall_score(yte, y_pred)
    f1 = f1_score(yte, y_pred)
    auc = roc_auc_score(yte, y_prob)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(model, Xtr, ytr, cv=skf, scoring="f1").mean()
    return {"acc": acc, "prec": prec, "rec": rec, "f1": f1, "auc": auc, "cv_f1": cv_f1, "time": t_cost}

lr_full = LogisticRegression(max_iter=1000)
res_full = eval_model(lr_full, X_train_scaled, X_test_scaled, y_train, y_test)
lr_pca = LogisticRegression(max_iter=1000)
res_pca = eval_model(lr_pca, X_train_pca, X_test_pca, y_train, y_test)

print("\n===== 表1 PCA降维前后性能对比 =====")
print(f"【原始全部特征】特征数={X_train_scaled.shape[1]} | acc={res_full['acc']:.3f} prec={res_full['prec']:.3f} rec={res_full['rec']:.3f} f1={res_full['f1']:.3f} auc={res_full['auc']:.3f} cvF1={res_full['cv_f1']:.3f} time={res_full['time']:.3f}")
print(f"【PCA降维后】特征数={X_train_pca.shape[1]} | acc={res_pca['acc']:.3f} prec={res_pca['prec']:.3f} rec={res_pca['rec']:.3f} f1={res_pca['f1']:.3f} auc={res_pca['auc']:.3f} cvF1={res_pca['cv_f1']:.3f} time={res_pca['time']:.3f}")

# ---------------------- 3. 自编逻辑回归核心类 ----------------------

class MyLogisticRegression:
    def __init__(self, lr=0.05, n_iter=2000, eps=1e-10):
        self.lr = lr        # 学习率，调参的时候要注意不能太大容易震荡
        self.n_iter = n_iter# 最大迭代次数
        self.eps = eps      # 防止log(0)，数值稳定性
        self.w = None       # 权重
        self.b = None       # 偏置项
        self.loss_history = [] # 记录每一轮损失，后面画收敛曲线用

    def sigmoid(self, z):
        # 限制z的范围，防止指数溢出，踩过这个坑，不加会出现nan
        z = np.clip(z, -50, 50)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        m, n_feat = X.shape
        self.w = np.zeros(n_feat)
        self.b = 0.0
        for i in range(self.n_iter):
            z = X @ self.w + self.b
            y_hat = self.sigmoid(z)
            # 计算批量交叉熵损失
            loss = -1/m * np.sum(y * np.log(y_hat + self.eps) + (1-y)*np.log(1-y_hat + self.eps))
            self.loss_history.append(loss)
            # 向量化梯度更新，不用循环每个样本，速度快很多
            dw = (1/m) * X.T @ (y_hat - y)
            db = (1/m) * np.sum(y_hat - y)
            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict_proba(self, X):
        z = X @ self.w + self.b
        p1 = self.sigmoid(z)
        return np.column_stack([1-p1, p1])

    def predict(self, X):
        prob = self.predict_proba(X)[:,1]
        return (prob >= 0.5).astype(int)

# 训练自编模型，使用和sklearn完全一样的标准化数据集，保证对比公平
my_lr = MyLogisticRegression(lr=0.05, n_iter=2000)
my_lr.fit(X_train_scaled, y_train)

# 图5：自编逻辑回归损失收敛曲线，用来观察梯度下降有没有收敛
plt.figure(dpi=FIG_DPI)
plt.plot(np.arange(len(my_lr.loss_history)), my_lr.loss_history)
plt.title("自编逻辑回归损失收敛曲线")
plt.xlabel("迭代次数")
plt.ylabel("交叉熵损失")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig5_self_loss_curve.png")
plt.close()

# ---------------------- 4. 多模型训练 & 评估 ----------------------
print("\n===== 步骤3：多模型训练评估 =====")
# sklearn逻辑回归
lr_sk = LogisticRegression(max_iter=1000)
lr_sk.fit(X_train_scaled, y_train)
y_pred_lr = lr_sk.predict(X_test_scaled)
y_prob_lr = lr_sk.predict_proba(X_test_scaled)[:,1]

# 随机森林，300棵树，打开oob袋外评分
rf = RandomForestClassifier(n_estimators=300, random_state=42, oob_score=True)
rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)
y_prob_rf = rf.predict_proba(X_test_scaled)[:,1]

# PCA降维后的逻辑回归
y_pred_pca = lr_pca.predict(X_test_pca)
y_prob_pca = lr_pca.predict_proba(X_test_pca)[:,1]

# 自编模型预测结果
y_pred_my = my_lr.predict(X_test_scaled)
y_prob_my = my_lr.predict_proba(X_test_scaled)[:,1]

def get_metrics(y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    return acc, prec, rec, f1, auc

met_lr = get_metrics(y_test, y_pred_lr, y_prob_lr)
met_rf = get_metrics(y_test, y_pred_rf, y_prob_rf)
met_pca = get_metrics(y_test, y_pred_pca, y_prob_pca)
met_my = get_metrics(y_test, y_pred_my, y_prob_my)

# 分层5折交叉验证，减少单次数据划分带来的偶然性
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cvf1_lr = cross_val_score(lr_sk, X_train_scaled, y_train, cv=skf, scoring="f1").mean()
cvf1_rf = cross_val_score(rf, X_train_scaled, y_train, cv=skf, scoring="f1").mean()
cvf1_pca = cross_val_score(lr_pca, X_train_pca, y_train, cv=skf, scoring="f1").mean()

print("\n===== 表2 各模型测试集性能汇总 =====")
print(f"sklearn逻辑回归 | acc={met_lr[0]:.3f} prec={met_lr[1]:.3f} rec={met_lr[2]:.3f} f1={met_lr[3]:.3f} auc={met_lr[4]:.3f} 5折CV-F1={cvf1_lr:.3f}")
print(f"随机森林(300树) | acc={met_rf[0]:.3f} prec={met_rf[1]:.3f} rec={met_rf[2]:.3f} f1={met_rf[3]:.3f} auc={met_rf[4]:.3f} 5折CV-F1={cvf1_rf:.3f}")
print(f"LR+PCA降维     | acc={met_pca[0]:.3f} prec={met_pca[1]:.3f} rec={met_pca[2]:.3f} f1={met_pca[3]:.3f} auc={met_pca[4]:.3f} 5折CV-F1={cvf1_pca:.3f}")
print(f"自编逻辑回归    | acc={met_my[0]:.3f} prec={met_my[1]:.3f} rec={met_my[2]:.3f} f1={met_my[3]:.3f} auc={met_my[4]:.3f}")

# 图2：4模型混淆矩阵，包含sklearn和自编的预测结果
cm1 = confusion_matrix(y_test, y_pred_lr)
cm2 = confusion_matrix(y_test, y_pred_rf)
cm3 = confusion_matrix(y_test, y_pred_my)
cm4 = confusion_matrix(y_test, y_pred_pca)
fig, axes = plt.subplots(2,2, figsize=(12,9), dpi=FIG_DPI)
axes = axes.flatten()
titles = ["sklearn逻辑回归","随机森林","自编逻辑回归","LR+PCA"]
cms = [cm1, cm2, cm3, cm4]
for ax, title, cm in zip(axes, titles, cms):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    ax.set_xticklabels(["留存","流失"])
    ax.set_yticklabels(["留存","流失"])
plt.tight_layout()
plt.savefig("fig2_confusion_matrix.png")
plt.close()

# 图3：ROC曲线，4条曲线包含自编模型输出的概率
plt.figure(dpi=FIG_DPI)
def plot_roc(y_true, yp, label, auc_val):
    fpr, tpr, _ = roc_curve(y_true, yp)
    plt.plot(fpr, tpr, label=f"{label} (AUC={auc_val:.3f})")
plot_roc(y_test, y_prob_lr, "sklearn-LR", met_lr[4])
plot_roc(y_test, y_prob_rf, "随机森林", met_rf[4])
plot_roc(y_test, y_prob_pca, "LR+PCA", met_pca[4])
plot_roc(y_test, y_prob_my, "自编LR", met_my[4])
plt.plot([0,1],[0,1], "k--")
plt.title("测试集ROC曲线")
plt.xlabel("假阳性率")
plt.ylabel("真阳性率")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig3_roc.png")
plt.close()

# 图4：学习曲线，用来观察欠拟合、过拟合现象
fig, (ax1, ax2) = plt.subplots(1,2, figsize=(14,6), dpi=FIG_DPI)
train_sizes_lr, train_scores_lr, val_scores_lr = learning_curve(
    LogisticRegression(max_iter=1000), X_train_scaled, y_train,
    cv=5, scoring="f1", train_sizes=np.linspace(0.1,1.0,10), random_state=42
)
ax1.plot(train_sizes_lr, np.mean(train_scores_lr, axis=1), "o-", label="训练集F1")
ax1.plot(train_sizes_lr, np.mean(val_scores_lr, axis=1), "o-", label="交叉验证F1")
ax1.set_title("逻辑回归学习曲线")
ax1.set_xlabel("训练样本量")
ax1.set_ylabel("F1")
ax1.legend()
ax1.grid(alpha=0.3)

train_sizes_rf, train_scores_rf, val_scores_rf = learning_curve(
    RandomForestClassifier(n_estimators=300,random_state=42), X_train_scaled, y_train,
    cv=5, scoring="f1", train_sizes=np.linspace(0.1,1.0,10), random_state=42
)
ax2.plot(train_sizes_rf, np.mean(train_scores_rf, axis=1), "o-", label="训练集F1")
ax2.plot(train_sizes_rf, np.mean(val_scores_rf, axis=1), "o-", label="交叉验证F1")
ax2.set_title("随机森林学习曲线")
ax2.set_xlabel("训练样本量")
ax2.set_ylabel("F1")
ax2.legend()
ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig4_learning_curve.png")
plt.close()

# 表3：随机森林最大深度对照，观察模型复杂度和过拟合的关系
print("\n===== 表3 随机森林最大深度对照实验 =====")
depth_list = [3,5,8,None]
for d in depth_list:
    rf_d = RandomForestClassifier(n_estimators=300, max_depth=d, random_state=42)
    rf_d.fit(X_train_scaled, y_train)
    ytr_pred = rf_d.predict(X_train_scaled)
    yte_pred = rf_d.predict(X_test_scaled)
    tr_f1 = f1_score(y_train, ytr_pred)
    te_f1 = f1_score(y_test, yte_pred)
    te_acc = accuracy_score(y_test, yte_pred)
    te_rec = recall_score(y_test, yte_pred)
    print(f"max_depth={d} | trainF1={tr_f1:.3f} testF1={te_f1:.3f} acc={te_acc:.3f} recall={te_rec:.3f}")

# 表4：阈值实验，业务场景不一定非要用0.5作为分类阈值
print("\n===== 表4 随机森林分类阈值实验 =====")
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
for th in thresholds:
    pred_th = (y_prob_rf >= th).astype(int)
    acc_t = accuracy_score(y_test, pred_th)
    prec_t = precision_score(y_test, pred_th)
    rec_t = recall_score(y_test, pred_th)
    f1_t = f1_score(y_test, pred_th)
    print(f"阈值={th} | acc={acc_t:.3f} prec={prec_t:.3f} rec={rec_t:.3f} f1={f1_t:.3f}")

# 表5：自编逻辑回归超参数对照，测试不同学习率、迭代次数的效果
print("\n===== 表5 自编逻辑回归超参数对照实验 =====")
params = [
    {"lr":0.01,"iter":500},
    {"lr":0.01,"iter":2000},
    {"lr":0.05,"iter":500},
    {"lr":0.05,"iter":2000},
    {"lr":0.10,"iter":500},
    {"lr":0.10,"iter":2000},
]
for p in params:
    m = MyLogisticRegression(lr=p["lr"], n_iter=p["iter"])
    m.fit(X_train_scaled, y_train)
    yp = m.predict(X_test_scaled)
    yprob = m.predict_proba(X_test_scaled)[:,1]
    acc_ = accuracy_score(y_test, yp)
    prec_ = precision_score(y_test, yp)
    rec_ = recall_score(y_test, yp)
    f1_ = f1_score(y_test, yp)
    auc_ = roc_auc_score(y_test, yprob)
    print(f"lr={p['lr']},iter={p['iter']:4d} | acc={acc_:.3f} prec={prec_:.3f} rec={rec_:.3f} f1={f1_:.3f} auc={auc_:.3f}")
print(f"sklearn-LR参考 | acc={met_lr[0]:.3f} prec={met_lr[1]:.3f} rec={met_lr[2]:.3f} f1={met_lr[3]:.3f} auc={met_lr[4]:.3f}")

print("\n==== 全部运行完成！图片输出： ====")
print("fig1_pca_variance.png")
print("fig2_confusion_matrix.png")
print("fig3_roc.png")
print("fig4_learning_curve.png")
print("fig5_self_loss_curve.png")
