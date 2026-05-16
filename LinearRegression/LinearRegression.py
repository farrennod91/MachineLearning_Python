# -*- coding: utf-8 -*-
"""
多元线性回归（Multivariate Linear Regression）
=============================================
使用房屋面积和卧室数量两个特征，通过梯度下降算法来预测房价。

模型公式：h(x) = theta0 + theta1 * area + theta2 * bedrooms
"""
from __future__ import print_function
import os
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

# =============================================================================
# 全局配置
# =============================================================================

# 设置中文字体，解决 Windows 环境下 matplotlib 画图汉字乱码问题
font = FontProperties(fname=r"c:\windows\fonts\simsun.ttc", size=14)

# 获取当前脚本所在目录的绝对路径
# 这样后续所有文件读取都基于此路径，无论终端从哪个目录运行都能找到数据文件
_base_dir = os.path.dirname(os.path.abspath(__file__))


# =============================================================================
# 数据加载
# =============================================================================

def loadtxtAndcsv_data(fileName, split, dataType):
    """
    加载 txt 或 csv 格式的数据文件。

    参数:
        fileName: 文件名（如 "data.txt"）
        split: 列分隔符（如 ","）
        dataType: 数据类型（如 np.float64）

    返回:
        numpy 二维数组，每一行是一个样本，每一列是一个特征
    """
    return np.loadtxt(
        os.path.join(_base_dir, fileName),
        delimiter=split,
        dtype=dataType
    )


def loadnpy_data(fileName):
    """
    加载 .npy 格式的数据文件（本项目中暂未使用）。
    """
    return np.load(fileName)


# =============================================================================
# 特征归一化
# =============================================================================

def featureNormaliza(X):
    """
    对特征进行均值标准化（Mean Normalization）。
    公式：x_norm = (x - mu) / sigma

    归一化的目的：
        - 让所有特征处于相近的量级，加快梯度下降收敛速度
        - 避免某些特征因为数值范围大而对代价函数产生主导影响

    参数:
        X: 原始特征矩阵，形状 (m, n)，m=样本数，n=特征数

    返回:
        X_norm: 归一化后的特征矩阵
        mu: 每一列的均值（形状 (n,)）
        sigma: 每一列的标准差（形状 (n,)）
    """
    X_norm = np.array(X)
    # 计算每一列的均值和标准差（axis=0 表示按列计算）
    mu = np.mean(X_norm, 0)
    sigma = np.std(X_norm, 0)

    # 逐列归一化：(原值 - 均值) / 标准差
    for i in range(X.shape[1]):
        X_norm[:, i] = (X_norm[:, i] - mu[i]) / sigma[i]

    return X_norm, mu, sigma


# =============================================================================
# 代价函数
# =============================================================================

def computerCost(X, y, theta):
    """
    计算线性回归的代价函数（均方误差，Mean Squared Error）。
    公式：J(theta) = (1 / 2m) * sum((h(x_i) - y_i)^2)

    代价函数衡量的是：当前模型（theta）在所有训练样本上的平均预测误差。
    代价越小，说明模型拟合得越好。

    参数:
        X: 特征矩阵（已包含偏置项 1），形状 (m, n+1)
        y: 真实标签值，形状 (m, 1)
        theta: 模型参数，形状 (n+1, 1)

    返回:
        J: 标量，当前的代价值
    """
    m = len(y)
    # h = X * theta 是模型预测值
    # (h - y) 是预测误差
    # 转置相乘等价于求误差的平方和
    J = np.transpose(X * theta - y) * (X * theta - y) / (2 * m)
    return J


# =============================================================================
# 梯度下降算法
# =============================================================================

def gradientDescent(X, y, theta, alpha, num_iters):
    """
    使用批量梯度下降（Batch Gradient Descent）来优化模型参数 theta。

    核心思想：
        每次迭代都沿着代价函数下降最快的方向（负梯度）更新所有参数。
        迭代公式：theta_j = theta_j - alpha * (1/m) * sum((h(x_i) - y_i) * x_ij)

    参数:
        X: 特征矩阵（已含偏置项），形状 (m, n+1)
        y: 真实标签值，形状 (m, 1)
        theta: 初始参数值（通常初始化为 0），形状 (n+1, 1)
        alpha: 学习率，控制每次更新的步长
        num_iters: 迭代次数

    返回:
        theta: 优化后的参数
        J_history: 每次迭代的代价记录，用于后续绘制收敛曲线
    """
    m = len(y)
    n = len(theta)

    # temp 用于暂存每次迭代计算出的 theta 值
    # 用 np.matrix 是为了方便矩阵运算
    temp = np.matrix(np.zeros((n, num_iters)))

    # 记录每次迭代的代价值，用于判断是否收敛
    J_history = np.zeros((num_iters, 1))

    for i in range(num_iters):
        # 1. 计算当前模型对所有样本的预测值：h = X * theta
        h = np.dot(X, theta)

        # 2. 计算梯度并同时更新所有 theta 参数
        #    梯度 = (alpha / m) * X^T * (h - y)
        temp[:, i] = theta - ((alpha / m) * (np.dot(np.transpose(X), h - y)))
        theta = temp[:, i]

        # 3. 记录当前迭代的代价值
        J_history[i] = computerCost(X, y, theta)

        # 打印进度指示符（每轮迭代打印一个点）
        print('.', end=' ')

    return theta, J_history


# =============================================================================
# 可视化：代价函数收敛曲线
# =============================================================================

def plotJ(J_history, num_iters):
    """
    绘制代价函数随迭代次数的变化曲线。

    用途：
        - 如果曲线快速下降并趋于平稳，说明梯度下降正常收敛
        - 如果曲线上升或震荡，说明学习率太大或代码有 bug
    """
    x = np.arange(1, num_iters + 1)
    plt.plot(x, J_history)
    plt.xlabel(u"迭代次数", fontproperties=font)
    plt.ylabel(u"代价值", fontproperties=font)
    plt.title(u"代价随迭代次数的变化", fontproperties=font)
    plt.show()


# =============================================================================
# 可视化：预测结果展示
# =============================================================================

def plotPredictions(mu, sigma, theta):
    """
    绘制预测结果的两张对比图：
        左图 - 预测值 vs 实际值：点越接近对角线，模型预测越准
        右图 - 面积 vs 房价拟合直线：展示线性回归学到的线性关系

    参数:
        mu: 训练数据各特征的均值（用于归一化）
        sigma: 训练数据各特征的标准差（用于归一化）
        theta: 训练得到的模型参数
    """
    # 重新加载原始数据用于可视化
    data = loadtxtAndcsv_data("data.txt", ",", np.float64)
    X = data[:, 0:-1]   # 特征：面积、卧室数
    y = data[:, -1]      # 标签：房价

    # 用训练集得到的 mu 和 sigma 对新数据进行归一化
    # 注意：这里不能重新计算 mu/sigma，必须用训练时的值
    m = X.shape[0]
    X_norm = (X - mu) / sigma
    # 添加偏置项 x0 = 1
    X_norm = np.hstack((np.ones((m, 1)), X_norm))
    # 用训练好的模型预测所有样本的房价
    y_pred = np.ravel(np.dot(X_norm, theta))

    plt.figure(figsize=(12, 5))

    # ----- 左图：预测值 vs 实际值 -----
    plt.subplot(1, 2, 1)
    plt.scatter(y, y_pred, alpha=0.6)
    # 绘制 y=x 对角线作为"完美预测"的参考线
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
    plt.xlabel(u"实际价格", fontproperties=font)
    plt.ylabel(u"预测价格", fontproperties=font)
    plt.title(u"预测值 vs 实际值", fontproperties=font)

    # ----- 右图：面积 vs 房价的拟合直线 -----
    plt.subplot(1, 2, 2)
    plt.scatter(X[:, 0], y, alpha=0.6, label=u"训练数据")

    # 为了画出"直线"，我们固定卧室数为均值，只改变面积
    # 这样公式就变成了 y = (theta0 + theta2*bedroom_mean) + theta1*area，是一条直线
    x1_sorted = np.sort(X[:, 0])
    X_new = np.column_stack((x1_sorted, np.full_like(x1_sorted, mu[1])))
    X_new_norm = (X_new - mu) / sigma
    X_new_norm = np.hstack((np.ones((X_new_norm.shape[0], 1)), X_new_norm))
    y_line = np.ravel(np.dot(X_new_norm, theta))

    plt.plot(x1_sorted, y_line, 'r-', label=u"拟合直线")
    plt.xlabel(u"房屋面积（平方英尺）", fontproperties=font)
    plt.ylabel(u"房价", fontproperties=font)
    plt.legend()
    plt.title(u"面积 vs 房价（卧室数取均值）", fontproperties=font)

    plt.show()


# =============================================================================
# 主流程：训练 + 预测
# =============================================================================

def linearRegression(alpha=0.01, num_iters=400):
    """
    多元线性回归的主训练流程。

    步骤：
        1. 加载数据
        2. 特征归一化
        3. 添加偏置项
        4. 梯度下降训练
        5. 绘制代价收敛曲线

    参数:
        alpha: 学习率，默认 0.01
        num_iters: 梯度下降迭代次数，默认 400

    返回:
        mu: 特征的均值（用于预测时对输入做同样的归一化）
        sigma: 特征的标准差
        theta: 训练得到的模型参数
    """
    print(u"加载数据...\n")

    # 1. 加载数据：data.txt 有三列（面积，卧室数，房价）
    data = loadtxtAndcsv_data("data.txt", ",", np.float64)
    X = data[:, 0:-1]    # 前两列：面积、卧室数
    y = data[:, -1]       # 最后一列：房价
    m = len(y)            # 样本数量
    col = data.shape[1]   # 总列数（包含标签列）

    # 2. 特征归一化（加速梯度下降收敛）
    X, mu, sigma = featureNormaliza(X)

    # 3. 在 X 前面加一列 1，对应参数 theta0（偏置项）
    #    这样模型公式可以统一为 h(x) = X * theta
    X = np.hstack((np.ones((m, 1)), X))

    # 4. 梯度下降
    print(u"\n执行梯度下降算法....\n")

    theta = np.zeros((col, 1))   # 初始化 theta 为 0
    y = y.reshape(-1, 1)         # 将 y 从行向量转为列向量
    theta, J_history = gradientDescent(X, y, theta, alpha, num_iters)

    # 5. 绘制代价收敛曲线
    plotJ(J_history, num_iters)

    # 返回训练结果，供后续预测使用
    return mu, sigma, theta


def predict(mu, sigma, theta):
    """
    用训练好的模型对新样本进行预测。

    参数:
        mu: 特征的均值
        sigma: 特征的标准差
        theta: 模型参数

    返回:
        result: 预测的房价
    """
    # 待预测的样本：面积 1650 平方英尺，3 个卧室
    predict = np.array([1650, 3])
    # 必须用训练时的 mu/sigma 做相同的归一化
    norm_predict = (predict - mu) / sigma
    # 添加偏置项
    final_predict = np.hstack((np.ones((1)), norm_predict))

    result = np.dot(final_predict, theta)
    return result


def testLinearRegression():
    """
    测试入口：训练模型并展示预测结果。
    """
    mu, sigma, theta = linearRegression(0.01, 400)
    plotPredictions(mu, sigma, theta)


# =============================================================================
# 程序入口
# =============================================================================

if __name__ == "__main__":
    testLinearRegression()
