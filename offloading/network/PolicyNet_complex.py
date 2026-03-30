import torch
import torch.nn as nn
import torch.nn.functional as F
# import rl_utils
# 获取网络结构图
import matplotlib.pyplot as plt
import networkx as nx
import os
from torchviz import make_dot

class PolicyNet_complex(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim1, hidden_dim2, action_dim):
        super(PolicyNet_complex, self).__init__()
        # 输入层到第一个隐藏层
        self.fc1 = nn.Linear(state_dim, hidden_dim1)
        # 第一个隐藏层到第二个隐藏层
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        # 第二个隐藏层到输出层（动作概率）
        self.fc3 = nn.Linear(hidden_dim2, action_dim)

        # 可以选择添加dropout层来减少过拟合
        # self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        # 通过第一个隐藏层，并应用ReLU激活
        x = F.relu(self.fc1(x))
        # （可选）通过dropout层
        # x = self.dropout(x)
        # 通过第二个隐藏层，并再次应用ReLU激活
        x = F.relu(self.fc2(x))
        # （可选）再次通过dropout层（通常不推荐在接近输出的层使用dropout）
        # x = self.dropout(x)
        # 通过输出层，并应用softmax激活来获取动作概率
        x = F.softmax(self.fc3(x), dim=1)
        return x



# # 创建一个有向图
# G = nx.DiGraph()
#
# # 添加节点和边，代表网络层之间的连接
# G.add_edges_from([
#     ("Input (state_dim=29)", "Hidden Layer 1 (hidden_dim1=64)"),
#     ("Hidden Layer 1 (hidden_dim1=64)", "Hidden Layer 2 (hidden_dim2=32)"),
#     ("Hidden Layer 2 (hidden_dim2=32)", "Output (action_dim=2)")
# ])
#
# # 设置节点位置
# pos = {
#     "Input (state_dim=29)": (0, 2),
#     "Hidden Layer 1 (hidden_dim1=64)": (2, 2),
#     "Hidden Layer 2 (hidden_dim2=32)": (4, 2),
#     "Output (action_dim=2)": (6, 2)
# }
#
# # 绘制网络
# plt.figure(figsize=(10, 4))
# nx.draw(G, pos, with_labels=True, node_size=3000, node_color='lightblue', font_size=10, font_weight='bold', arrows=True)
# plt.title("PolicyNet_complex Network Structure")
# plt.savefig("../experiment/1/network_pic/network_structure.png")
# plt.show()

# # 初始化模型
# state_dim = 29
# hidden_dim1 = 64
# hidden_dim2 = 32
# action_dim = 2
# model = PolicyNet_complex(state_dim, hidden_dim1, hidden_dim2, action_dim)
#
# # 创建一个虚拟输入
# x = torch.randn(1, state_dim)
#
# # 获取模型的输出
# y = model(x)
#
# # 指定保存路径
# save_path = "../experiment/1/network_pic"
# os.makedirs(save_path, exist_ok=True)
#
# # 使用 torchviz 绘制模型结构图
# # 保存图片
# make_dot(y, params=dict(model.named_parameters())).render(os.path.join(save_path, "policy_complex_model"), format="png")