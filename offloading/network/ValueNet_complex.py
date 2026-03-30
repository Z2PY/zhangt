import torch
import torch.nn.functional as F


class ValueNetComplex(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim1, hidden_dim2):
        super(ValueNetComplex, self).__init__()
        # 第一个隐藏层
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim1)
        # 第二个隐藏层
        self.fc2 = torch.nn.Linear(hidden_dim1, hidden_dim2)
        # 输出层
        self.fc3 = torch.nn.Linear(hidden_dim2, 1)

    def forward(self, x):
        # 使用LeakyReLU激活函数替换ReLU
        x = F.leaky_relu(self.fc1(x))
        x = F.leaky_relu(self.fc2(x))
        return self.fc3(x)
