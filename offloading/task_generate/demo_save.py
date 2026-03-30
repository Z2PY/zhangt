import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time
import pickle
import random


# 定义数据预处理
transform = transforms.Compose([
    transforms.ToTensor(),  # 将图像转换为Tensor格式
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # 图像标准化
])

if __name__ == '__main__':
    seed = 123
    # 设置种子
    random.seed(seed)



    # 加载CIFAR-10数据集
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=4, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=4, shuffle=False, num_workers=2)

    # 定义CNN模型
    class Net(nn.Module):
        def __init__(self):
            super(Net, self).__init__()
            self.conv1 = nn.Conv2d(3, 6, 5)  # 3个输入通道，6个输出通道，5x5的卷积核
            self.pool = nn.MaxPool2d(2, 2)   # 2x2的最大池化层
            self.conv2 = nn.Conv2d(6, 16, 5)  # 6个输入通道，16个输出通道，5x5的卷积核
            self.fc1 = nn.Linear(16 * 5 * 5, 120)  # 全连接层
            self.fc2 = nn.Linear(120, 84)
            self.fc3 = nn.Linear(84, 10)  # 输出10个类别

        def forward(self, x):
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = x.view(-1, 16 * 5 * 5)  # 将张量展平成一维
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = self.fc3(x)
            return x

    net = Net()

    # 加载已训练好的模型参数
    net.load_state_dict(torch.load("trained_model.pth"))

    # 在测试集上测试模型
    correct = 0
    total = 0
    test_results = []  # 存储识别时间和准确度的列表
    with torch.no_grad():
        for data in testloader:
            images, labels = data
            start_time = time.time()  # 记录开始时间
            outputs = net(images)
            end_time = time.time()  # 记录结束时间
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            accuracy = (predicted == labels).sum().item() / labels.size(0) * 100
            elapsed_time = end_time - start_time

            # 生成一个50到1000之间的浮点数
            random_size = round(random.uniform(50, 1000), 2)
            print(random_size)

            test_results.append({'data_size':random_size,'accuracy': accuracy, 'elapsed_time': elapsed_time})

    print('Accuracy of the network on the 10000 test images: %d %%' % (100 * correct / total))
    # test_results:(2500)
    # 将结果保存到pickle文件中
    with open('test_results.pickle', 'wb') as f:
        pickle.dump(test_results, f)
