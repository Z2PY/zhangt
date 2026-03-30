import seaborn as sns
from envs.easy_task_offloading import read_pickle_file
import matplotlib.pyplot as plt
import pandas as pd
import csv
# 目前是cifar数据的大小网络执行时间和准确度的比较，凸显任务卸载的意义


def data_time_Compare(fileName):
    datas = read_pickle_file(fileName)
    # 读取数据后将它的大小网络总用时进行返回（用于柱状图绘图）
    # 读取数据后求它的大小网络识别平均准确率
    time = [0, 0]
    # 新建总的时间，第一个元素是大网络用时，第二个元素是小网络用时
    accuracy = [0, 0]
    # 新建总的识别准确率，同样第一个是大网络的准确率，第二个元素是小网络准确率
    for data in datas:
        time[0] = time[0] + data["big_time"]
        time[1] = time[1] + data["small_time"]
        accuracy[0] = accuracy[0] + data["big_net_data_accuracy"]
        accuracy[1] = accuracy[1] + data["small_net_data_accuracy"]
    length = len(datas)
    accuracy = [accuracy / length for accuracy in accuracy]
    time = [time / length for time in time]
    return time, accuracy


if __name__ == '__main__':
    file_names = ["../../task_generate/data_50.pickle",
                  "../../task_generate/data_100.pickle",
                  "../../task_generate/data_200.pickle",
                  "../../task_generate/data_300.pickle",
                  "../../task_generate/data_500.pickle",
                  "../../task_generate/data_800.pickle",
                  "../../task_generate/data_1000.pickle",
                  "../../task_generate/data_2000.pickle",
                  "../../task_generate/data_2500.pickle", ]

    times = []
    accuracys = []
    sizes = [50, 100, 200, 300, 500, 800, 1000, 2000, 2500]

    for file in file_names:
        time, accuracy = data_time_Compare(file)
        times.append(time)
        accuracys.append(accuracy)

    # 保存times为CSV文件
    with open('cifar_data_compare/compare_result.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Big Network Time", "Small Network Time"])
        writer.writerows(times)

    # 将数据整理为DataFrame，方便绘图
    data = pd.DataFrame({
        'Size': sizes * 2,
        'Time': [t[0] for t in times] + [t[1] for t in times],
        'Accuracy': [a[0] for a in accuracys] + [a[1] for a in accuracys],
        'Network': ['Big Network'] * len(sizes) + ['Small Network'] * len(sizes)
    })


    # 绘制时间的柱状图并保存为PDF
    plt.figure(figsize=(14, 6))
    sns.barplot(x='Size', y='Time', hue='Network', data=data)
    plt.title('Time Comparison for Different Network Sizes')
    plt.savefig('time_comparison.pdf', format='pdf')
    plt.show()

    # 绘制准确率的柱状图并保存为PDF
    plt.figure(figsize=(14, 6))
    sns.barplot(x='Size', y='Accuracy', hue='Network', data=data)
    plt.title('Accuracy Comparison for Different Network Sizes')
    plt.savefig('accuracy_comparison.pdf', format='pdf')
    plt.show()