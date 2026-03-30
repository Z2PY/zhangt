import queue
import random

import numpy as np
import math
import pickle




def read_pickle_file(filename):
    with open(filename, 'rb') as f:
        data = pickle.load(f)
        return data
# 信道冲突的多机器人ACC任务卸载环境

class Multi_Robot_congestion_task_offloading_ACC(object):
    def __init__(self):
        self.task_data = None
        self.M = 10  # number of robots
        self.N = 3  # number of APs
        self.M_sim = 10  # number of robots for simulation
        self.n_agents = 3  # number of APs for simulation
        self.K = 1  # number of clouds
        # locations of robots and APs
        self.locations_robots = np.random.random_sample([self.M, 2]) * 900  # 2-D location of users
        self.locations_aps = np.random.random_sample([self.N, 2]) * 900  # 2-D location of APs
        self.observation_space = 29  # 10power consume;10 time consume; 7 task info; 2 AP's info;.
        self.action_space = 2
        # cloud CPU don't need CPUs' loaction

        # calculate distance between APs and robots MxN matrix
        self.distance_matrix = np.zeros([self.M, self.N])
        for i in range(self.M):
            for j in range(self.N):
                self.distance_matrix[i, j] = math.sqrt((self.locations_robots[i, 0] - self.locations_robots[j, 0]) ** 2
                                                       +(self.locations_robots[i, 1] - self.locations_aps[j, 1]) ** 2)

        # robot的卸载/执行能量之和的定义
        self.power_consume = np.zeros([self.M, 1])  #   总的能量消耗
        # robot的执行和卸载消耗的总时间
        self.time_consume = np.zeros([self.M, 1])
        # parameter init
        self.n_agents = self.M
        self.agent_num = self.M
        # 机器人任务队列
        self.robot_task_queues = None
        # aps' task queue, 初始化为空
        self.ap_task_queues = None
        # access channel parameter
        self.alpha = 0.3  # 传输任务的能量计算系数
        self.beta = 0.5  # 本地执行任务的能量计算系数
        self.weight = 0.3 # 计算奖励用的权重
        self.ap_task_queues_prob = 0.75  # 当任务队列非空时新任务入队概率
        # self.obs_dim_all = 2  # 全局状态的维度：任务，机器人
        # action space:[(taskid,offloading1 decision1),....,(taskid,offloadingn decisionn)]
        # defalut_action=(-1,-1)
        # self.action_space=[defalut_action for _ in range(self.M_sim)]
        # task state init
        # self.task_file = '../task_generate/data.pickle'
        self.task_file = '../task_generate/data_50.pickle'
        # self.task_file = '../task_generate/data_100.pickle'
        # self.task_file = '../task_generate/data_200.pickle'
        # self.task_file = '../task_generate/data_300.pickle'


        #print(data)
        self.step_num = 0
    def reset(self):
        # robot的卸载/执行能量之和的重置
        self.power_consume = np.zeros([self.M, 1])  # 总的能量消耗
        # robot的执行和卸载消耗的总时间的重置
        self.time_consume = np.zeros([self.M, 1])
        # robot从文件中得到任务数据，将任务使用最简单的平均分配方法分配到队列中
        self.task_data = self.task_state_init()
        # ap队列需要初始化为空
        self.ap_task_queues = self.ap_task_queues_init()
        # return states: [能量消耗，时间消耗，任务数据 （总的环境状态）], ap任务队列的数据
        return [self.power_consume, self.time_consume, self.task_data], self.ap_task_queues
    def calculate_power_consume(self, robot_id, robot_action, speed_count_num, speed_count_idx):
        task_id = robot_action[0]
        decision = robot_action[1]
        task_temp_data = None
        for i, temp_task in enumerate(self.task_data):
            if temp_task[0] == task_id:
                task_temp_data = self.task_data[i]  # 获取被执行任务的信息
                break
        # 任务id, 任务大小，大网络执行精准度，大网络执行时间，小网络执行精准度，小网络执行时间，任务是否已经被完成（0未完成1已完成，初始值为0）
        # 本地执行的能量计算
        power_consume = 0
        if decision == 0:
            power_consume = self.beta * task_temp_data[5]
        # 传输消耗的能量：alpha * distance * datasize
        elif decision == 1:
            min_indices = np.argmin(self.distance_matrix, axis=1)
            # 获取机器人M距离最小的AP的id以及对应的距离
            closest_ap_index = min_indices[robot_id]
            closest_ap_distance = self.distance_matrix[robot_id, closest_ap_index]
            power_consume = self.alpha * closest_ap_distance * task_temp_data[1] * speed_count_num[speed_count_idx]
        # E_total = E_trans + E_local
        self.power_consume[robot_id, 0] = self.power_consume[robot_id, 0] + power_consume
    # 通过任务原始文件得到任务的仅包含数字的二维数组
    #  任务状态：id, 任务大小，大网络执行精准度，大网络执行时间，小网络执行精准度，小网络执行时间，任务是否已经被完成（0未完成1已完成，初始值为0）
    def calculate_time_consume(self, robot_id, robot_action, speed_count_num, speed_count_idx):
        task_id = robot_action[0]
        decision = robot_action[1]
        task_temp_data = None
        for i, temp_task in enumerate(self.task_data):
            if temp_task[0] == task_id:
                task_temp_data = self.task_data[i]  # 获取被执行任务的信息
                break
        # 任务id, 任务大小，大网络执行精准度，大网络执行时间，小网络执行精准度，小网络执行时间，任务是否已经被完成（0未完成1已完成，初始值为0）
        # 本地执行的时间计算
        time_consume = 0
        if decision == 0:
            time_consume = task_temp_data[5]
        elif decision == 1:
            time_consume = task_temp_data[3]
        self.time_consume[robot_id, 0] = self.time_consume[robot_id, 0] + time_consume * speed_count_num[speed_count_idx]
    def task_state_init(self):
        datas = read_pickle_file(self.task_file)
        fin_datas = []
        for data in datas:
            data_temp = [data['id'], data['data_size'], data['big_net_data_accuracy'], data['big_time'],
                         data['small_net_data_accuracy'], data['small_time'], 0]
            fin_datas.append(data_temp)
        # 清理robot_task_queues的内容
        self.robot_task_queues = [queue.Queue() for _ in range(self.M)]
        # 计算平均分给机器人的任务数量
        data_num = len(fin_datas)
        avg_task_num = data_num / self.M
        avg_task_num_int = int(avg_task_num)
        # 分配任务前将任务随机打乱顺序
        random.shuffle(fin_datas)
        for i in range(self.M):
            for j in range(avg_task_num_int):
                self.robot_task_queues[i].put(fin_datas[j + i * avg_task_num_int][0])
        return fin_datas

    def ap_task_queues_init(self):
        temp_ap_task_queues = [queue.Queue() for _ in range(self.M)]
        return temp_ap_task_queues

    def get_ap_ids(self, robot_id):
        robot_ap_dis = self.distance_matrix[robot_id, :]
        min_robot_ap_dis = min(robot_ap_dis)
        min_ap_ids = [i for i, distance in enumerate(robot_ap_dis) if distance==min_robot_ap_dis]
        # print(min_ap_ids)
        return min_ap_ids

    def seed(self, seed):
        np.random.seed(seed)
        random.seed(seed)
    # 得到动作后进行相应状态的更新 action是长度为self.M_sim,内容为[task_id,decision]数组的数组
    def step(self, robot_id, action, ap_id):
        task_id = action[0]
        decision = action[1]
        # 增加了ap_id，用于更新ap队列的状态，ap队列的相关参数作为状态的一部分需要根据不同的动作进行改变。。
        # 被修改的对象为self.ap_task_queues
        # 获取此时需要修改的ap任务队列
        temp_ap_task_queue = self.ap_task_queues[ap_id]
        speed_count_num = [1, 1.25]
        speed_count_idx = 0
        # speed_count_num为速度系数，如果AP任务队列有其他任务，那么传输速率将由这个变量控制；这个变量可以修改
        # 如果decision为0就是1，decision为1的话可能是1也可能是1.25，取决于队列情况
        # speed_count_idx用于确定speed_count_num中第几个元素用于控制速度
        if decision == 1:
            if temp_ap_task_queue.qsize() < 1:
                temp_ap_task_queue.put(task_id)
                # 队列中的任务数量为0，说明可以进行任务数据的传输，将该任务放进队列,放进队列的元素：task_id
                speed_count_idx = 0
            else:
                temp_ap_task_queue.get()
                # 排空AP队首元素，直接以一个概率分布的概率入队，同时传输时间变为队空的1.25倍
                push_queue_prob = random.random()
                if push_queue_prob < self.ap_task_queues_prob:
                    temp_ap_task_queue.put(task_id)
                speed_count_idx = 1
            self.ap_task_queues[ap_id] = temp_ap_task_queue
        # 由于任务全部随机了，所以直接用下标修改任务执行状态不合理
        # 根据task_id更改任务的执行状态
        for i, temp_task in enumerate(self.task_data):
            if temp_task[0] == task_id:
                self.task_data[i][-1] = 1
                # print("任务id为", task_id, "的任务已经执行")
                break
        # 计算机器人的任务卸载/本地执行的时间和能源消耗
        # 时间消耗
        self.calculate_time_consume(robot_id, action, speed_count_num, speed_count_idx)
        # 能量消耗
        self.calculate_power_consume(robot_id, action, speed_count_num, speed_count_idx)
        # 针对ACC修改的reward：分别是能量消耗奖励和时间消耗奖励
        # weight = self.weight
        # reward = weight * self.time_consume + (1 - weight) * self.power_consume
        power_reward = self.power_consume
        time_reward = self.time_consume

        # 判断是否结束执行
        task_data_numpy = np.array(self.task_data)
        last_column = task_data_numpy[:, -1]  # 获取数组中每行的最后一个元素
        done = np.all(last_column == 1)
        # next_state(能量消耗，时间消耗，任务数据), power_reward, time_reward, done
        return [self.power_consume, self.time_consume, self.task_data], power_reward, time_reward, done, self.ap_task_queues[ap_id]





if __name__ == '__main__':
    print("test")
    # task_file = '../task_generate/data.pickle'
    # data = task_state_init(task_file=task_file)
    # print(data)
    # env = Easy_task_offloading()
    # env.task_data
    # step的测试
    # 创建环境实例
    env = Easy_task_offloading()
    env.reset()
    # 创建一个随机动作，长度为机器人数量
    random_actions = []
    for _ in range(1):
        # 随机选择一个任务和决策（本地执行或卸载到云端）
        task_id = np.random.randint(len(env.task_data))
        decision = np.random.randint(2)
        random_actions.append([task_id, decision])

    print("Before Updated power consumption:", env.power_consume)
    print("Before Updated time consumption:", env.time_consume)
    act = random_actions[0]
    # 调用step方法，传入随机动作
    next_state, reward, done = env.step(1, act)

    # 打印更新后的机器人能量消耗和时间消耗
    print("Updated power consumption:", env.power_consume)
    print("Updated time consumption:", env.time_consume)


# step废代码
# for idx, temp_action in enumerate(action):
        # print[idx, [task_id, offloading_action]]
        # idx是机器人的id，action中的task_id为任务id,action中的decison为决策，0是本地执行，1是卸载云端
        # temp_action example:[1,0]
        # task_id = temp_action[0]
        # decision = temp_action[1]
        # 根据task_id更改任务的执行状态
        # self.task_data[task_id][-1] = 1
        # 计算机器人的任务卸载/本地执行的时间和能源消耗
        # 时间消耗
        # self.calculate_time_consume(idx, temp_action)
        # 能量消耗
        # self.calculate_power_consume(idx, temp_action)