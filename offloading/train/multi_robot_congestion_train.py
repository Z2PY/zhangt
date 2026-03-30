import copy
import os
import pickle
import random

import torch
import numpy as np
import matplotlib.pyplot as plt

from algo.CongestionMultiRobotActorCritic import CongestionMultiActorCritic
from envs.multi_robot_congestion_task_offloading import Multi_Robot_congestion_task_offloading
import time
import sys
from tqdm import tqdm
from config import get_config
from utils.state_concat import state_concat


# 考虑信道拥堵的AC train函数
def count_last_digit_one(arr):
    count = 0
    for sub_array in arr:
        if sub_array[-1] == 1:
            count += 1
    return count
def train_on_policy_agent(env, agent, num_episodes):
    return_list = []
    for i in range(10):
        with tqdm(total=int(num_episodes/10), desc='Iteration %d' % i) as pbar:
            for i_episode in range(int(num_episodes/10)):
                episode_return = 0
                transition_dict = {'states': [], 'actions': [], 'next_states': [], 'rewards': [], 'dones': []}
                state, ap_queues = env.reset()  # 在这里得到重置了的状态以及ap_queues。
                robot_queues = env.robot_task_queues
                # 此时的state:(10,1),(10,1),(2500,7);(3,1*Queue)
                task_data = np.array(state[2])
                done = False
                # print("任务长度：", count_last_digit_one(task_data), "done状态：", done)
                while not done:
                    # task_idx代表最终决定执行的任务id
                    queue_lengths = [q.qsize() for q in robot_queues]
                    max_length = max(queue_lengths)
                    # find max length's robot's id(maybe not only one robot's id)
                    robot_ids = [i for i, length in enumerate(queue_lengths) if length == max_length]
                    robot_id = random.choice(robot_ids)
                    task_idx = robot_queues[robot_id].get()
                    # 得到了机器人的id 和任务的id ，需要根据机器人和ap的距离找到距离机器人最近的ap的id们（不排除距离相同的情况）
                    ap_ids = env.get_ap_ids(robot_id)
                    ap_id = random.choice(ap_ids)
                    ap_queue = ap_queues[ap_id]
                    ap_info = [ap_queue.qsize(), 0 if ap_queue.empty() else ap_queue.queue[0]] # 队列长度和队首元素
                    # ap_info，第一个元素是队列长度，第二个是任务id
                    # TODO: 将ap_info中的task_id改成传输时间
                    # 状态拼接 使用状态拼接方法进行拼接。
                    real_state = state_concat(state, ap_info)
                    state_copy = copy.deepcopy(real_state)
                    # 不知道为什么state会自动跟着next_state跑，所以用deepcopy保存一下
                    offloading_action = agent.take_action(real_state, robot_id, task_idx) # 得到动作0或者1的概率，然后直接采样出动作
                    # 将task_id和action以及robot_id拼接成action用于环境更新状态
                    action = [task_idx, offloading_action]
                    next_state, reward, done, next_ap_queue = env.step(robot_id, action, ap_id)
                    # 将对应的状态，动作，奖励，是否完成的变量值进行对应变换,变为向量，再放入转移字典中
                    # state变换为10+10+7+2 能量消耗，时间消耗，任务数据, ap任务队列数据
                    power_consume = state_copy[0]
                    time_consume = state_copy[1]
                    task_data = state_copy[2]
                    ap_info = state_copy[3]
                    # 获取对应id的task_data_array
                    for i, temp_task_data in enumerate(task_data):
                        if temp_task_data[0] == task_idx:
                            task_data_array = np.array(task_data[i])
                            break
                    ap_info_array = np.array(ap_info)
                    state_vector = np.concatenate(
                        [power_consume.flatten(), time_consume.flatten(),
                         task_data_array.flatten(), ap_info_array.flatten()])
                    # next_state的变换 这里的是新的状态！！
                    next_power_consume = state[0]
                    next_time_consume = state[1]
                    new_task_data = state[2]
                    # 处理next_ap_queue
                    next_ap_info = [next_ap_queue.qsize(), 0 if next_ap_queue.empty() else next_ap_queue.queue[0]]
                    next_ap_info_array = np.array(next_ap_info)
                    for i, temp_task_data in enumerate(task_data):
                        if temp_task_data[0] == task_idx:
                            next_task_data_array = np.array(new_task_data[i])
                            break
                    next_state_vector = np.concatenate(
                        [next_power_consume.flatten(), next_time_consume.flatten(),
                         next_task_data_array.flatten(), next_ap_info_array.flatten()])
                    transition_dict['states'].append(state_vector)
                    transition_dict['actions'].append(action[1])
                    transition_dict['next_states'].append(next_state_vector)
                    transition_dict['rewards'].append(reward)
                    transition_dict['dones'].append(done)
                    state = next_state
                    task_data = new_task_data
                    episode_return += reward
                return_list.append(episode_return)
                agent.update(robot_id, transition_dict)
                if (i_episode+1) % 10 == 0:
                    pbar.set_postfix({'episode': '%d' % (num_episodes/10 * i + i_episode+1), 'return': '%.3f' % np.mean(return_list[-10:])})
                pbar.update(1)
    return return_list
def moving_average(a, window_size):
    cumulative_sum = np.cumsum(np.insert(a, 0, 0))
    middle = (cumulative_sum[window_size:] - cumulative_sum[:-window_size]) / window_size
    r = np.arange(1, window_size-1, 2)
    begin = np.cumsum(a[:window_size-1])[::2] / r
    end = (np.cumsum(a[:-window_size:-1])[::2] / r)[::-1]
    return np.concatenate((begin, middle, end))
def main(args):
    # actor_lr = 1e-2
    actor_lr = 2e-2
    critic_lr = 1e-2
    num_episodes = 1000
    # hidden_dim = 128
    # hidden_dim = 64
    hidden_dim1 = 64
    hidden_dim2 = 32
    gamma = 0.98
    # device = torch.device("cuda") if torch.cuda.is_available() else torch.device(
    #    "cpu")
    device = torch.device("cpu")
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    env_name = 'multi_robot_congestion_offloading'
    env = Multi_Robot_congestion_task_offloading()
    env.seed(0)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    # state_dim = env.observation_space.shape[0]
    state_dim = env.observation_space
    # 现在的状态维度是29，10能量消耗10时间消耗7任务数据2AP队列信息
    action_dim = env.action_space
    # action_dim = env.action_space.n
    # 此处的action是输出卸载/不卸载的指令，真实的step函数需要的动作是由任务id和卸载决策一起组成的 TO_DO:AC的修改，使其可对10个机器人的任务都可以进行调度
    agent = CongestionMultiActorCritic(state_dim, hidden_dim1, hidden_dim2, action_dim, actor_lr, critic_lr,
                        gamma, env.robot_task_queues,device=device)
    # replay_buffer = ReplayBuffer(state_dim, action_dim)
    # off_policy: env, agent, num_episodes, replay_buffer, minimal_size, batch_size
    return_list = train_on_policy_agent(env, agent, num_episodes)

    episodes_list = list(range(len(return_list)))
    time_stamp = time.time()
    folder_path = "../results/"
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    # 得到任务数，用于给图片标题加相关信息
    task_num = len(env.task_data)
    result_path = f"{env_name}_multiAC_{num_episodes}_episodes_{task_num}tasks_{time_stamp}.pickle"
    file_path = os.path.join(folder_path, result_path)
    with open(file_path, 'wb') as f:
        pickle.dump(return_list, f)
    print("（10，1)大小的result_list已保存")
    valid_return_list = []
    for arr in return_list:
        valid_return_list.append(arr[1])
    # plt.plot(episodes_list, return_list)
    plt.plot(episodes_list, valid_return_list)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('{}-data-Actor-Critic on {}'.format(task_num, env_name))  # need modify
    plt.show()

    # mv_return = moving_average(return_list, 9)
    mv_return = moving_average(valid_return_list, 9)
    plt.plot(episodes_list, mv_return)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('{}-data-Actor-Critic on {}'.format(task_num, env_name))  # need modify
    plt.show()


if __name__ == "__main__":
    start = time.perf_counter()
    main(sys.argv[1:])
    end = time.perf_counter()
    runTime = end - start
    print("Running Time：", runTime, "s")