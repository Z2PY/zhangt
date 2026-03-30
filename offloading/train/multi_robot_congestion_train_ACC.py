import copy
import os
import pickle
import random

import torch
import numpy as np
import matplotlib.pyplot as plt

from algo.ActorCriticCritic import ActorCriticCritic
import time
import sys
from tqdm import tqdm

from algo.CongestionMultiActorCriticCritic import CongestionMultiActorCriticCritic
from algo.MultiActorCriticCritic import MultiActorCriticCritic
from config import get_config
from envs.multi_robot_congestion_task_offloading_ACC import Multi_Robot_congestion_task_offloading_ACC
from envs.multi_robot_task_offloading_ACC import Multi_Robot_task_offloading_ACC
from utils.state_concat import state_concat


# 多机器人的信道冲突任务卸载ACC算法train函数
def train_on_policy_agent(env, agent, num_episodes):
    return_list = []
    for i in range(10):
        with tqdm(total=int(num_episodes/10), desc='Iteration %d' % i) as pbar:
            for i_episode in range(int(num_episodes/10)):
                episode_power_return = 0
                episode_time_return = 0
                transition_dict = {'states': [], 'actions': [], 'next_states': [], 'rewards': [], 'dones': []}
                state, ap_queues = env.reset()
                robot_queues = env.robot_task_queues
                # 此时的state:(10,1),(10,1),(2500,7)；（3，1*Queue）
                task_data = np.array(state[2])
                done = False
                while not done:
                    # task_id 代表最终决定执行任务的id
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
                    # ap_info 第一个是队列长度，第二个是任务id
                    # 状态拼接开始
                    real_state = state_concat(state, ap_info)
                    state_copy = copy.deepcopy(real_state)
                    # 不知道为什么state会自动跟着next_state跑，所以用deepcopy保存一下
                    offloading_action = agent.take_action(real_state, robot_id, task_idx)
                    # 使用ACC中的actor网络得到动作0或者1的概率，然后直接采样出动作
                    # 将task_id和action拼接成action用于环境更新状态
                    action = [task_idx, offloading_action]
                    # next_state, power_reward, time_reward, done = env.step(robot_id, action)
                    next_state, power_reward, time_reward, done, next_ap_queue = env.step(robot_id, action, ap_id)
                    # 将对应的状态，动作，奖励，是否完成的变量值进行对应变换,变为向量，再放入转移字典中
                    # state变换为10+10+7 能量消耗，时间消耗，任务数据, ap任务队列数据
                    power_consume = state_copy[0]
                    time_consume = state_copy[1]
                    task_data = state_copy[2]
                    ap_info = state_copy[3]
                    # 获取对应id的task_data_array
                    for i, temp_task_data in enumerate(task_data):
                        if temp_task_data[0] == task_idx:
                            task_data_array = np.array(task_data[i])
                            break
                    ap_info_array  = np.array(ap_info)
                    state_vector = np.concatenate(
                        [power_consume.flatten(), time_consume.flatten(),
                         task_data_array.flatten(), ap_info_array.flatten()])
                    # next_state的变换 新的状态噢！
                    next_power_consume = state_copy[0]
                    next_time_consume = state_copy[1]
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
                    # 两个不同奖励的拼接，直接变成一个list？ 每个list的内容是一个(10,1)的ndarray，不同的critic用不同的reward就好
                    all_reward = [power_reward, time_reward]
                    transition_dict['states'].append(state_vector)
                    transition_dict['actions'].append(action[1])
                    transition_dict['next_states'].append(next_state_vector)
                    transition_dict['rewards'].append(all_reward)
                    transition_dict['dones'].append(done)
                    # print("state trans...", action[0])
                    state = next_state
                    # 确保episode_return 是all_reward的累加
                    episode_power_return += all_reward[0]
                    episode_time_return += all_reward[1]
                    # print('episode_returngenerated.')
                return_list.append([episode_power_return, episode_time_return])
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
    actor_lr = 2e-2
    critic_lr = 1e-2
    # critic_lr, gamma
    critic_lr = 0.005
    critic_lr = 0.001 # no!
    critic_lr = 0.003
    power_critic_lr = 0.002 # good!
    time_critic_lr = 0.002 # good!
    # 目前最佳的学习率：actor_lr = 2e-2, power_critic_lr = 0.002, time_critic_lr = 0.002 # good!
    num_episodes = 1000
    # hidden_dim = 128
    hidden_dim1 = 32
    hidden_dim2 = 16
    gamma = 0.98
    gamma = 0.8
    # device = torch.device("cuda") if torch.cuda.is_available() else torch.device(
    #    "cpu")
    device = torch.device("cpu")
    env_name = 'multi_robot_congestion_offloading_ACC'
    env = Multi_Robot_congestion_task_offloading_ACC()
    env.seed(0)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    # state_dim = env.observation_space.shape[0]
    state_dim = env.observation_space
    # # 现在的状态维度是29，10能量消耗10时间消耗7任务数据2AP队列信息
    action_dim = env.action_space
    # action_dim = env.action_space.n
    # 获取环境中的robot_task_queue
    robot_task_queues = env.robot_task_queues
    # 此处的action是输出卸载/不卸载的指令，真实的step函数需要的动作是由任务id和卸载决策一起组成的
    # 在acc中使用更复杂的actor网络以解决任务数量大于2000时网络梯度出现的问题
    agent = CongestionMultiActorCriticCritic(state_dim, hidden_dim1,
                                             hidden_dim2, action_dim, actor_lr, power_critic_lr,
                                             time_critic_lr,gamma, robot_task_queues, device=device)
    # 两个critic用不同的学习率。
    # replay_buffer = ReplayBuffer(state_dim, action_dim)
    # off_policy: env, agent, num_episodes, replay_buffer, minimal_size, batch_size
    return_list = train_on_policy_agent(env, agent, num_episodes)
    reward_weight = env.weight
    real_episode_list = []
    for arr in return_list:
        real_episode_list.append(reward_weight * arr[0] + (1 - reward_weight) * arr[1])
    # episodes_list = list(range(len(return_list)))
    episodes_list = list(range(len(real_episode_list)))
    time_stamp = time.time()
    folder_path = "../results/"
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    # 得到任务数，用于给图片标题加相关信息
    task_num = len(env.task_data)
    result_path = f"{env_name}_multiACC_{num_episodes}_episodes_{task_num-1}_tasks_{time_stamp}.pickle"
    file_path = os.path.join(folder_path, result_path)
    with open(file_path, 'wb') as f:
        pickle.dump(real_episode_list, f)
    print("（10，1)大小的real_episode_list已保存")
    actor_loss, power_critic_loss, time_critic_loss = agent.loss_value()
    # 对两种loss值进行绘图
    # 把两种loss合并为一个数组，便于保存pickle数据
    loss_list = [actor_loss, [power_critic_loss, time_critic_loss]]
    loss_folder_path = "../results/loss"
    if not os.path.exists(loss_folder_path):
        os.makedirs(loss_folder_path)
    # 信息直接用上面已经得到的
    loss_result_path = f"{env_name}_conge_multiACC_{num_episodes}_episodes_{task_num}tasks_losses_{time_stamp}.pickle"
    loss_file_path = os.path.join(loss_folder_path, loss_result_path)
    with open(loss_file_path, 'wb') as f:
        pickle.dump(loss_list, f)

    valid_return_list = []
    # 将actor_loss和critic_loss进行绘制
    # 创建一个数字图窗口
    plt.figure(figsize=(10, 6))

    # 绘制 actor_loss 曲线，横轴为 episodes
    plt.plot(episodes_list, actor_loss, label='Actor Loss', color='blue')

    # 绘制 power_critic_loss 曲线，横轴为 episodes
    plt.plot(episodes_list, power_critic_loss, label='Power Critic Loss', color='red')

    # 绘制 power_critic_loss 曲线，横轴为 episodes
    plt.plot(episodes_list, time_critic_loss, label='Time Critic Loss', color='green')

    # 添加标题和标签
    plt.title('Congestion Actor Loss & two type of Critic Loss {}-data-Actor-Critic2 on {}'.format(task_num, env_name))
    plt.xlabel('Episode')
    plt.ylabel('Loss')

    # 添加图例
    plt.legend()

    # 显示图形
    # plt.show()
    for arr in real_episode_list:
        valid_return_list.append(arr[1])
    # plt.plot(episodes_list, return_list)
    plt.plot(episodes_list, valid_return_list)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('{}-data-multiRobot-Actor-2Critic on {}'.format(task_num, env_name))  # need modify
    plt.show()

    # mv_return = moving_average(return_list, 9)
    mv_return = moving_average(valid_return_list, 9)
    plt.plot(episodes_list, mv_return)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('{}-data-multiRobot-Actor-2Critic on {}'.format(task_num, env_name))  # need modify
    plt.show()


if __name__ == "__main__":
    start = time.perf_counter()
    main(sys.argv[1:])
    end = time.perf_counter()
    runTime = end - start
    print("Running Time：", runTime, "s")