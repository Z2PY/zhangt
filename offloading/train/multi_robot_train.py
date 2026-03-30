import copy
import os
import pickle
import random

import torch
import numpy as np
import matplotlib.pyplot as plt

from algo.MultiRobotActorCritic import MultiActorCritic
from envs.multi_robot_easy_task_offloading import Multi_Robot_task_offloading
import time
import sys
from tqdm import tqdm
from config import get_config
# 多机器人的简单任务卸载complex_AC算法train函数
def count_last_digit_one(arr):
    count = 0
    for sub_array in arr:
        if sub_array[-1] == 1:
            count += 1
    return count
def train_off_policy_agent(env, agent, num_episodes, replay_buffer, minimal_size, batch_size):
    return_list = []
    for i in range(10):
        with tqdm(total=int(num_episodes/10), desc='Iteration %d' % i) as pbar:
            for i_episode in range(int(num_episodes/10)):
                episode_return = 0
                state = env.reset()
                done = False
                while not done:
                    action = agent.take_action(state)
                    next_state, reward, done, _ = env.step(action)
                    replay_buffer.add(state, action, reward, next_state, done)
                    state = next_state
                    episode_return += reward
                    if replay_buffer.size() > minimal_size:
                        b_s, b_a, b_r, b_ns, b_d = replay_buffer.sample(batch_size)
                        transition_dict = {'states': b_s, 'actions': b_a, 'next_states': b_ns, 'rewards': b_r, 'dones': b_d}
                        agent.update(transition_dict)
                return_list.append(episode_return)
                if (i_episode+1) % 10 == 0:
                    pbar.set_postfix({'episode': '%d' % (num_episodes/10 * i + i_episode+1), 'return': '%.3f' % np.mean(return_list[-10:])})
                pbar.update(1)
    return return_list
def train_on_policy_agent(env, agent, num_episodes):
    return_list = []
    actor_loss_list = []
    critic_loss_list = []
    for i in range(10):
        with tqdm(total=int(num_episodes/10), desc='Iteration %d' % i) as pbar:
            for i_episode in range(int(num_episodes/10)):
                episode_return = 0
                transition_dict = {'states': [], 'actions': [], 'next_states': [], 'rewards': [], 'dones': []}
                state = env.reset()
                robot_queues = env.robot_task_queues
                # 此时的state:(10,1),(10,1),(2500,7)
                task_data = np.array(state[2])
                done = False
                # print("任务长度：", count_last_digit_one(task_data), "done状态：", done)
                while not done:
                    # task_idx代表最终决定执行的任务id
                    # if count_last_digit_one(task_data) == 199:
                        # print("aa")
                    queue_lengths = [q.qsize() for q in robot_queues]
                    max_length = max(queue_lengths)
                    # find max length's robot's id(maybe not only one robot's id)
                    robot_ids = [i for i, length in enumerate(queue_lengths) if length == max_length]
                    robot_id = random.choice(robot_ids)
                    task_idx = robot_queues[robot_id].get()
                    state_copy = copy.deepcopy(state)
                    # 不知道为什么state会自动跟着next_state跑，所以用deepcopy保存一下
                    offloading_action = agent.take_action(state, robot_id, task_idx) # 得到动作0或者1的概率，然后直接采样出动作
                    # 将task_id和action以及robot_id拼接成action用于环境更新状态
                    action = [task_idx, offloading_action]
                    next_state, reward, done = env.step(robot_id, action)
                    # 将对应的状态，动作，奖励，是否完成的变量值进行对应变换,变为向量，再放入转移字典中
                    # state变换为10+10+7 能量消耗，时间消耗，任务数据
                    power_consume = state_copy[0]
                    time_consume = state_copy[1]
                    task_data = state_copy[2]
                    # 获取对应id的task_data_array
                    for i, temp_task_data in enumerate(task_data):
                        if temp_task_data[0] == task_idx:
                            task_data_array = np.array(task_data[i])
                            break
                    state_vector = np.concatenate(
                        [power_consume.flatten(), time_consume.flatten(), task_data_array.flatten()])
                    # next_state的变换 这里的是新的状态！！
                    next_power_consume = state[0]
                    next_time_consume = state[1]
                    new_task_data = state[2]
                    for i, temp_task_data in enumerate(task_data):
                        if temp_task_data[0] == task_idx:
                            next_task_data_array = np.array(new_task_data[i])
                            break
                    next_state_vector = np.concatenate(
                        [next_power_consume.flatten(), next_time_consume.flatten(), next_task_data_array.flatten()])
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
    actor_lr = 2e-2 # new optimal
    # actor_lr = 1e-2 # new optimal
    # critic_lr = 1e-3  # new
    # actor_lr = 1e-3 # old
    critic_lr = 1e-2 #old optimal

    num_episodes = 1000
    hidden_dim = 128
    hidden_dim1 = 16
    hidden_dim2 = 8
    # gamma = 0.98
    gamma = 0.95
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device(
       "cpu")
    # device = torch.device("cpu")
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    env_name = 'multi_robot_easy_offloading'
    env = Multi_Robot_task_offloading()
    env.seed(0)
    # env.reset()
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    # state_dim = env.observation_space.shape[0]
    state_dim = env.observation_space
    action_dim = env.action_space
    # action_dim = env.action_space.n
    # 获取环境中的robot_task_queue
    robot_task_queues = env.robot_task_queues
    # 此处的action是输出卸载/不卸载的指令，真实的step函数需要的动作是由任务id和卸载决策一起组成的 TO_DO:AC的修改，使其可对10个机器人的任务都可以进行调度
    agent = MultiActorCritic(state_dim, hidden_dim1, hidden_dim2, action_dim, actor_lr, critic_lr,
                        gamma, robot_task_queues,device=device)
    # replay_buffer = ReplayBuffer(state_dim, action_dim)
    # off_policy: env, agent, num_episodes, replay_buffer, minimal_size, batch_size
    return_list = train_on_policy_agent(env, agent, num_episodes)
    episodes_list = list(range(len(return_list)))
    time_stamp = time.time()
    folder_path = "../results/rewards"
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    # 得到任务数，用于给图片标题加相关信息
    task_num = len(env.task_data)
    result_path = f"{env_name}_complex_multiAC_{num_episodes}_episodes_{task_num}tasks_rewards_{time_stamp}.pickle"
    file_path = os.path.join(folder_path, result_path)
    with open(file_path, 'wb') as f:
        pickle.dump(return_list, f)
    print("（10，1)大小的result_list已保存")
    actor_loss, critic_loss = agent.loss_value()
    # 对两种loss值进行绘图
    # 把两种loss合并为一个数组，便于保存pickle数据
    loss_list = [actor_loss, critic_loss]
    loss_folder_path = "../results/loss"
    if not os.path.exists(loss_folder_path):
        os.makedirs(loss_folder_path)
    # 信息直接用上面已经得到的
    loss_result_path = f"{env_name}_complex_multiAC_{num_episodes}_episodes_{task_num}tasks_losses_{time_stamp}.pickle"
    loss_file_path = os.path.join(loss_folder_path, loss_result_path)
    with open(loss_file_path, 'wb') as f:
        pickle.dump(loss_list, f)
    valid_return_list = []
    # 将actor_loss和critic_loss进行绘制
    # 创建一个数字图窗口
    plt.figure(figsize=(10, 6))

    # 绘制 actor_loss 曲线，横轴为 episodes
    plt.plot(episodes_list, actor_loss, label='Actor Loss', color='blue')

    # 绘制 critic_loss 曲线，横轴为 episodes
    plt.plot(episodes_list, critic_loss, label='Critic Loss', color='red')

    # 添加标题和标签
    plt.title('Complex Actor Loss & Critic Loss {}-data-Actor-Critic on {}'.format(task_num, env_name))
    plt.xlabel('Episode')
    plt.ylabel('Loss')

    # 添加图例
    plt.legend()

    # 显示图形
    # plt.show()

    for arr in return_list:
        valid_return_list.append(arr[1])
    # plt.plot(episodes_list, return_list)
    plt.plot(episodes_list, valid_return_list)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('{}-data-Actor-Critic on {}'.format(task_num, env_name))  # need modify
    # plt.show()

    # mv_return = moving_average(return_list, 9)
    mv_return = moving_average(valid_return_list, 9)
    plt.plot(episodes_list, mv_return)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('{}-data-Actor-Critic on {}'.format(task_num, env_name))  # need modify
    # plt.show()


if __name__ == "__main__":
    start = time.perf_counter()
    main(sys.argv[1:])
    end = time.perf_counter()
    runTime = end - start
    print("Running Time：", runTime, "s")