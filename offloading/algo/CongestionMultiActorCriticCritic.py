import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from network.PolicyNet import PolicyNet
from network.PolicyNet_complex import PolicyNet_complex
from network.ValueNet import ValueNet
from envs.easy_task_offloading import Easy_task_offloading
# 多机器人信道冲突ACC算法实现
class CongestionMultiActorCriticCritic:
    def __init__(self, state_dim, hidden_dim1, hidden_dim2, action_dim, actor_lr, power_critic_lr, time_critic_lr,
                 gamma, robots_task_queues, device):
        # self.actor = PolicyNet(state_dim, hidden_dim1, action_dim).to(device)  # 简单的策略网络
        self.actor = PolicyNet_complex(state_dim, hidden_dim1, hidden_dim2, action_dim).to(device)  # 复杂的策略网络
        self.power_critic = ValueNet(state_dim, hidden_dim1).to(device)  # 与能耗相关的价值网络
        self.time_critic = ValueNet(state_dim, hidden_dim1).to(device)  # 与时间相关的价值网络
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.power_critic_optimizer = torch.optim.Adam(self.power_critic.parameters(), lr=power_critic_lr)
        self.time_critic_optimizer = torch.optim.Adam(self.time_critic.parameters(), lr=time_critic_lr)
        self.gamma = gamma
        self.device = device
        self.robot_task_queues = robots_task_queues
        self.actor_losses = []
        self.critic1_losses = []
        self.critic2_losses = []

    def take_action(self, state, robot_id, task_id):
        task_data = state[2][task_id]
        # 沿用actorcritic的takeaction 接收状态和任务id，将其输入到actor网络中得到所需的动作
        # 得到了task_id对应的任务数据，长度为7的list，现在添加AP任务队列的数据，进行总的状态转化
        power_consume = state[0]
        time_consume = state[1]
        ap_info = state[3]
        task_data_array = np.array(task_data)
        ap_info_array = np.array(ap_info)
        state_vector = np.concatenate([power_consume.flatten(), time_consume.flatten(),
                                       task_data_array.flatten(), ap_info_array.flatten()])
        state = torch.tensor(state_vector, dtype=torch.float).unsqueeze(0).to(self.device)
        probs = self.actor(state)
        action_dist = torch.distributions.Categorical(probs)
        action = action_dist.sample()
        return action.item()

    def update(self, robot_id, transition_dict):
        states = torch.tensor(np.array(transition_dict['states']),
                              dtype=torch.float).to((self.device))
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(
            self.device)
        #
        rewards = transition_dict['rewards']
        # 1000多个reward，每个元素是2个list，分别是power和time reward
        power_rewards  = []
        time_rewards = []
        for reward in rewards:
            power_rewards.append(reward[0])
            time_rewards.append(reward[1])
        power_reward_tensor = torch.stack(
            [torch.tensor(arr[robot_id], dtype=torch.float) for arr in power_rewards]).squeeze().to(self.device)
        time_reward_tensor = torch.stack(
            [torch.tensor(arr[robot_id], dtype=torch.float) for arr in time_rewards]).squeeze().to(self.device)
        power_reward_tensor = power_reward_tensor.unsqueeze(1)
        time_reward_tensor = time_reward_tensor.unsqueeze(1)

        next_states = torch.tensor(np.array(transition_dict['next_states']),
                                   dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'],
                             dtype=torch.float).view(-1, 1).to(self.device)
        # 时序差分目标 都要float32类型
        # temp1 = self.power_critic(next_states)
        # temp2 = self.time_critic(next_states)
        # power_critic's update
        td_power_target = (power_reward_tensor + self.gamma * self.power_critic(next_states) *
                           (1 - dones))
        td_power_delta = td_power_target - self.power_critic(states)  # power critic的时序差分误差
        td_time_target = (time_reward_tensor + self.gamma * self.time_critic(next_states) *
                          (1 - dones))
        td_time_delta = td_time_target - self.time_critic(states)  # time critic的时序差分误差
        log_probs = torch.log(self.actor(states).gather(1, actions))
        # 加权td_target
        weight = 0.2
        td_weighted_target = weight * td_power_delta + (1 - weight) * td_time_delta
        actor_loss = torch.mean(-log_probs * td_weighted_target)
        # 均方误差损失函数
        power_critic_loss = torch.mean(
            F.mse_loss(self.power_critic(states), td_power_target.detach()))
        temp1 = self.power_critic(states)
        temp2 = self.time_critic(states)
        temp3 = td_power_target.detach()
        temp4 = td_time_target.detach()
        time_critic_loss = torch.mean(
            F.mse_loss(self.time_critic(states), td_time_target.detach()))
        self.actor_losses.append(actor_loss.item())
        self.critic1_losses.append(power_critic_loss.item())
        self.critic2_losses.append(time_critic_loss.item())
        self.actor_optimizer.zero_grad()
        self.power_critic_optimizer.zero_grad()
        self.time_critic_optimizer.zero_grad()
        actor_loss.backward()  # 计算策略网络的梯度
        power_critic_loss.backward()  # 计算power价值网络的梯度
        time_critic_loss.backward()  # 计算time价值网络的梯度
        self.actor_optimizer.step()  # 更新策略网络的参数
        self.power_critic_optimizer.step()  # 更新power价值网络的参数
        self.time_critic_optimizer.step()  # 更新time价值网络的参数
    def loss_value(self):
        return self.actor_losses, self.critic1_losses, self.critic2_losses