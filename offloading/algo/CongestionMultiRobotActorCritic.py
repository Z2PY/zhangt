import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
# from network.PolicyNet import PolicyNet
from network.PolicyNet_complex import PolicyNet_complex
from network.ValueNet import ValueNet
from envs.easy_task_offloading import Easy_task_offloading

# 信道拥堵下的AC网络，输入和输出与multiAC不同
class CongestionMultiActorCritic:
    def __init__(self, state_dim, hidden_dim1, hidden_dim2, action_dim, actor_lr, critic_lr,
                 gamma, robots_task_queues, device):
        # self.actor = PolicyNet(state_dim, hidden_dim1, action_dim).to(device)  # 策略网络
        self.actor = PolicyNet_complex(state_dim, hidden_dim1, hidden_dim2, action_dim).to(device)  # 策略网络
        self.critic = ValueNet(state_dim, hidden_dim1).to(device)   # 价值网络
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.gamma = gamma
        self.device = device
        # self.robot_id = robot_id 没有robotid作为输入参数了，此时按照robot的队列来决定
        self.robot_task_queues = robots_task_queues
    def take_action(self, state, robot_id, task_id):
        task_data = state[2][task_id]
        # 得到了task_id对应的任务数据，是一个长度为7的list，现在将状态进行转化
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
        # probs有概率为nan和nan，需要修改。。
        # # 检查是否有nan值
        # if torch.isnan(probs).any():
        #     # 如果存在nan值，你可以选择抛出异常、记录日志或采取其他措施
        #     # 这里我们简单地返回一个默认的动作（比如总是选择动作0）
        #     print("Warning: Actor output contains NaN values, defaulting to action 1.")
        #     return 1
        # else:
        #     action_dist = torch.distributions.Categorical(probs)
        #     action = action_dist.sample()
        #     return action.item()
        try:
            action = action_dist.sample()
            return action.item()
        except RuntimeError as e:
            print("捕获到了异常")
            # 打印堆栈跟踪，帮助定位问题
            import traceback
            traceback.print_exc()
        # return 1
        return action.item()

    def update(self, robot_id, transition_dict):
        states = torch.tensor(np.array(transition_dict['states']),
                              dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(
            self.device)
        rewards = torch.stack([torch.tensor(arr[robot_id], dtype=torch.float) for arr in transition_dict['rewards']]).squeeze().to(self.device)
        # rewards = torch.tensor(transition_dict['rewards'],
        #                        dtype=torch.float).to(self.device)
        next_states = torch.tensor(np.array(transition_dict['next_states']),
                                   dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'],
                             dtype=torch.float).view(-1, 1).to(self.device)

        # 时序差分目标 切记都要float32啊！！！！！！！
        # temp = self.critic(next_states)
        rewards = rewards.unsqueeze(1)
        td_target = (rewards + self.gamma * self.critic(next_states) *
                     (1 - dones))
        td_delta = td_target - self.critic(states)  # 时序差分误差
        log_probs = torch.log(self.actor(states).gather(1, actions))
        actor_loss = torch.mean(-log_probs * td_delta.detach())
        ## debug begin
        # critic_output = self.critic(states)
        # print(critic_output.size())
        # print(td_target.size())
        ## debug ending

        # 均方误差损失函数
        critic_loss = torch.mean(
            F.mse_loss(self.critic(states), td_target.detach()))
        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()
        actor_loss.backward()  # 计算策略网络的梯度
        critic_loss.backward()  # 计算价值网络的梯度
        self.actor_optimizer.step()  # 更新策略网络的参数
        self.critic_optimizer.step()  # 更新价值网络的参数

if __name__ == '__main__':
    actor_lr = 1e-3
    critic_lr = 1e-2
    num_episodes = 1000
    hidden_dim = 128
    gamma = 0.98
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device(
        "cpu")

    env_name = 'easy_offloading'
    env = Easy_task_offloading()
    env.reset()
    env.seed(0)
    torch.manual_seed(0)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    # 此处的action是输出卸载/不卸载的指令，真实的step函数需要的动作是由任务id和卸载决策一起组成的
    agent = ActorCritic(state_dim, hidden_dim, action_dim, actor_lr, critic_lr,
                        gamma, device)

    return_list = rl_utils.train_on_policy_agent(env, agent, num_episodes)

    episodes_list = list(range(len(return_list)))
    plt.plot(episodes_list, return_list)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('Actor-Critic on {}'.format(env_name))
    plt.show()

    mv_return = rl_utils.moving_average(return_list, 9)
    plt.plot(episodes_list, mv_return)
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('Actor-Critic on {}'.format(env_name))
    plt.show()