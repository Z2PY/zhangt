# 合并原始状态（能量消耗，时间消耗，任务数据）以及ap任务队列信息的方法，得到总的新状态
def state_concat(origin_state, ap_info):
    energy_consume = origin_state[0]
    time_consume = origin_state[1]
    task_data = origin_state[2]
    return [energy_consume, time_consume, task_data, ap_info]