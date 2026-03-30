import random
# 生成250个任务
num_tasks = 250
tasks = [(i+1, random.randint(1, 10)) for i in range(num_tasks)]  # (任务ID, 优先级)
# 生成10个机器人
num_robots = 10
robots = {f'Robot_{i+1}': [] for i in range(num_robots)}
# 按优先级降序排序任务
tasks.sort(key=lambda x: x[1], reverse=True)
# 基于优先级分配任务
for task in tasks:
    # 找到任务最少的机器人
    least_loaded_robot = min(robots, key=lambda k: len(robots[k]))
    robots[least_loaded_robot].append(task)
# 打印分配结果
for robot_name, task_list in robots.items():
    print(f"{robot_name}: {task_list}")
# 检查总任务数是否正确
total_assigned_tasks = sum(len(task_list) for task_list in robots.values())
print(f"Total assigned tasks: {total_assigned_tasks}")