import pandas as pd
import pickle

def read_pickle_file(filename):
    with open(filename, 'rb') as f:
        data = pickle.load(f)
    return data
if __name__ == '__main__':
    # 读取两个文件
    small_net_datas = read_pickle_file('test_results.pickle')
    big_net_datas = read_pickle_file('test_big_results.pickle')
    all_data = []
    for idx, (small_net_data,big_net_data) in enumerate(zip(small_net_datas,big_net_datas), start = 0):
        task_num = 2500
        if idx > task_num - 1:
            break # 用于生成批量数据 # need modify# need modify
        data_entry = {
            'id': idx,
            'data_size': small_net_data['data_size'],
            'small_net_data_accuracy': small_net_data['accuracy'],
            'big_net_data_accuracy': big_net_data['accuracy'],
            'small_time': small_net_data['elapsed_time'],
            'big_time': big_net_data['elapsed_time']
        }
        all_data.append(data_entry)
    print(len(all_data))
    with open('data_{}.pickle'.format(task_num), 'wb') as f:
        pickle.dump(all_data, f)