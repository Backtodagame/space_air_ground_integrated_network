"""
Define HAP DQN model 


"""

import torch
import torch.nn as nn
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class QNetwork_HAP(nn.Module):
    def __init__(self, n_observation, n_action):
        super().__init__()
        self.linear_relu_stack = nn.Sequential (
            nn.Linear(n_observation, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_action)
        )
    def forward(self, x):
        return self.linear_relu_stack(x)


class ReplayMemory_HAP:
    def __init__(self, capacity, obs_dim):
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.buffer = []
        self.n_valid_next_buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done, n_valid_next):
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
            self.n_valid_next_buffer.append(int(n_valid_next))
        else:
            self.buffer[self.position] = (state, action, reward, next_state, done)
            self.n_valid_next_buffer[self.position] = int(n_valid_next)
            self.position = (self.position + 1) % self.capacity

    def __len__(self):
        return len(self.buffer)

    def sample(self, batch_size):
        idx = np.random.choice(len(self.buffer), batch_size, replace=False)
        states, actions, rewards, next_states, dones = zip(*[self.buffer[i] for i in idx])
        n_valids = [self.n_valid_next_buffer[i] for i in idx]
        return idx, np.stack(states), np.array(actions), np.array(rewards), np.stack(next_states), np.array(dones), np.array(n_valids)


def hap_reward(B_A_t, U_sum, keep_idx, v_A_t):

    if B_A_t < U_sum :
        return -20
    elif keep_idx !=1:
        return -40 
    else :
        return (1/10) * v_A_t + 1e-9*B_A_t

def hap_reward_2(B_A_T, U_sum, action_idx, v_A_t, feasible):
    if action_idx !=0:
        return -40
    elif B_A_T < U_sum:
        return -20
    else :
        return 0.1 * v_A_t + 1e-9 * B_A_T


def reorder_top_list_with_prev(prev_sat_id, top_list, topk=30):
    """
    Chuẩn hóa top_list sao cho prev_sat_id nằm ở vị trí đầu tiên.
    Nếu prev_sat_id không có trong top_list thì thêm nó vào đầu với vt=0, cfso=0.
    
    Returns:
        new_top_list:  with the pre_sat_id is always the first element in list. if the pre_sat_id is None, a tuple (None,0, 0.0, 0, 0.0, (0,0,0) will be append in the first element)
    """
    # Chuyển top_list sang dạng list[tuple] nếu chưa có
    # tuple format: (sat_name, elev, vt, slant, c_fso)
    if not isinstance(top_list, list):
        top_list = list(top_list)

    idx_prev = next((i for i, sat in enumerate(top_list) if sat[0] == prev_sat_id), None)
    print(f"\nidx_prev\n{idx_prev}\n")
    new_top_list = []

    if idx_prev is not None:
        # đưa prev lên đầu
        sat_prev = top_list[idx_prev]
        new_top_list.append(sat_prev)
        for i, sat in enumerate(top_list):
            if i != idx_prev:
                new_top_list.append(sat)
    else:
        # thêm prev vào đầu với giá trị 0
        new_top_list.append((prev_sat_id, 0, 0.0, 0, 0.0,(0,0,0)))
        new_top_list.extend(top_list)

    # cắt xuống topk
    return new_top_list[:topk]



# Fix it later 
def build_observation_hap( results_per_step, cfso_uav_list, prev_sat_id=None, topk=30):
    """
    Tạo observation vector gồm:
    - vt_vec (topk)
    - cfso_vec (topk)
    - cfso_uav_vec (UAV)
    Với prev_sat_id luôn ở vị trí 0 nếu có.
    Trả về thêm biến feasible (True nếu có ít nhất 1 vệ tinh đủ cfso).
    
    Args: 
        results_per_step = data[time step]    

    Returns:
        obs: observation of HAP
        top_list: list of satellite 
        feasible: list of satellite that provided cfso to hap > total cfso required by UAV
    """
    top_list = results_per_step.copy()
    # print(f"top list before reorder\n{top_list}")
    top_list = reorder_top_list_with_prev(prev_sat_id, top_list, topk=topk)
    # print(f"top list after reorder\n{top_list}")
    
    vt_vec = np.zeros(topk, dtype=float)
    cfso_vec = np.zeros(topk, dtype=float)
    
    for i, (sat_name, elev, vt, slant, c_fso, coords) in enumerate(top_list[:topk]):
        vt_vec[i] = vt / 150.0
        cfso_vec[i] = c_fso

    # Chuyển cfso_uav_list thành numpy array (trường hợp chỉ có 1 UAV)
    cfso_uav_vec = np.array(cfso_uav_list, dtype=float)
    
    # --- Kiểm tra feasibility ---
    total_uav_demand = np.sum(cfso_uav_vec)
    feasible = np.any(cfso_vec > total_uav_demand)

    obs = np.concatenate([vt_vec, cfso_vec, cfso_uav_vec])
    return obs, top_list, feasible



def select_action_topk(top_list, Q_nets, obs, prev_selected_sat=None, epsilon=0.1):
    """
    Chọn vệ tinh từ top_list dựa trên Q-value hoặc epsilon-greedy.
    - Action 0 luôn tương ứng với prev_selected_sat (nếu có).
    - Trả về: action_idx, selected_sat_name, keep_idx

    Returns:
        action_idx: a number which represents the index of the choosen satellite
        selected_sat_name: name of choosen satellite
        keep_idx : 1 if the name of the choosen satellite is not changed 
    """

    check = False
    if top_list[0] != (prev_selected_sat, 0, 0.0, 0, 0.0):
         check = True
    n_valid = len(top_list)
    if n_valid == 0:
        return None, None, 0

    if isinstance(obs, np.ndarray):
        obs = torch.tensor(obs, dtype=torch.float32)

    obs = obs.to(next(Q_nets.parameters()).device)

    if np.random.rand() < epsilon: # Random 
        # --- epsilon random ---
        if(prev_selected_sat is not None and check == True):            # có prev → cho phép random cả 0..n_valid-1
            action_idx = np.random.randint(n_valid)
        else:
            # không có prev → random từ 1..n_valid-1
            if n_valid > 1:
                action_idx = np.random.randint(1, n_valid)
            else:
                action_idx = 0  # fallback: chỉ có 1 vệ tinh
    else:
        # --- Greedy ---
        q_values = Q_nets(obs.unsqueeze(0)).squeeze(0)  # (N_actions,)
        if(prev_selected_sat is not None and check == True):
            q_values = q_values[:n_valid]
            action_idx = torch.argmax(q_values).item()
        else:
            q_values = q_values[1:n_valid]
            action_idx = torch.argmax(q_values).item() + 1

    # print(action_idx)
    selected_sat_name = top_list[action_idx][0]
    keep_idx = 1 if prev_selected_sat is not None and selected_sat_name == prev_selected_sat else 0
        # Keep_idx =1 means that we choose the old satellite
    return action_idx, selected_sat_name, keep_idx

