"""
Define UAV DQN model 
"""

import torch
import torch.nn as nn
import numpy as np
from network_models import user_model as user_model
from network_models.Parameters import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class QNetwork_UAV(nn.Module):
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


class ReplayMemory:
    def __init__(self, capacity, obs_dim):
        self.capacity = capacity
        self.obs_buf = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs_buf = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.acts_buf = np.zeros((capacity,), dtype=np.int64)
        self.rews_buf = np.zeros((capacity,), dtype=np.float32)
        self.done_buf = np.zeros((capacity,), dtype=np.float32)
        self.ptr, self.size = 0, 0

    def push(self, obs, act, rew, next_obs, done):
        self.obs_buf[self.ptr] = obs.cpu().numpy()
        self.next_obs_buf[self.ptr] = next_obs.cpu().numpy()
        self.acts_buf[self.ptr] = act
        self.rews_buf[self.ptr] = rew
        self.done_buf[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idxs = np.random.choice(self.size, batch_size, replace=False)
        return (
            torch.tensor(self.obs_buf[idxs]).to(device),
            torch.tensor(self.acts_buf[idxs]).unsqueeze(1).to(device),
            torch.tensor(self.rews_buf[idxs]).to(device),
            torch.tensor(self.next_obs_buf[idxs]).to(device),
            torch.tensor(self.done_buf[idxs]).to(device),
        )

    def __len__(self):
        return self.size


# class ReplayMemory:
#     def __init__(self, capacity, obs_dim):
#         self.capacity       = capacity
#         self.obs_buf        = torch.zeros((capacity, obs_dim), dtype=torch.float32)
#         self.next_obs_buf   = torch.zeros((capacity, obs_dim), dtype=np.float32)
#         self.acts_buf       = torch.zeros((capacity,), dtype=torch.int64)
#         self.rews_buf       = torch.zeros((capacity,), dtype=torch.float32)
#         self.done_buf       = torch.zeros((capacity,), dtype=torch.float32)
#         self.ptr, self.size = 0, 0    

#     def push(self, obs, act, rew, next_obs, done):
#         self.obs_buf[self.ptr]      = obs
#         self.next_obs_buf[self.ptr] = next_obs
#         self.acts_buf[self.ptr]     = act
#         self.rews_buf[self.ptr]     = rew
#         self.ptr                    = (self.ptr + 1) % self.capacity
#         self.size                   = min(self.size +1, self.capacity)

#     def sample(self, batch_size):
#         idxs = torch.randperm(self.size, device=device)[:batch_size]

#         return (
#             self.obs_buf[idxs]
#         )



def build_observation_vector(uav_pos, user_pos_t, cell_clwc_t, alpha, beta, device="cuda"):
    """
    Build the observation input vector (a.k.a Observation Space)

    Args: 
        uav_pos  (( num_uav, 3)) : Position of each UAV in 3 dimensions torch
        user_pos_t : Position of users in a specific time step
        cell_clwc_t (( n_cells, n_cells)): cell clwc value
        alpha    (( num_users, num_uav))
        beta     (num_uav) 
    Returns:
        Observation space vector with shape torch.Tensor ((3,130))
    """

    obs_list = []
    normalized_uav_xy = uav_pos[:,:2] / map_maximum_xy_axis
    
    for i in range(n_uavs):
        served_mask = (alpha[:, i] ==1 ) | (beta ==1)   # | is OR operator        
        served_users_xy = user_pos_t[served_mask]
        user_heatmap = user_model.build_user_heatmap(served_users_xy) 
        other_uav_pos = torch.cat([normalized_uav_xy[:i], normalized_uav_xy[i+1:]])
        obs_vector  = torch.concatenate([normalized_uav_xy[i],other_uav_pos.flatten(), user_heatmap.flatten(), cell_clwc_t.flatten()])
        obs_list.append(obs_vector)
    obs_batch = torch.stack(obs_list, axis=0)

    return obs_batch


def move_uav(uav_pos, actions):
    """
    Action Space:
        Discrere space: the numver of possible action is finite (5)
    
    Args:
        uav_pos : uav position in tensor [(n_uavs , 2)]
        action  (int): specific number representing for action 
    
    Returns:
        uav_pos after performing action    
    """
    moved = uav_pos.clone()
    for i,a in enumerate (actions):
        if a==0: moved[i][0] += STEP  # moving 1 step East 
        elif a == 1: moved[i][0] -= STEP # West
        elif a == 2: moved[i][1] += STEP # North
        elif a == 3: moved[i][1] -= STEP  # South
        else :
            pass
        moved[i][0] = torch.clip(moved[i][0],0, map_maximum_xy_axis - 1)
        moved[i][1] = torch.clip(moved[i][1],0, map_maximum_xy_axis - 1)
    return moved