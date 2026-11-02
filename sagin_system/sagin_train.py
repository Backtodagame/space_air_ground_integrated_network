import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import trange 
import random 
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches
import pickle
import numpy as np
import os

import model.HAP as hap
import model.UAV as uav
import network_models.cloud_model as cloud_model
import network_models.user_model as user_model
from satellite  import satellite_model as satellite_model
from network_models.Parameters import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEBUG = True  # Đổi thành False khi bạn muốn chạy huấn luyện thật (2000 episodes)

# --- THIẾT LẬP THAM SỐ ĐỘNG ---
if DEBUG:
    n_episodes = 5         # Chỉ chạy 5 tập
    n_steps = 50           # Rút ngắn thời gian mô phỏng mỗi tập
    save_interval = 2      # In log và lưu model mỗi 2 tập
    window_smooth = 2      # Cửa sổ làm mượt biểu đồ nhỏ lại
else:
    n_episodes = 2001      # Huấn luyện toàn thời gian
    n_steps = 300
    save_interval = 500    # In log và lưu model mỗi 500 tập
    window_smooth = 50

action_size = 5
STEP  = 20 
batch_size = 64
gamma = 0.99 # discounted factor
epsilon_start = 1.0
epsilon_min = 0.05
n_steps_test=1000
exploration_time = 1/6 
epsilon_decay  = (epsilon_start - epsilon_min) / (exploration_time * n_episodes * n_steps)  
learning_rate = 1e-3

data = satellite_model.load_data(r"E:\NCKH\Mobility_Aware_SAGIN\Mobility-aware-for-SAGIN\Channel_Modeling\satellite\satellite.npy")
# data = satellite_model.load_data("/kaggle/input/datasets/trisleevawnminh/satellite-npy/satellite.npy")

def train(device=device):

    total_cells = (map_maximum_xy_axis // map_cell_size) **2
    Q_nets_UAV = [uav.QNetwork_UAV(2*3+total_cells*2,action_size).to(device) for i in range(n_uavs)]  
    target_Q_nets_UAV = [uav.QNetwork_UAV(2*3+total_cells*2,action_size).to(device) for i in range(n_uavs)]

    for i in range(n_uavs):
        target_Q_nets_UAV[i].load_state_dict(Q_nets_UAV[i].state_dict())
        for param in target_Q_nets_UAV[i].parameters():
            param.requires_grad = False

    optimizers_uav = [optim.Adam(Q_nets_UAV[i].parameters(), lr=learning_rate) for i in range(n_uavs)] 
    replay_buffers_uav = [uav.ReplayMemory(capacity=1_000_000, obs_dim=134) for _ in range(n_uavs)]
    hap_pos = torch.tensor([map_maximum_xy_axis/2, map_maximum_xy_axis/2,hap_z], dtype= torch.float32,device=device)
    
    Q_nets_HAP = hap.QNetwork_HAP(63,30).to(device)
    target_Q_nets_HAP = hap.QNetwork_HAP(63,30).to(device)
    target_Q_nets_HAP.load_state_dict(Q_nets_HAP.state_dict())

    optimizers_hap = optim.Adam(Q_nets_HAP.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizers_hap, step_size=200, gamma=0.9)  # 🔧 thêm scheduler
    replay_buffers_hap = hap.ReplayMemory_HAP(capacity=1_000_000, obs_dim=63)
    total_step = 0
    episode_return_uav = []
    episode_return_hap = []

    for episode in trange(n_episodes):
        cloud_map = cloud_model.torch_get_full_cloud() # tensor ([1600, 12800])
        user_pos = user_model.simulate_user_mobility(n_users,n_steps+1)
        
        uav_pos = torch.randint(0,map_maximum_xy_axis, (n_uavs, 3),dtype=torch.float32, device=device )
        uav_pos[:,2] = uav_z
        total_rewards_uav = torch.zeros(n_uavs)
        total_loss_uav    = torch.zeros(n_uavs)
        loss_counts_uav   = torch.zeros(n_uavs)

        alpha, beta = None, None
        sat_per_episode = satellite_model.get_random_300(
            data=data,
            n_steps=n_steps+1)

        prev_satellite_id = None

        region_t, cell_clwc_t = cloud_model.get_cloudmap_t(0,cloud_map)
        _, alpha, beta, _ ,C_FSO_UAV_before= user_model.user_association_and_calculate_reward(
            uav_pos, user_pos[:,0,:], region_t, hap_pos, device
        )
        total_rewards_hap = torch.zeros(1)
        handover_count = 0

        for t in range(n_steps):
            total_step +=1
            region_t, cell_clwc_t = cloud_model.get_cloudmap_t(t, cloud_map)
            user_pos_t = user_pos[:,t,:]
            epsilon = max(epsilon_min, epsilon_start - total_step * epsilon_decay)

            obs_hap, top_list, feasible = hap.build_observation_hap(
                sat_per_episode[0],C_FSO_UAV_before /(1.4e10), prev_satellite_id)
           
            obs_hap = torch.tensor(obs_hap, dtype=torch.float32, device=device)
           
            action_idx, current_satellite_id, _ = hap.select_action_topk(
                top_list=top_list, Q_nets=Q_nets_HAP, obs=obs_hap, epsilon=epsilon)

            if action_idx is None or action_idx < 0 or action_idx >=len(top_list):
                sat_name, elev, vt, slant, c_fso = None, 0, 0, 0, 0
            else:
                sat_name, elev, vt, slant, c_fso= top_list[action_idx]

            sat_info = {'sat_name': sat_name, 'elev': elev, 'vt': vt, 'slant': slant, 'c_fso': c_fso}
            U_sum = torch.sum(C_FSO_UAV_before)
            reward_hap = hap.hap_reward_2(sat_info['c_fso']*(1.4e10), U_sum, action_idx, sat_info['vt'], feasible)
            total_rewards_hap +=reward_hap

            obs_uav = uav.build_observation_vector(uav_pos, user_pos_t, cell_clwc_t, alpha, beta)            
            actions_uav = []

            with torch.no_grad():
                for i in range(n_uavs):
                    if random.random() < epsilon :
                        actions_uav.append(random.randint(0, action_size -1)) 
                    else :
                        with torch.no_grad():
                            current_q = Q_nets_UAV[i](obs_uav[i])
                            actions_uav.append(current_q.argmax().item())

            uav_pos = uav.move_uav(uav_pos, actions_uav)

            next_region_t, next_cell_clwc_t = cloud_model.get_cloudmap_t(t+1, cloud_map)
            next_user_pos_t = user_pos[:,t+1,:]

            rewards_uav, alpha, beta, _, C_FSO_UAV_after = user_model.user_association_and_calculate_reward(
                uav_pos, next_user_pos_t, next_region_t, hap_pos,device
                )
            total_rewards_uav += torch.tensor(rewards_uav)


            # next step
            next_obs_hap, top_list_next, _ = hap.build_observation_hap(sat_per_episode[t+1], C_FSO_UAV_after/(1.4e10), current_satellite_id)
            next_obs_hap = torch.tensor(next_obs_hap, dtype=torch.float32, device=device)
            next_obs_uav = uav.build_observation_vector(
                uav_pos, next_user_pos_t,next_cell_clwc_t, alpha,beta
                ) 

            n_valid_next = len(top_list_next)
            done = 1 if t == n_steps -1 else 0

            replay_buffers_hap.push(
                obs_hap.cpu().numpy(), 
                action_idx, 
                reward_hap, 
                next_obs_hap.cpu().numpy(),
                done, 
                n_valid_next
            )
            for i in range(n_uavs):
                replay_buffers_uav[i].push(obs_uav[i], actions_uav[i], rewards_uav[i], next_obs_uav[i], done)

            # handover count
            if prev_satellite_id is not None and current_satellite_id is not None and prev_satellite_id != current_satellite_id :
                handover_count += 1

            C_FSO_UAV_before = C_FSO_UAV_after
            prev_satellite_id = current_satellite_id

            # train UAV
            tau = 0.005
            for i in range(n_uavs):
                if (len(replay_buffers_uav[i]) >= batch_size ):
                    states, actions_batch, rewards_batch, next_states, dones_batch = replay_buffers_uav[i].sample(64)

                    with torch.no_grad():
                        max_next_q = target_Q_nets_UAV[i](next_states).max(1).values
                        target_q = rewards_batch +  (1-dones_batch) * gamma * max_next_q

                    
                    current_q = Q_nets_UAV[i](states).gather(1,actions_batch).squeeze()
                    loss = nn.SmoothL1Loss()(current_q, target_q)
                    optimizers_uav[i].zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_value_(Q_nets_UAV[i].parameters(), clip_value=1.0)
                    optimizers_uav[i].step()      

                    target_state_dict = target_Q_nets_UAV[i].state_dict()
                    policy_state_dict = Q_nets_UAV[i].state_dict()

                    for key in policy_state_dict:
                        target_state_dict[key] = tau * policy_state_dict[key] + (1-tau) * target_state_dict[key]
                    target_Q_nets_UAV[i].load_state_dict(target_state_dict)

            # Train HAP
            batch_size_hap = 128
            if len(replay_buffers_hap) >= batch_size_hap:
                idxs, states_np, actions_np, rewards_np, next_states_np ,dones_np, n_valids_np = replay_buffers_hap.sample(batch_size_hap)
                states = torch.tensor(states_np, dtype= torch.float32, device=device)
                actions = torch.tensor(actions_np, dtype= torch.long, device=device)
                rewards = torch.tensor(rewards_np, dtype = torch.float32, device=device)
                next_states = torch.tensor(next_states_np, dtype=torch.float32, device=device)
                dones  = torch.tensor(dones_np, dtype=torch.float32, device=device)
                n_valids = torch.tensor(n_valids_np, dtype = torch.long, device=device)

                q_values = Q_nets_HAP(states).gather(1, actions.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    q_next_all = target_Q_nets_HAP(next_states)
                    neg_inf = -1e9 
                    actions_space = q_next_all.shape[1]

                    idxs_range = torch.arange(actions_space, device=device).unsqueeze(0).expand(len(n_valids), -1)
                    valid_mask = idxs_range < n_valids.unsqueeze(1)
                    q_next_all[~valid_mask] = neg_inf

                    max_next_q = q_next_all.max(dim=1).values
                    target_q  = rewards + gamma * (1 - dones) * max_next_q

                loss = nn.SmoothL1Loss()(q_values, target_q)
                optimizers_hap.zero_grad()
                loss.backward()
                optimizers_hap.step()

            for target_param, param in zip(target_Q_nets_HAP.parameters(), Q_nets_HAP.parameters()):
                target_param.data.copy_(tau * param.data + (1.0-tau) * target_param.data)
                
        episode_return_uav.append(total_rewards_uav.clone().cpu().numpy())
        episode_return_hap.append(total_rewards_hap.clone().cpu().numpy())
        scheduler.step()

        if (episode+1) % save_interval ==0:
            avg_reward_uav = torch.mean(total_rewards_uav).item()
            avg_loss_uav = torch.mean(total_loss_uav/ loss_counts_uav +1e-9).item()
            avg_reward_hap = torch.mean(total_rewards_hap).item()
            
            print(
                f"Episode: {episode+1}/{n_episodes} | "
                f"Epsilon: {epsilon:.3f}\n"  
                f"UAV |"
                f"Total Reward: {total_rewards_uav} |"    
                f"Avg Reward: {avg_reward_uav:.2f} | "
                f"Avg Loss: {avg_loss_uav:.4f}\n"
                f"HAP |"
                f"Total Reward: {total_rewards_hap} |"    
                f"Avg Reward: {avg_reward_hap:.2f}\n"
                )

            #SAVING MODELS
            save_dir = '/kaggle/working/save_models'
            os.makedirs(save_dir, exist_ok= True)

            for i in range(n_uavs):
                torch.save(Q_nets_UAV[i].state_dict(), os.path.join(save_dir,f"uav{i}_q_net_ep{episode+1}.pth"))
                torch.save(target_Q_nets_UAV[i].state_dict(), os.path.join(save_dir, f"uav{i}_target_q_net_ep{episode+1}.pth"))
                torch.save(optimizers_uav[i].state_dict(), os.path.join(save_dir,f"uav{i}_optimizer_ep{episode+1}.pth"))
            print(f"UAV models are saved successfully")
            
            torch.save(Q_nets_HAP.state_dict(), os.path.join(save_dir, f"hap_q_net_ep{episode+1}.pth"))
            torch.save(target_Q_nets_HAP.state_dict(), os.path.join(save_dir, f"hap_target_q_net_ep{episode+1}.pth"))
            torch.save(optimizers_hap.state_dict(),os.path.join(save_dir, f"hap_optimizer_ep{episode+1}.pth") )
            print(f"HAP model is saved successfully")

            for i, buf in enumerate(replay_buffers_uav):
                with open(os.path.join(save_dir, f"uav{i}_replaybuffer_ep{episode+1}.pkl"), 'wb') as f:
                    pickle.dump(buf,f)

            with open(os.path.join(save_dir, f"hap_replaybuffer_ep{episode+1}.pkl"), 'wb') as f:
                pickle.dump(replay_buffers_hap, f)
            
            print(f"✅ Saved models, optimizers, rewards, and buffers at episode {episode+1}")

    print(f"✅ Train successfully")
    return episode_return_hap, episode_return_uav


def plot_training_rewards(episode_return, window_size=50, agent_type='uav'):
    print(f"Đang vẽ biểu đồ quá trình huấn luyện (Training Rewards) cho {agent_type.upper()}...")
    returns_arr = []
    
    # Ép kiểu dữ liệu về numpy array
    for r in episode_return:
        if torch.is_tensor(r):
            returns_arr.append(r.cpu().numpy())
        else:
            returns_arr.append(r)
            
    returns_arr = np.array(returns_arr, dtype=np.float32)
    n_episodes = returns_arr.shape[0]
    
    # 2. Khởi tạo đồ thị
    plt.figure(figsize=(10, 6), dpi=120)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    # 3. Phân luồng xử lý theo loại tác tử (UAV hay HAP)
    if agent_type.lower() == 'uav':
        n_agents = returns_arr.shape[1]
        title_str = 'UAVs Training Learning Curve (Episode Rewards)'
        labels = [f'UAV {i+1}' for i in range(n_agents)]
    else:  # 'hap'
        # Đảm bảo mảng HAP có dạng 2D (n_episodes, 1) để tương thích vòng lặp
        if len(returns_arr.shape) == 1:
            returns_arr = returns_arr.reshape(-1, 1)
        n_agents = 1
        title_str = 'HAP Training Learning Curve (Episode Rewards)'
        labels = ['HAP']

    # 4. Vẽ đường phần thưởng
    for i in range(n_agents):
        agent_rewards = returns_arr[:, i]
        
        # Áp dụng Moving Average để làm mượt
        if n_episodes >= window_size:
            weights = np.ones(window_size) / window_size
            smoothed_rewards = np.convolve(agent_rewards, weights, mode='valid')
            
            # Vẽ đường dữ liệu gốc (mờ)
            plt.plot(agent_rewards, color=colors[i % len(colors)], alpha=0.25)
            # Vẽ đường làm mượt (đậm)
            plt.plot(range(window_size - 1, n_episodes), smoothed_rewards, 
                     label=f'{labels[i]} (Avg {window_size})', 
                     color=colors[i % len(colors)], linewidth=2)
        else:
            plt.plot(agent_rewards, label=f'{labels[i]}', color=colors[i % len(colors)], linewidth=2)

    # 5. Trang trí biểu đồ
    plt.title(title_str, fontsize=15, fontweight='bold')
    plt.xlabel('Training Episode', fontsize=13)
    plt.ylabel('Average Reward', fontsize=13)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower right', fontsize=11)
    plt.tight_layout()
    
    # 6. Lưu và hiển thị
    save_dir = '/kaggle/working/assets'
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f'{save_dir}/training_learning_curve_{agent_type.lower()}.png', bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # Chạy vòng lặp huấn luyện
    episode_return_hap, episode_return_uav = train()
    
    # Vẽ biểu đồ cho UAV
    plot_training_rewards(episode_return_uav, window_size=window_smooth, agent_type='uav')
    
    # Vẽ biểu đồ cho HAP
    plot_training_rewards(episode_return_hap, window_size=window_smooth, agent_type='hap')
    