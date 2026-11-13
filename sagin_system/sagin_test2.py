import torch
import torch.nn as nn
from tqdm import trange 
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches
import numpy as np
import os

import model.HAP as hap
import model.UAV as uav
import network_models.cloud_model as cloud_model
import network_models.user_model as user_model
from satellite import satellite_model as satellite_model
from network_models.Parameters import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- HYPERPARAMETERS ---
action_size = 5
STEP = 20 
n_steps_test = 450
n_episodes = 2001 
episode_to_load = 2000 # Tập (episode) bạn muốn load để test

def evaluate_trained_policy(
    device=device, 
    save_dir="/kaggle/input/models/trisleevawnminh/uav/pytorch/default/1", # Thư mục chứa file .pth
    save_dir_hap="/kaggle/input/models/trisleevawnminh/hap/pytorch/default/1",
    episode_to_load=episode_to_load,
    n_steps_test=n_steps_test
):
    print("🚀 Đang khởi tạo môi trường và nạp mô hình AI...")
    
    total_cells = (map_maximum_xy_axis // map_cell_size) ** 2
    
    # 1. KHỞI TẠO VỎ MÔ HÌNH
    Q_nets_UAV = [uav.QNetwork_UAV(2*3+total_cells*2, action_size).to(device) for i in range(n_uavs)]
    Q_nets_HAP = hap.QNetwork_HAP(63, 30).to(device)

    # 2. NẠP TRỌNG SỐ (WEIGHTS) VÀ BẬT CHẾ ĐỘ ĐÁNH GIÁ (EVAL)
    for i in range(n_uavs):
        path_uav = f"{save_dir}/uav{i}_q_net_ep{episode_to_load}.pth"
        Q_nets_UAV[i].load_state_dict(torch.load(path_uav, map_location=device))
        Q_nets_UAV[i].eval()
        
    path_hap = f"{save_dir_hap}/hap_q_net_ep{episode_to_load}.pth"
    Q_nets_HAP.load_state_dict(torch.load(path_hap, map_location=device))
    Q_nets_HAP.eval()

    # 3. TẢI DỮ LIỆU MÔI TRƯỜNG VÀ VỆ TINH
    # Đảm bảo đường dẫn file satellite.npy là chính xác
    data = satellite_model.load_data("/kaggle/input/datasets/trisleevawnminh/satellite-npy/satellite.npy")
    sat_per_test = satellite_model.get_random_300(data=data, n_steps=n_steps_test+1)

    hap_pos = torch.tensor([map_maximum_xy_axis/2, map_maximum_xy_axis/2, hap_z], dtype=torch.float32, device=device)
    cloud_map = cloud_model.torch_get_full_cloud()
    if (n_steps_test >= 480):
        cloud_map = torch.cat()
    
    user_pos = user_model.simulate_user_mobility(n_users, n_steps_test)
    
    # Khởi tạo vị trí UAV
    uav_pos = torch.randint(0, map_maximum_xy_axis, (n_uavs, 3), dtype=torch.float32, device=device)
    uav_pos[:, 2] = uav_z

    # Khởi tạo các biến log
    uav_rewards_log, RUAV_log, CFSO_log, uav_traj, alpha_log = [], [], [], [], []
    
    # Các biến trạng thái ban đầu
    alpha, beta = None, None
    C_FSO_UAV_before = torch.zeros(n_uavs, dtype=torch.float32, device=device)
    prev_satellite_id = None

    print(f"Bắt đầu chạy mô phỏng ({n_steps_test} steps)...")
    region_t, cell_clwc_t = cloud_model.get_cloudmap_t(0,cloud_map)

    _,alpha, beta, _,C_FSO_UAV_before = user_model.user_association_and_calculate_reward(
        uav_pos, user_pos[:,0,:], region_t, hap_pos,device
    )
    # KHOÁ TÍNH ĐẠO HÀM TOÀN BỘ ĐỂ CHẠY NHANH HƠN VÀ TRÁNH TRÀN RAM
    with torch.no_grad():
        for t in trange(n_steps_test):
            region_t, cell_clwc_t = cloud_model.get_cloudmap_t(t, cloud_map)
            user_pos_t = user_pos[:, t, :]

            # ==========================================
            # A. HAP CHỌN VỆ TINH (GREEDY POLICY)
            # ==========================================
            obs_hap, top_list, feasible = hap.build_observation_hap(
                sat_per_test[t], C_FSO_UAV_before / (1.4e10), prev_satellite_id)
            
            obs_hap_tensor = torch.tensor(obs_hap, dtype=torch.float32, device=device)
            
            # Cực kỳ quan trọng: epsilon = 0 để AI không chọn bừa (random) lúc test
            action_idx, current_satellite_id, _ = hap.select_action_topk(
                top_list=top_list, Q_nets=Q_nets_HAP, obs=obs_hap_tensor, epsilon=0.0)

            # ==========================================
            # B. UAV CHỌN HƯỚNG BAY (GREEDY POLICY)
            # ==========================================
            obs_uav = uav.build_observation_vector(uav_pos, user_pos_t, cell_clwc_t, alpha, beta)
            actions_uav = []
            # print(f"n_steps_test {t} obs_uav_len {obs_uav.shape} | uav_pos {uav_pos.shape}| user_pos_t {user_pos_t.shape} | cell_clwc {cell_clwc_t.shape} | alpha {alpha.shape} | beta {beta.shape} ")
            # print()
            for i in range(n_uavs):
                current_q = Q_nets_UAV[i](obs_uav[i])
                actions_uav.append(current_q.argmax().item())

            # Cập nhật vị trí UAV
            uav_pos = uav.move_uav(uav_pos, actions_uav)

            # ==========================================
            # C. TÍNH TOÁN HIỆU SUẤT MẠNG LƯỚI
            # ==========================================


            rewards, alpha, beta, RUAV, CFSO_UAV_after = user_model.user_association_and_calculate_reward(
                uav_pos, user_pos_t, region_t, hap_pos, device
            )

            # Lưu log
            uav_rewards_log.append(rewards)
            RUAV_log.append(RUAV)
            CFSO_log.append(CFSO_UAV_after)
            uav_traj.append(uav_pos.cpu().numpy().copy())
            
            if torch.is_tensor(alpha):
                alpha_log.append(alpha.cpu().numpy().copy())
            else:
                alpha_log.append(alpha)

            # Chuyển trạng thái cho bước tiếp theo
            C_FSO_UAV_before = CFSO_UAV_after
            prev_satellite_id = current_satellite_id

    return RUAV_log, CFSO_log, uav_traj, uav_rewards_log, cloud_map, hap_pos, user_pos, alpha_log


# =====================================================================
# CÁC HÀM VẼ BIỂU ĐỒ (Đã được làm sạch và ép kiểu Numpy an toàn)
# =====================================================================

def plot_evaluation_logs(RUAV_log, CFSO_log, uav_rewards):
    print("Đang vẽ biểu đồ Đánh giá (Evaluation Metrics)...")
    
    def to_numpy_array(log_data):
        clean_log = []
        for step_data in log_data:
            if torch.is_tensor(step_data):
                clean_log.append(step_data.cpu().numpy())
            elif isinstance(step_data, list) and torch.is_tensor(step_data[0]):
                clean_log.append([x.cpu().item() for x in step_data])
            else:
                clean_log.append(step_data)
        return np.array(clean_log, dtype=np.float32)

    reward_arr = to_numpy_array(uav_rewards)
    cfso_arr = to_numpy_array(CFSO_log)
    ruav_arr = to_numpy_array(RUAV_log)

    n_steps_test = reward_arr.shape[0]
    n_uavs = reward_arr.shape[1]
    steps = np.arange(n_steps_test)

    fig, axs = plt.subplots(3, 1, figsize=(12, 12), dpi=100)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c'] 

    for i in range(n_uavs):
        axs[0].plot(steps, reward_arr[:, i], label=f'UAV {i+1}', color=colors[i%len(colors)], linewidth=2)
    axs[0].set_title('UAV Rewards During Testing', fontsize=14, fontweight='bold')
    axs[0].set_ylabel('Reward')
    axs[0].grid(True, linestyle='--', alpha=0.7)
    axs[0].legend(loc='upper right')

    for i in range(n_uavs):
        axs[1].plot(steps, cfso_arr[:, i], label=f'UAV {i+1}', color=colors[i%len(colors)], linewidth=2)
    axs[1].set_title('FSO Link Capacity (HAP to UAV)', fontsize=14, fontweight='bold')
    axs[1].set_ylabel('CFSO (bps/Hz)')
    axs[1].grid(True, linestyle='--', alpha=0.7)
    axs[1].legend(loc='upper right')

    for i in range(n_uavs):
        axs[2].plot(steps, ruav_arr[:, i], label=f'UAV {i+1}', color=colors[i%len(colors)], linewidth=2)
    axs[2].set_title('Access Link Data Rate (UAV to Users)', fontsize=14, fontweight='bold')
    axs[2].set_xlabel('Time Step (s)', fontsize=12)
    axs[2].set_ylabel('RUAV (bps/Hz)')
    axs[2].grid(True, linestyle='--', alpha=0.7)
    axs[2].legend(loc='upper right')

    plt.tight_layout()
    os.makedirs('/kaggle/working/assets', exist_ok=True)
    plt.savefig('/kaggle/working/assets/evaluation_metrics.png', bbox_inches='tight')
    plt.show()

def plot_ruav_vs_cfso(RUAV_log, CFSO_log):
    print("Đang vẽ biểu đồ Đối chiếu RUAV và CFSO (The Bottleneck)...")
    
    def to_numpy_array(log_data):
        clean_log = []
        for step_data in log_data:
            if torch.is_tensor(step_data):
                clean_log.append(step_data.cpu().numpy())
            else:
                clean_log.append(step_data)
        return np.array(clean_log, dtype=np.float32)

    cfso_arr = to_numpy_array(CFSO_log)
    ruav_arr = to_numpy_array(RUAV_log)

    n_steps_test = cfso_arr.shape[0]
    n_uavs = cfso_arr.shape[1]
    steps = np.arange(n_steps_test)

    fig, axs = plt.subplots(n_uavs, 1, figsize=(12, 4*n_uavs), dpi=100, sharex=True)
    if n_uavs == 1: axs = [axs]

    for i in range(n_uavs):
        axs[i].plot(steps, cfso_arr[:, i], linestyle='--', linewidth=2.5, color='#d62728', label='CFSO (Backhaul Ceiling)')
        axs[i].plot(steps, ruav_arr[:, i], linestyle='-', linewidth=2, color='#1f77b4', label='RUAV (Served Users)')
        axs[i].fill_between(steps, ruav_arr[:, i], cfso_arr[:, i], color='gray', alpha=0.15, label='Wasted Capacity')

        axs[i].set_title(f'UAV {i+1}: CFSO vs RUAV', fontsize=14, fontweight='bold')
        axs[i].set_ylabel('Data Rate (bps/Hz)')
        axs[i].grid(True, linestyle=':', alpha=0.7)
        axs[i].legend(loc='upper right')

    axs[-1].set_xlabel('Time Step (s)', fontsize=12)
    plt.tight_layout()
    plt.savefig('/kaggle/working/assets/ruav_vs_cfso.png', bbox_inches='tight')
    plt.show()

# =====================================================================
# THỰC THI (MAIN)
# =====================================================================
if __name__ == "__main__":
    import os
    save_dir = '/kaggle/working/assets'
    os.makedirs(save_dir, exist_ok=True)
    
    # Gọi hàm Test
    RUAV_log, CFSO_log, uav_traj, uav_rewards, cloud_map_tensor, hap_pos_tensor, user_pos_tensor, alpha_log = evaluate_trained_policy()
    
    cloud_map = cloud_map_tensor.cpu().numpy()
    hap_pos = hap_pos_tensor.cpu().numpy()
    user_pos = user_pos_tensor.cpu().numpy()
    
    # -----------------------------------------------------------------
    # HÀM RENDER VIDEO CHUYỂN VÀO TRONG ĐỂ ĐỌC ĐƯỢC BIẾN CỤC BỘ
    # -----------------------------------------------------------------
    def draw_gif(t):
        uav_colors = ['blue', 'yellow', 'green']
        ax.clear()
        ax.set_xlim(0, map_maximum_xy_axis)
        ax.set_ylim(0, map_maximum_xy_axis)
        ax.set_title(f"Time step {t}")
        
        # Di chuyển đám mây
        shift = min(int(4 * t), cloud_map.shape[3] - map_maximum_xy_axis)
        region = cloud_map[0, 0, :, shift:shift + map_maximum_xy_axis]
        
        ax.imshow(region, cmap=plt.get_cmap('Blues', 7), origin='lower',
                  extent=[0, map_maximum_xy_axis, 0, map_maximum_xy_axis],
                  alpha=0.5, vmin=0.5, vmax=7.5)

        ax.scatter(hap_pos[0], hap_pos[1], marker='s', color='red', label='HAP')
        
        current_uav_pos = uav_traj[t]
        for i, uav_p in enumerate(current_uav_pos):
            ax.scatter(uav_p[0], uav_p[1], marker='^', color=uav_colors[i], label=f"UAV {i+1}")
            circle = patches.Circle((uav_p[0], uav_p[1]), radius=uav_radius_coverage, fill=False, color=uav_colors[i], linestyle='--')
            ax.add_patch(circle)
            
        current_alpha = alpha_log[t]
        
        for n in range(n_users):
            x, y = user_pos[n, t, :2]
            served = -1
            for i in range(len(current_uav_pos)):
                if current_alpha[n, i]:
                    served = i
                    break
            user_color = uav_colors[served] if served != -1 else 'gray'
            ax.scatter(x, y, marker='o', color=user_color, edgecolors='k', s=20)

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='upper right')

    # Vẽ Video MP4
    print("Đang tạo Video mô phỏng (trained_uav_policy.mp4)...")
    fig, ax = plt.subplots(figsize=(8, 8))
    ani = animation.FuncAnimation(fig, draw_gif, frames=range(0, n_steps_test, 5))
    ani.save(f"{save_dir}/trained_uav_policy.mp4", writer='ffmpeg', fps=10)
    print("✅ Đã lưu Video thành công!")
    
    # Vẽ Biểu đồ tĩnh
    plot_evaluation_logs(RUAV_log, CFSO_log, uav_rewards)
    plot_ruav_vs_cfso(RUAV_log, CFSO_log)
    print("✅ Hoàn tất toàn bộ quy trình đánh giá!")