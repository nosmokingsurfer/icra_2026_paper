import mrob
import numpy as np
np.set_printoptions(precision=4,linewidth=180)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# import imageio.v2 as imageio
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

import os
import sys
sys.path.insert(0,'.')
import pickle
from tqdm import tqdm
from pathlib import Path
from datetime import datetime

LOG_GRADS = True

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.multiprocessing import Pool
from torch.utils.tensorboard import SummaryWriter

from ronin_dataset.ronin_dataset import RoninDataset
from experiments.utils_metrics import compute_rmse_and_yaw, compute_ate_rte
from spline_dataset.spline_dataloader import convert_to_se3

from ronin_resnet import get_model
from ronin_resnet import ResNet1D, BasicBlock1D, FCOutputModule
from model_temporal import TCNSeqNetwork
from utils_grad import *

def compute_delta_x(gt_poses, estimated_poses):
    gt_poses_se3 = [mrob.SE3(gt_poses[i]) for i in range(len(gt_poses))]
    estimated_poses_se3 = [mrob.SE3(estimated_poses[j]) for j in range(len(estimated_poses))]
    
    result_Ln = [(gt_poses_se3[k] * estimated_poses_se3[k].inv()).Ln() for k in range(len(gt_poses_se3))]
    return np.array(result_Ln)


def integrate_pred_vel(pred_vel, gt_poses, gt_pose0, dt=0.01):
    T = pred_vel.shape[0]
    poses = torch.zeros((T, 3), dtype=pred_vel.dtype, device=pred_vel.device)

    x, y = gt_pose0[0], gt_pose0[1]
    poses[0] = torch.stack([x, y, torch.zeros((),dtype=pred_vel.dtype,device=pred_vel.device)])

    for t in range(1, T):
        vx, vy = pred_vel[t - 1]
        x = x + vx * dt
        y = y + vy * dt

        poses[t] = torch.stack([x, y, torch.zeros((),dtype=pred_vel.dtype,device=pred_vel.device)])

    return poses


def populate_graph(pred_poses, gt_poses, anchor_stride = None):
    graph = mrob.FGraphDiff()

    W_odo = torch.eye(6) * 10.0
    W_gps = torch.eye(6) * 1.0

    node_ids = []
    T_nodes = []
    T = pred_poses.shape[0]
    
    for i in range(T):
        pose_i = pred_poses[i].detach().cpu().numpy().copy()
        pose_i[2] = 0.0
        T_i = mrob.SE3(convert_to_se3(pose_i))
        T_nodes.append(T_i)
        node_ids.append(graph.add_node_pose_3d(T_i))

    # Odometry factors from predicted world-frame displacements
    for i in range(len(node_ids) - 1):
        T_odo = T_nodes[i].inv() * T_nodes[i + 1]
        graph.add_factor_2poses_3d_diff(T_odo, node_ids[i], node_ids[i + 1], W_odo.numpy())

    # Absolute factors from GT poses(optionally sparase anchors)
    for i in range(len(node_ids)):
        is_anchor = (
            anchor_stride is None
            or i == 0
            or i == len(node_ids) - 1
            or (anchor_stride > 0 and i % anchor_stride == 0)
        )

        if not is_anchor:
            continue

        gt_i = gt_poses[i].detach().cpu().numpy().copy()
        gt_i[2] = 0.0

        T_gps = mrob.SE3(convert_to_se3(gt_i))
        graph.add_factor_1pose_3d_diff(T_gps, node_ids[i], W_gps.numpy())
    
    return graph


def print_2d_graph(graph, gt_poses):
    x = np.array(graph.get_estimated_state())
    
    fig = plt.figure()

    plt.plot(x[:,0,3],x[:,1,3], '-b', marker='o', label='estimated')
    plt.plot(gt_poses[:, :2][:, 0], gt_poses[:, :2][:, 1], label='GT', color='red')
    plt.title("2D Pose Graph")

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.axis('equal')
    plt.grid()
    # plt.show()
    return fig


def make_gif_from_figures(folder_path, output_path="graph_evolution.gif", num_epochs=100, duration=0.3):
    file_list = sorted(
        [f for f in os.listdir(folder_path) if f.startswith("poses_") and f.endswith(".png") ],
        key=lambda x: int(''.join(filter(str.isdigit, x)))
    )
    
    file_list = file_list[0:num_epochs]

    images = [imageio.imread(os.path.join(folder_path, fname)) for fname in file_list]
    imageio.mimsave(output_path, images, duration=duration)
    print(f"GIF saved to {output_path}")


def plot_integrated_vel(poses_1, poses_2):
    plt.figure()
    plt.plot(poses_1[:, 0].detach(), poses_1[:, 1].detach(), marker='o', label='integrated')
    plt.plot(poses_2[:, 0].detach(), poses_2[:, 1].detach(), marker='o', label='gt')
    plt.legend()
    plt.show()
    return

def process_one_graph(vel_pred, gt_pose_seq, dt, anchor_stride=None):
    S = vel_pred.shape[0]
    # Step 1: integrate  world-frame vel_pred[b] into poses
    pred_poses = integrate_pred_vel(vel_pred, gt_pose_seq, gt_pose_seq[0], dt=dt)  # [S, 3]

    # Step 2: build & solve graph
    graph = populate_graph(pred_poses, gt_pose_seq, anchor_stride=anchor_stride)  # FGraphDiff
    graph.build_jacobians()
    graph.solve(mrob.FGraphDiff_LM, maxIters=100, verbose= not True)
    # Rebuild at the solution so get_dx_dz is the implicit-function derivative
    # evaluated at x*, not at the last LM linearization.
    graph.build_jacobians()

    # dL_dz = graph.get_dx_dz() / dt  # [6S, 6S + (S-1)*S]

    # Step 3: compute delta_x = Log(T_gt*T_est^-1) on the planar problem.
    # GT yaw must be zeroed here too, otherwise the SE(3) log couples the large
    # yaw difference into the tranlational residual.
    gt_planar = gt_pose_seq.cpu().numpy().copy()
    gt_planar[:,2] = 0.0
    gt_poses_se3 = convert_to_se3(gt_planar)
    delta_x = compute_delta_x(gt_poses_se3, graph.get_estimated_state())  # [S, 6]
    delta_x_flat = delta_x.reshape(-1)  # [6S]

    # Step 4: dL/dz = (dx*/dz)^T dL/dx*. Odometry factors are added first, 
    # so their observations occupy the first (S-1)*6 columns.
    dL_dz = delta_x_flat @ graph.get_dx_dz()
    n_odo = S-1
    dz_odo = dL_dz[:n_odo*6].reshape(n_odo,6)

    # World-frame velocity: z_trans_i = v_i *dt, hence dL/dv_i = dL/dz_i*dt.
    # The last velocity has no odometry factor.

    grad = np.zeros((S,2), dtype=np.float64)
    grad[:n_odo] = dz_odo[:,3:5]*dt
    grad_final = torch.from_numpy(grad).float()


    # Step 5: computing chi2 and rmse errors
    chi2 = graph.chi2()
    rmse = compute_rmse_and_yaw(graph, gt_poses_se3, delta_x, plot=False)

    # Step6: FGO-debiased velocity target (teacher). Differentiating the solved
    # trajectory gives a velocity that is corrected by the sparse GT anchors. 
    # Training the model to match it improves open-loop inference.
    est_xy = np.array(graph.get_estimated_state())[:,:2,3]
    v_teacher = np.zeros((S,2),dtype=np.float64)
    v_teacher[:n_odo] = (est_xy[1:] - est_xy[:-1])/dt
    v_teacher[-1] = v_teacher[-2]
    teacher = torch.from_numpy(v_teacher).float()
    
    return grad_final, chi2, rmse, teacher


def plot_trajectories(est_pose_seq, gt_poses_seq, epoch, ate, rte, save_path):
    fig, ax = plt.subplots(figsize=(8, 8))
    N = len(est_pose_seq)
    t = np.linspace(0, 1, N - 1)

    est_x, est_y = est_pose_seq[:, 0, 3], est_pose_seq[:, 1, 3]
    pts = np.stack([est_x, est_y], axis=1).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc_est = LineCollection(segs, cmap='viridis', norm=plt.Normalize(0, 1), linewidth=5)
    lc_est.set_array(t)
    ax.add_collection(lc_est)

    gt_np = gt_poses_seq[:, :2].detach().cpu().numpy()
    pts_gt = gt_np.reshape(-1, 1, 2)
    segs_gt = np.concatenate([pts_gt[:-1], pts_gt[1:]], axis=1)
    lc_gt = LineCollection(segs_gt, cmap='viridis', norm=plt.Normalize(0, 1), linewidth=2)
    lc_gt.set_array(t)
    ax.add_collection(lc_gt)

    ax.autoscale()
    ax.set_aspect('equal')
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    cmap = plt.get_cmap('viridis')
    ax.legend(handles=[
        Line2D([0], [0], color=cmap(0.5), linewidth=5, label='estimated'),
        Line2D([0], [0], color=cmap(0.5), linewidth=2, label='GT'),
    ])
    ax.grid()
    ax.set_title(f'Epoch: {epoch}\nATE: {ate:.3f}, RTE: {rte:.3f}')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close('all')


def run_validation(epoch, output_path, model, dataset, num_traj):
    model.eval()

    assert num_traj <= len(dataset)

    if not os.path.exists(output_path):
        os.makedirs(output_path,exist_ok=True)

    for i in range(num_traj):
        result = {}

        sample  = dataset.__getitem__(i)
        imu_seq = sample['imu_seq']
        vel_seq = sample['gt_vel_seq']
        gt_poses_seq = sample['gt_poses_seq']
        dt = dataset.step/dataset.sampling_rate

        # plt.plot(gt_poses_seq[:,0], gt_poses_seq[:,1])
        # plt.show()

        S, C, W = imu_seq.shape

        gyro_acc_imu = torch.zeros_like(imu_seq.reshape(-1, C, W))
        gyro_acc_imu[:,:3,:] = imu_seq.reshape(-1, C, W)[:,3:,:]
        gyro_acc_imu[:,3:,:] = imu_seq.reshape(-1, C, W)[:,:3,:]



        # make GT prediction at first epochs
        vel_pred = model(gyro_acc_imu).reshape(S, -1)


        pred_poses = integrate_pred_vel(vel_pred, gt_poses_seq, gt_poses_seq[0], dt=dt)  # [S, 3]
        graph = populate_graph(pred_poses, gt_poses_seq)
        # graph.solve(mrob.FGraphDiff_LM, maxIters=100)
        # print_2d_graph(graph,gt_poses_seq)
        est_pose_seq = np.array(graph.get_estimated_state())


        result.update({'open_loop_traj' : est_pose_seq, 'gt_traj' : gt_poses_seq.detach().cpu().numpy()})
        

        est_traj = est_pose_seq[:,:2,3]
        gt_traj = gt_poses_seq[:,:2].detach().cpu().numpy()
        ate, rte = compute_ate_rte(est_traj,gt_traj,int(60/dt))

        result['ate'] = ate
        result['rte'] = rte

        plot_trajectories(est_pose_seq, gt_poses_seq, epoch, ate, rte,
                          save_path=f'{output_path}idx_{i}_epoch_{epoch}.jpg')
        pickle.dump(result, open(f'{output_path}idx_{i}_epoch_{epoch}_traj.pkl','wb'))


def run_ronin_experiment(subseq_len = 3, n_epochs=300, anchor_stride=10, teacher_weight=0.0):
    '''
    Odometry model training pipeline on RONIN dataset
    if subseq_len == 1 - conventional window-based training mode
    if subseq_len > 1 - FGO loss training mode
    '''

    results = {}
    results['n_epochs'] = n_epochs
    results['n_actual_epochs'] = 0
    results['subseq_len'] = subseq_len

    output_path = f"./out/ronin_graphs_seq_{subseq_len}_epochs_{n_epochs}/"
    if not os.path.exists(output_path):
        os.makedirs(output_path, exist_ok=True)
        
    if LOG_GRADS:
        grad_output_path = f"./out/ronin_graphs_seq_{subseq_len}_epochs_{n_epochs}/grads"
        os.makedirs(grad_output_path, exist_ok=True)

    _input_channel, _output_channel = 6, 2
    _fc_config = {'fc_dim': 512, 'in_dim': 7, 'dropout': 0.5, 'trans_planes': 128}

    model = ResNet1D(_input_channel, _output_channel, BasicBlock1D, [2, 2, 2, 2],
                           base_plane=64, output_block=FCOutputModule, kernel_size=3, **_fc_config)
    # model.load_state_dict(torch.load("models/ronin_resnet/checkpoint_gsn_latest.pt",map_location='cpu')['model_state_dict'])
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode = 'min', factor=0.9, patience=5)

    criterion = nn.MSELoss()


    if os.path.exists(f'./out/ronin_cache/train_dataset_seq_{subseq_len}.pkl'):
        train_dataset = pickle.load(open(f'./out/ronin_cache/train_dataset_seq_{subseq_len}.pkl','rb'))
    else:
        train_dataset = RoninDataset(take_log_num=-1,step=20, window=200,subseq_len=subseq_len, mode='train',stride=1000)
        pickle.dump(train_dataset,open(f'./out/ronin_cache/train_dataset_seq_{subseq_len}.pkl','wb'))

    train_dataloader = DataLoader(train_dataset, batch_size=128, shuffle=True, collate_fn=train_dataset.get_collate_fn())
    print(len(train_dataset))


    if os.path.exists(f'./out/ronin_cache/val_dataset_seq_{subseq_len}.pkl'):
        val_dataset = pickle.load(open(f'./out/ronin_cache/val_dataset_seq_{subseq_len}.pkl','rb'))
    else:
        val_dataset = RoninDataset(take_log_num=-1, step=20, window=200, subseq_len=3000,stride=10000)
        pickle.dump(val_dataset,open(f'./out/ronin_cache/val_dataset_seq_{subseq_len}.pkl','wb'))
    val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    print(len(val_dataset))
    
    dt = train_dataset.step/train_dataset.sampling_rate
    rmse_errors = []
    chi2_errors = []
    learning_rates = []
    
    trajectories_to_save = 15
    results['num_val_traj'] = trajectories_to_save

    run_name = datetime.now().strftime('%Y%m%d_%H%M%S')
    writer = SummaryWriter(log_dir=output_path + f'tb_logs/{run_name}')

    grad_dict = dict()
    for epoch in range(n_epochs):

        # running validation every epoch
        run_validation(epoch, output_path, model, val_dataloader.dataset, trajectories_to_save)
            
        total_chi2, total_rmse = 0.0, 0.0
        model.train()
        global_step = epoch * len(train_dataloader)

        for sample in tqdm(train_dataloader, position=0, leave=True):
            # sample  = dataset.__getitem__(i)
            imu_seq = sample['imu']
            vel_seq = sample['gt_vel']
            gt_poses_seq = sample['gt_poses']
            
            # imu_seq: [B, S, 3, W]
            # vel_seq: [B, S, 2]
            B, S, C, W = imu_seq.shape

            assert S == subseq_len


            gyro_acc_imu = torch.zeros_like(imu_seq.reshape(-1, C, W))
            gyro_acc_imu[:,:3,:] = imu_seq.reshape(-1, C, W)[:,3:,:]
            gyro_acc_imu[:,3:,:] = imu_seq.reshape(-1, C, W)[:,:3,:]


            # running model inference for all slices at once
            vel_pred = model(gyro_acc_imu).reshape(B, S, -1)

            alpha = 0.1
            vel_simple = alpha*vel_seq + (1-alpha)*vel_pred
            
            optimizer.zero_grad()


            if subseq_len > 1:
                all_grads = [None for _ in range(B)]
                all_teachers = [None for _ in range(B)]


                total_chi2 = 0
                total_rmse = 0

                # for b in range(B):
                #     all_grads[b], chi2, rmse = process_one_graph(vel_pred[b].detach(), gt_poses_seq[b].detach(),dt)
                #     total_chi2 += chi2
                #     total_rmse += rmse

                with Pool(8) as p:
                    res = [p.apply_async(process_one_graph, args=(vel_simple[b].detach(), gt_poses_seq[b].detach(), dt, anchor_stride)) for b in range(B)]


                    for i, r in enumerate(res):
                        all_grads[i], chi2, rmse, teacher = r.get()
                        all_teachers[i] = teacher
                        total_chi2 += chi2
                        total_rmse += rmse

                grad_tensor = torch.stack(all_grads)  # [B, S, 2]

                if teacher_weight > 0:
                    pass
                else:
                    vel_simple.backward(gradient= - grad_tensor)

            else:
                loss = torch.linalg.norm(vel_simple - vel_seq)
                loss.backward()

                total_rmse += loss.detach().cpu().item()
                total_chi2 = np.nan

            global_step += 1
            if LOG_GRADS:
                grad_dict = update_grads_dict(grad_dict, model, grad_tensor, writer=writer, step=global_step)
                plot_norm_grads(model, epoch, grad_tensor, folder=grad_output_path, writer=writer, step=global_step)

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1e-5)
            optimizer.step()
        scheduler.step(total_rmse)

        if LOG_GRADS:
            plot_all_grads(model, writer=writer, step=epoch)

        chi2_errors.append(total_chi2 / len(train_dataloader))
        rmse_errors.append(total_rmse / len(train_dataloader))
        learning_rates.append(scheduler._last_lr[0])

        writer.add_scalar('train/chi2', chi2_errors[-1], epoch)
        writer.add_scalar('train/rmse', rmse_errors[-1], epoch)
        writer.add_scalar('train/lr',   learning_rates[-1], epoch)

        print(f"[Epoch {epoch}] Chi2: {chi2_errors[-1]:.4f}, RMSE: {rmse_errors[-1]:.4f}")
        print(f"Learning Rate : {scheduler._last_lr}")
        results['n_actual_epochs'] += 1

        results['chi2_errors'] = chi2_errors
        results['rmse_errors'] = rmse_errors
        results['learning_rate'] = learning_rates
        pickle.dump(results, open(output_path+'results.pkl','wb'))

        if epoch % 10 == 0:
            torch.save(model, output_path + f'model_epoch_{epoch}.cpt')
            
        if LOG_GRADS and writer is None:
            plot_grads_dict(grad_dict, folder=grad_output_path)

        plt.title('Errors: CHi2 and RMSE')
        plt.plot(chi2_errors,label='chi2')
        plt.plot(rmse_errors,label='rmse')
        plt.xlabel('epoch')
        plt.grid()
        plt.legend()
        plt.savefig(f'{output_path}/errors.png')
        plt.close('all')

        plt.figure()
        plt.plot(learning_rates,label='learning rate')
        plt.grid()
        plt.xlabel('epoch')
        plt.legend()
        plt.savefig(f'{output_path}/learning_rate.png')
        plt.close('all')

    writer.close()

if __name__ == "__main__":

    # for s in range(1,5,1):
    #     run_spline_experiment(s, 50)
    # run_ronin_experiment(1, 300)
    # run_ronin_experiment(20, 200)
    # run_ronin_experiment(3, 100)
    # run_ronin_experiment(4, 100)
    # run_ronin_experiment(5, 100)
    run_ronin_experiment(71, 300,)