import os
import json
import torch
import shutil
import numpy as np
from joblib import dump, load
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from scipy.ndimage.filters import gaussian_filter
from pyod.models.ecod import ECOD
from pyod.models.gmm import GMM

from GMM_TRAIN import simplify_vw_nd


if __name__ == '__main__': 

    INSTRUMENT = 'BENJOLIN'
    timestamp = 'balint'
    TRAJECTORY_DOWNSAMPLING = 21

    # LOAD FLOW MODEL
    device = torch.device('cpu')
    if INSTRUMENT == 'BENJOLIN':
        output = './flow_models'
        model_name = 'vae_flow_mel_mse_0_gated_cnn_planar_flow_post_maf_3'
    elif INSTRUMENT == 'GRANULAR':
        output = './flow_models_granular/new'
        model_name = 'vae_flow_mel_mse_0_gated_cnn_planar_flow_post_maf_3'
    elif INSTRUMENT == 'DX71':
        output = './flow_models_DX71'
        model_name = 'vae_flow_mel_mse_0_gated_cnn_planar_flow_post_maf_3'
    logdir = f'{output}/{model_name}'
    model = torch.load(output + '/' + model_name + '.model', weights_only=False, map_location=device)
    model = model.to(device)
    model.eval()

    # LOAD FLOW LATENTS
    full_latents = np.load(f'{logdir}/unscaled_latents.npy')
    full_latents = full_latents[~(full_latents > 2000).any(axis=1)]
    full_latents = full_latents[~(full_latents < -2000).any(axis=1)]
    MAX_LATENTS_DIM = full_latents.max(axis=0)
    MIN_LATENTS_DIM = full_latents.min(axis=0)
    scaler_FLOW = StandardScaler()
    X = scaler_FLOW.fit_transform(full_latents)
    pca_FLOW  = PCA(n_components=2)
    X_PCA = pca_FLOW.fit_transform(X)
    plot_scaler_FLOW  = StandardScaler()
    X_PCA_FLOW = plot_scaler_FLOW.fit_transform(X_PCA)

    full_latents2 = np.load(f'{logdir}/latents.npy')
    full_latents2 = full_latents2[~(full_latents2 > 3).any(axis=1)]
    full_latents2 = full_latents2[~(full_latents2 < -3).any(axis=1)]
    X_PCA = pca_FLOW.fit_transform(full_latents2)
    plot_scaler_FLOW  = StandardScaler()
    X_PCA_FLOW = plot_scaler_FLOW.fit_transform(X_PCA)
    MAX_LATENTS_DIM_PCA = X_PCA_FLOW.max(axis=0)
    MIN_LATENTS_DIM_PCA = X_PCA_FLOW.min(axis=0)
    # fig, ax = plt.subplots(1, figsize=(6, 6))
    # heatmap, xedges, yedges = np.histogram2d(X_PCA_FLOW[:,0], X_PCA_FLOW[:,1], bins=250)
    # heatmap = gaussian_filter(heatmap, sigma=4)
    # extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
    # ax.cla()
    # ax.imshow(heatmap.T, extent=extent, origin='lower', cmap='magma', alpha=1)
    # # ax.scatter(X_PCA_FLOW[:,0], X_PCA_FLOW[:,1], s=0.5, c='white', alpha=0.1)
    # ax.set_xticks([])
    # ax.set_yticks([])
    # ax.set_aspect('equal')
    # ax.axis('off')
    # ax.margins(0)
    # plt.show()

    # fig, ax = plt.subplots(1, figsize=(6, 6))
    # ax.scatter(X_PCA_FLOW[:,0], X_PCA_FLOW[:,1], s=1, c='black', alpha=0.1)
    # plt.show()


    dir_path = './GMM_models/perf_recordings/TSACC-studies'
    TSACC_perf = f'{dir_path}/{timestamp}/{INSTRUMENT}'

    from os import listdir
    from os.path import isfile, join
    path = f'{TSACC_perf}/perf-figures'
    imgnames = [f.split('.')[0].split('-') for f in listdir(path) if isfile(join(path, f))]
    imgnames = [[int(ll[0]), ll[1]] for ll in imgnames]
    # imgnames.sort()
    imgnames = sorted(imgnames, key=lambda x: x[0])

    # PLOT 2D TRAJECTORY OVER TIMBRE SPACE
    fig, ax = plt.subplots(1, figsize=(6, 6))
    heatmap, xedges, yedges = np.histogram2d(X_PCA_FLOW[:,0], X_PCA_FLOW[:,1], bins=250)
    heatmap = gaussian_filter(heatmap, sigma=4)
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
    ax.cla()
    ax.imshow(heatmap.T, extent=extent, origin='lower', cmap='magma', alpha=1)
    ax.scatter(X_PCA_FLOW[:,0], X_PCA_FLOW[:,1], s=0.5, c='white', alpha=0.1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')
    ax.axis('off')
    ax.margins(0)

    count = 0
    idx = 0
    isAgent = False
    if os.path.exists(f'{TSACC_perf}/params.npy'):
        gestures = np.load(f'{TSACC_perf}/params.npy', allow_pickle=True)
        for nn, gesture in enumerate(gestures):
            if imgnames[idx][1] == 'traj':
                idx += 1
                isAgent = False
                print(f'{idx}: traj')
            else:
                num_agent_gestures = 0
                for ff in range(idx, len(imgnames)):
                    if imgnames[ff][1] == 'agent':
                        num_agent_gestures += 1
                    else:
                        break
                isAgent = True
                print(f'{idx}: num_agents: {num_agent_gestures}')
                idx += num_agent_gestures
            
            # PARAMS TO LATENT TIMBRE
            timbre_latents = []
            for synth_parameters in gesture:
                synth_parameters = np.clip(synth_parameters[:-2], 0.001, 0.999).tolist()
                pp = torch.from_numpy(np.array(synth_parameters)).float().view(1,-1).to(device)
                new_current_latents = model.regression_model.flow.inverse(pp)[0].detach().numpy()
                new_current_latents[np.isnan(new_current_latents)] = 0
                new_current_latents = np.clip(new_current_latents, MIN_LATENTS_DIM, MAX_LATENTS_DIM)[0]
                timbre_latents.append(new_current_latents.tolist())
            gesture = np.array(gesture) # PARAMETER GESTURE
            print(gesture.shape)

            if gesture.shape[0] > 5:
                count += 1
                durations = gesture[:,9] # DURATIONS
                gesture_unnorm = np.array(np.array(timbre_latents)).astype(float) # TIMBRE GESTURE
                gesture = (gesture_unnorm - full_latents.mean(axis=0)) / full_latents.std(axis=0) # NORMALIZE WITH RESPECT TO FULL LATENT SPACE
                try:
                    if not isAgent:

                        simplified_8d_data, simplified_times = simplify_vw_nd(gesture, np.cumsum(durations), target_count=TRAJECTORY_DOWNSAMPLING)
                        timbre_diff = np.diff(simplified_8d_data, axis=0) # DIFFERENCE TIMBRE GESTURE
                        simplified_times = simplified_times / simplified_times[-1] # NORMALIZE TIMES [0-1]
                        times_diff = np.diff(simplified_times) # DIFFERENCE TIMES GESTURE

                        gesture_plot = scaler_FLOW.transform(gesture_unnorm)
                        gesture_plot = pca_FLOW.transform(gesture_plot)
                        gesture_plot = plot_scaler_FLOW.transform(gesture_plot)
                        simplified_8d_data_unnorm = simplified_8d_data * full_latents.std(axis=0) + full_latents.mean(axis=0)
                        simplified_plot = scaler_FLOW.transform(simplified_8d_data_unnorm)
                        simplified_plot = pca_FLOW.transform(simplified_plot)
                        simplified_plot = plot_scaler_FLOW.transform(simplified_plot)
                        # simplified_plot = np.clip(simplified_plot, MIN_LATENTS_DIM_PCA, MAX_LATENTS_DIM_PCA)
                        times_diff_plot = np.array([0.2] + times_diff.tolist())
                        circle_sizes = 50 * (0.8 * (times_diff_plot - times_diff_plot.min()) / (times_diff_plot.max() - times_diff_plot.min()) + 0.2)
                        # ax.plot( gesture_plot[:,0], gesture_plot[:,1], c='m',  alpha=0.8, linewidth=0.5 )
                        if not (simplified_plot > MAX_LATENTS_DIM_PCA).any() and not (simplified_plot < MIN_LATENTS_DIM_PCA).any():
                            ax.plot( simplified_plot[:,0], simplified_plot[:,1], c='c', linestyle='-.', alpha=0.8, linewidth=1 )
                            ax.scatter(simplified_plot[:,0], simplified_plot[:,1], c='c', alpha=0.8, s=circle_sizes)
                            min_xy = min(simplified_plot[:,0].min(), simplified_plot[:,1].min())
                            max_xy = max(simplified_plot[:,0].max(), simplified_plot[:,1].max())
                    else:
                        for jj in range(num_agent_gestures):
                            simplified_8d_data, simplified_times = simplify_vw_nd(gesture[jj*200:jj*200+200], np.cumsum(durations[jj*200:jj*200+200]), target_count=TRAJECTORY_DOWNSAMPLING)
                            timbre_diff = np.diff(simplified_8d_data, axis=0) # DIFFERENCE TIMBRE GESTURE
                            simplified_times = simplified_times / simplified_times[-1] # NORMALIZE TIMES [0-1]
                            times_diff = np.diff(simplified_times) # DIFFERENCE TIMES GESTURE

                            gesture_plot = scaler_FLOW.transform(gesture_unnorm)
                            gesture_plot = pca_FLOW.transform(gesture_plot)
                            gesture_plot = plot_scaler_FLOW.transform(gesture_plot)
                            simplified_8d_data_unnorm = simplified_8d_data * full_latents.std(axis=0) + full_latents.mean(axis=0)
                            simplified_plot = scaler_FLOW.transform(simplified_8d_data_unnorm)
                            simplified_plot = pca_FLOW.transform(simplified_plot)
                            simplified_plot = plot_scaler_FLOW.transform(simplified_plot)
                            # simplified_plot = np.clip(simplified_plot, MIN_LATENTS_DIM_PCA, MAX_LATENTS_DIM_PCA)
                            # print(simplified_plot > MAX_LATENTS_DIM_PCA)
                            # print(simplified_plot < MIN_LATENTS_DIM_PCA)
                            if not (simplified_plot > MAX_LATENTS_DIM_PCA).any() and not (simplified_plot < MIN_LATENTS_DIM_PCA).any():
                                times_diff_plot = np.array([0.2] + times_diff.tolist())
                                circle_sizes = 50 * (0.8 * (times_diff_plot - times_diff_plot.min()) / (times_diff_plot.max() - times_diff_plot.min()) + 0.2)
                                # ax.plot( gesture_plot[:,0], gesture_plot[:,1], c='m',  alpha=0.8, linewidth=0.5 )
                                ax.plot( simplified_plot[:,0], simplified_plot[:,1], c='orange', linestyle='-.', alpha=0.8, linewidth=1 )
                                ax.scatter(simplified_plot[:,0], simplified_plot[:,1], c='orange', alpha=0.8, s=circle_sizes)
                                min_xy = min(simplified_plot[:,0].min(), simplified_plot[:,1].min())
                                max_xy = max(simplified_plot[:,0].max(), simplified_plot[:,1].max())

                except:
                    print(f"Couldn't process gesture {nn} of timestamp {timestamp}")
            if nn > 7:
                break
    plt.show()
