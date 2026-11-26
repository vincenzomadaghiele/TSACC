'''
1. load dataset of gestures
2. compute spline approximation (check time deltas)
3. compute timbre deltas (total size 8timbredelta + 1timedelta x splinesize)
4. normalize (and augment?)
4. train VRNN on gesture reconstruction
5. train RNN/FO on latent gesture sequences (during performance?)

LIVE 
------
1. start playing
2. record gestures (start and end)
3. re-train model if you want
4. trigger response (two options-baseline or trained model)
'''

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

from FO import FactorOracle


def nd_triangle_area(a, b, c):
    """
    Computes the geometric area of a triangle formed by three 
    points (a, b, c) in an arbitrary N-dimensional space.
    """
    ab = b - a
    ac = c - a
    # Area of parallelogram in N-D = sqrt(||ab||² * ||ac||² - (ab · ac)²)
    dot_ab_ab = np.dot(ab, ab)
    dot_ac_ac = np.dot(ac, ac)
    dot_ab_ac = np.dot(ab, ac)
    
    # Avoid negative values from floating-point inaccuracies
    val = max(0.0, dot_ab_ab * dot_ac_ac - dot_ab_ac**2)
    return 0.5 * np.sqrt(val)

def simplify_vw_nd(points, time_vector, target_count):
    """
    Simplifies an (N, D) array of points down to exactly target_count points
    using the Visvalingam-Whyatt algorithm generalized for D dimensions.
    """
    n_points, n_dims = points.shape
    if n_points <= target_count:
        return points.copy()
    if target_count < 2:
        raise ValueError("Target count must be at least 2 points (endpoints).")

    # 1. Maintain a linked list of active indices using arrays
    # left[i] gives the index of the point to the left of points[i]
    left = np.arange(-1, n_points - 1)
    right = np.arange(1, n_points + 1)
    
    # 2. Pre-calculate areas for all internal vertices
    areas = np.zeros(n_points)
    for i in range(1, n_points - 1):
        areas[i] = nd_triangle_area(points[i-1], points[i], points[i+1])
    
    # Endpoints are never removed, mark them with infinity
    areas[0] = np.inf
    areas[-1] = np.inf

    # 3. Iteratively eliminate the vertex with the smallest effective area
    # (Using a mask array to track what is dropped)
    removed = np.zeros(n_points, dtype=bool)
    current_count = n_points

    while current_count > target_count:
        # Find the valid internal point with the minimum area
        # We mask already removed points and the endpoints
        active_areas = np.where(removed, np.inf, areas)
        min_idx = np.argmin(active_areas)
        
        # Pull neighbors using our linked relationships
        l_idx = left[min_idx]
        r_idx = right[min_idx]
        
        # Remove the point
        removed[min_idx] = True
        current_count -= 1
        
        # Update neighbor links
        right[l_idx] = r_idx
        left[r_idx] = l_idx
        
        # Recalculate areas for the impacted neighbors
        if l_idx > 0: # If left neighbor isn't the start endpoint
            areas[l_idx] = nd_triangle_area(points[left[l_idx]], points[l_idx], points[r_idx])
        if r_idx < n_points - 1: # If right neighbor isn't the final endpoint
            areas[r_idx] = nd_triangle_area(points[l_idx], points[r_idx], points[right[r_idx]])

    # 4. Filter the original points to return the retained subset
    return points[~removed], time_vector[~removed]



if __name__ == '__main__': 

    # LOAD FLOW MODEL
    device = torch.device('cpu')
    output = './flow_models'
    model_name = 'vae_flow_mel_mse_0_gated_cnn_planar_flow_post_maf_3'
    logdir = f'{output}/{model_name}'
    print('...load model...')
    model = torch.load(output + '/' + model_name + '.model', weights_only=False, map_location=device)
    model = model.to(device)
    model.eval()

    # LOAD FLOW LATENTS
    full_latents = np.load(f'{logdir}/unscaled_latents.npy')
    print(full_latents.shape)
    full_latents = full_latents[~(full_latents > 2000).any(axis=1)]
    full_latents = full_latents[~(full_latents < -2000).any(axis=1)]
    print(full_latents.shape)
    MAX_LATENTS_DIM = full_latents.max(axis=0)
    MIN_LATENTS_DIM = full_latents.min(axis=0)
    print(MAX_LATENTS_DIM)
    print(MIN_LATENTS_DIM)
    scaler_FLOW = StandardScaler()
    X = scaler_FLOW.fit_transform(full_latents)
    pca_FLOW  = PCA(n_components=3)
    X_PCA = pca_FLOW.fit_transform(X)
    plot_scaler_FLOW  = StandardScaler()
    X_PCA_FLOW = plot_scaler_FLOW.fit_transform(X_PCA)
    # plt.scatter(X_PCA_FLOW[:,0], X_PCA_FLOW[:,1],s=1)
    # plt.show()

    # LOAD PERFORMANCE RECORDINGS
    TRAJECTORY_DOWNSAMPLING = 11
    NUM_CLASSES = 10
    RETAIN_VARIANCE = 0.9
    N_AUGMENT = 10
    AUGMENT_AMT = 0.1

    # SAVE HYPERPARAMETERS
    hyperparams = {}
    hyperparams['trajectory_downsampling'] = TRAJECTORY_DOWNSAMPLING
    hyperparams['num_classes'] = NUM_CLASSES
    hyperparams['retain_variance'] = RETAIN_VARIANCE
    hyperparams['num_augment'] = N_AUGMENT
    hyperparams['augment_amount'] = AUGMENT_AMT
    hyperparams['difference / absolute'] = 'difference'
    with open("./GMM_models/hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(hyperparams, f, indent=4)

    PLOT = False

    # LOAD GESTURES
    timbre_trajectories = []
    param_trajectories = []
    timbre_diff_trajectories = []
    param_diff_trajectories = []
    absolute_durations = []
    topologies = []

    dir_path = './GMM_models/perf_recordings'
    timestamps = [d for d in os.listdir(dir_path) if os.path.isdir(os.path.join(dir_path, d))]
    # dir_path = './perf_recordings'
    # timestamps = ['1793981028-D']
    for timestamp in timestamps:
        save_dir = f"./{dir_path}/{timestamp}"
        if os.path.exists(f'{save_dir}/params.npy'):
            gestures = np.load(f'{save_dir}/params.npy', allow_pickle=True)

            for nn, gesture in enumerate(gestures):
                # PARAMS TO LATENT TIMBRE
                timbre_latents = []
                for synth_parameters in gesture:
                    # print(synth_parameters)
                    synth_parameters = np.clip(synth_parameters[:-2], 0.001, 0.999).tolist()
                    pp = torch.from_numpy(np.array(synth_parameters)).float().view(1,-1).to(device)
                    new_current_latents = model.regression_model.flow.inverse(pp)[0].detach().numpy()
                    new_current_latents[np.isnan(new_current_latents)] = 0
                    current_latents = np.clip(new_current_latents, MIN_LATENTS_DIM, MAX_LATENTS_DIM)[0]
                    # current_latents = new_current_latents[0]
                    timbre_latents.append(current_latents.tolist())
                    # print(current_latents)

                gesture = np.array(gesture) # PARAMETER GESTURE

                if gesture.shape[0] > 5:

                    durations = gesture[:,9] # DURATIONS
                    # param_trajectories.append(np.concatenate((gesture, durations.reshape(-1,1)), axis=1))
                    # parameters_diff = np.diff(gesture[:,:-2], axis=0) # DIFFERENCE PARAMETER GESTURE
                    # param_diff_trajectories.append(np.concatenate((parameters_diff, durations[:-1].reshape(-1,1)), axis=1))

                    gesture_unnorm = np.array(np.array(timbre_latents)).astype(float) # TIMBRE GESTURE
                    gesture = (gesture_unnorm - full_latents.mean(axis=0)) / full_latents.std(axis=0) # NORMALIZE WITH RESPECT TO FULL LATENT SPACE

                    try:
                        simplified_8d_data, simplified_times = simplify_vw_nd(gesture, np.cumsum(durations), target_count=TRAJECTORY_DOWNSAMPLING)
                        # print(gesture.min(axis=0))
                        # print(gesture.max(axis=0))
                        # print(simplified_8d_data.min(axis=0))
                        # print(simplified_8d_data.max(axis=0))
                        # print(X_PCA_FLOW.min(axis=0))
                        # print(X_PCA_FLOW.max(axis=0))

                        # PLOT RECORDED TRAJECTORIES 
                        fig = plt.figure(figsize=(6,6))
                        gs = fig.add_gridspec(8, hspace=0)
                        ax = gs.subplots(sharex=True)
                        for i in range(8):
                            ax[i].plot(np.cumsum(durations), gesture[:,i], label='full trajectory')
                            ax[i].plot(simplified_times, simplified_8d_data[:,i], marker='o', linestyle='--', alpha=0.8, label='sampled')
                            ax[i].set_ylabel(f'$t_{i}$', rotation=0)
                            ax[i].set_ylim([simplified_8d_data[:,i].min()-0.2, simplified_8d_data[:,i].max()+0.2])
                        ax[0].set_title('Recorded trajectories')
                        ax[0].legend()
                        ax[7].set_xlabel('Time [seconds]')
                        if PLOT:
                            plt.show()
                        else:
                            os.makedirs(f'{save_dir}/figures', exist_ok=True)
                            plt.savefig(f'{save_dir}/figures/trajectory-{nn}.png')
                            plt.close()

                        timbre_diff = np.diff(simplified_8d_data, axis=0) # DIFFERENCE TIMBRE GESTURE
                        simplified_times = simplified_times / simplified_times[-1] # NORMALIZE TIMES [0-1]
                        times_diff = np.diff(simplified_times) # DIFFERENCE TIMES GESTURE

                        # PLOT DIFFERENCE 
                        fig, ax = plt.subplots(2, figsize=(4,4))
                        im1 = ax[0].imshow(timbre_diff.T)
                        ax[0].set_title('Timbre difference')
                        for i in range(8):
                            ax[1].plot(simplified_times[1:], timbre_diff[:,i], marker='o', linestyle='--')
                        fig.colorbar(im1, ax=ax[0], orientation='vertical') 
                        if PLOT:
                            plt.show()
                        else:
                            os.makedirs(f'{save_dir}/figures', exist_ok=True)
                            plt.savefig(f'{save_dir}/figures/timbreDiffs-{nn}.png')
                            plt.close()

                        # PLOT 2D TRAJECTORY OVER TIMBRE SPACE
                        fig, ax = plt.subplots(1, figsize=(6, 6))
                        heatmap, xedges, yedges = np.histogram2d(X_PCA_FLOW[:,0], X_PCA_FLOW[:,1], bins=250)
                        heatmap = gaussian_filter(heatmap, sigma=4)
                        extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
                        ax.cla()
                        ax.imshow(heatmap.T, extent=extent, origin='lower', cmap='magma', alpha=1)
                        ax.scatter(X_PCA_FLOW[:,0], X_PCA_FLOW[:,1], s=1, c='white', alpha=0.1)
                        ax.set_xticks([])
                        ax.set_yticks([])
                        ax.set_aspect('equal')
                        ax.axis('off')
                        ax.margins(0)
                        gesture_plot = scaler_FLOW.transform(gesture_unnorm)
                        gesture_plot = pca_FLOW.transform(gesture_plot)
                        gesture_plot = plot_scaler_FLOW.transform(gesture_plot)
                        simplified_8d_data_unnorm = simplified_8d_data * full_latents.std(axis=0) + full_latents.mean(axis=0)
                        simplified_plot = scaler_FLOW.transform(simplified_8d_data_unnorm)
                        simplified_plot = pca_FLOW.transform(simplified_plot)
                        simplified_plot = plot_scaler_FLOW.transform(simplified_plot)
                        times_diff_plot = np.array([0.2] + times_diff.tolist())
                        # print(gesture_plot.min(axis=0))
                        # print(gesture_plot.max(axis=0))
                        # print(simplified_plot.min(axis=0))
                        # print(simplified_plot.max(axis=0))
                        circle_sizes = 50 * (0.8 * (times_diff_plot - times_diff_plot.min()) / (times_diff_plot.max() - times_diff_plot.min()) + 0.2)
                        ax.plot( gesture_plot[:,0], gesture_plot[:,1], c='m',  alpha=0.8, linewidth=0.5 )
                        ax.plot( simplified_plot[:,0], simplified_plot[:,1], c='c', linestyle='-.', alpha=0.8, linewidth=1 )
                        ax.scatter(simplified_plot[:,0], simplified_plot[:,1], c='c', alpha=0.8, s=circle_sizes)
                        min_xy = min(simplified_plot[:,0].min(), simplified_plot[:,1].min())
                        max_xy = max(simplified_plot[:,0].max(), simplified_plot[:,1].max())
                        # min_xy = min(gesture_plot[:,0].min(), gesture_plot[:,1].min())
                        # max_xy = max(gesture_plot[:,0].max(), gesture_plot[:,1].max())
                        ax.set_xlim([min_xy-0.3, max_xy+0.3])
                        ax.set_ylim([min_xy-0.3, max_xy+0.3])
                        if PLOT:
                            plt.show()
                        else:
                            os.makedirs(f'{save_dir}/figures', exist_ok=True)
                            plt.savefig(f'{save_dir}/figures/overTimbre-{nn}.png')
                            plt.close()

                        timbre_trajectories.append(np.concatenate((simplified_8d_data, simplified_times.reshape(-1,1)), axis=1))
                        timbre_diff_trajectories.append(np.concatenate((timbre_diff, times_diff.reshape(-1,1)), axis=1))
                        absolute_durations.append(np.cumsum(durations)[-1])

                    except:
                        print(f"Couldn't process gesture {nn} of timestamp {timestamp}")

    # X = np.array(timbre_trajectories)
    X = np.array(timbre_diff_trajectories)
    print(X.shape)
    np.save('./GMM_models/dataset-timbre.npy', X)

    X_durations = np.array(absolute_durations)[:-1].reshape(-1,1)
    y_durations = np.array(absolute_durations)[1:].reshape(-1,1)
    duration_scaler = StandardScaler()
    X_durations = duration_scaler.fit_transform(X_durations)
    y_durations = duration_scaler.transform(y_durations)
    duration_model = RandomForestRegressor(n_estimators=50, random_state=42)
    duration_model.fit(X_durations, y_durations)
    y_pred = duration_model.predict(X_durations)
    mse = mean_squared_error(y_durations, y_pred)
    print(f"Duration Mean Squared Error: {mse:.4f}")
    dump(duration_scaler, './GMM_models/duration_scaler.joblib')
    dump(duration_model, './GMM_models/duration_model.joblib')
    np.save('./GMM_models/dataset-duration.npy', absolute_durations)

    n, T, C = X.shape
    X_flat = X.reshape(n, T * C)

    clf = ECOD(contamination=0.3) 
    clf.fit(X_flat)
    pred_labels = clf.labels_
    print(f'Removed {len([pred_labels == 1])} outliers')
    X_flat = X_flat[pred_labels != 1,:]

    scaler = StandardScaler()
    Z = scaler.fit_transform(X_flat)
    Z_nonaugmented = Z

    Z_augmented = []
    rng = np.random.default_rng(seed=42)
    for i in range(Z.shape[0]):
        Z_augmented.append(Z[i,:])
        for _ in range(N_AUGMENT):
            Z_augmented.append(np.clip(Z[i,:] + rng.uniform(low=-1*AUGMENT_AMT, high=AUGMENT_AMT, size=Z.shape[1]), 0, 1))
    Z = np.array(Z_augmented)
    print(Z.shape)

    pca = PCA(n_components=RETAIN_VARIANCE, svd_solver="full", whiten=True)
    scores = pca.fit_transform(Z)
    print("components kept:", pca.n_components_)

    gmm = GaussianMixture( n_components=NUM_CLASSES, covariance_type="full", reg_covar=1e-4, n_init=10, random_state=0)
    labels = gmm.fit_predict(scores)

    from sklearn.mixture import BayesianGaussianMixture
    bgmm = BayesianGaussianMixture( n_components=NUM_CLASSES, weight_concentration_prior_type='dirichlet_process', random_state=42 )
    labels = bgmm.fit_predict(scores)
    bgmm_classes = list(set(labels))
    active_clusters = np.sum(bgmm.weights_ > 0.01)
    kept_labels = np.array(list(range(NUM_CLASSES)))[bgmm.weights_ > 0.01]
    print(kept_labels)
    print(f"Active clusters used for generation: {active_clusters}")
    gmm = bgmm

    from matplotlib.patches import Ellipse
    colors = plt.cm.tab10(range(NUM_CLASSES))
    def plot_gmm_ellipse(gmm, ax):
        for i, (mean, cov) in enumerate(zip(gmm.means_, gmm.covariances_)):
            v, w = np.linalg.eigh(cov)
            angle = np.degrees(np.arctan2(w[1, 0], w[0, 0]))
            v = 5.0 * np.sqrt(5.0) * np.sqrt(v)  # 2 standard deviations
            ell = Ellipse(mean, v[0], v[1], angle=angle, color=colors[i], alpha=0.2)
            ell.set_clip_box(ax.bbox)
            ax.add_artist(ell)
    fig, ax = plt.subplots(figsize=(4, 4))
    colors = [colors[label] for label in labels.tolist()]
    ax.scatter(scores[:, 0], scores[:, 1], c=colors, s=2)
    ax.scatter(gmm.means_[:, 0], gmm.means_[:, 1], c="red", s=5, marker="x", label="GMM Means")
    plot_gmm_ellipse(gmm, ax)
    ax.set_title("GMM Clusters over PCA Projection")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend()
    if PLOT:
        plt.show()
    else:
        plt.savefig(f'./GMM_models/GMM_classes.png')
        plt.close()

    # save gmm and pca
    dump(gmm, "./GMM_models/gmm_model.joblib")
    gmm = load("./GMM_models/gmm_model.joblib")
    dump(pca, "./GMM_models/pca_model.joblib")
    pca = load("./GMM_models/pca_model.joblib")
    dump(scaler, "./GMM_models/scaler.joblib")
    scaler = load("./GMM_models/scaler.joblib")

    
    scores = pca.transform(Z_nonaugmented)
    labels = bgmm.predict(scores)

    FO = FactorOracle()
    FO.train(labels)
    FO.visualize(savedir='./GMM_models')

    # # 4. Generate new sequences
    # n_new = 100
    # new_scores, _ = gmm.sample(n_new)
    # new_Z = pca.inverse_transform(new_scores)
    # new_flat = scaler.inverse_transform(new_Z)
    # X_new = new_flat.reshape(n_new, T, C)

    # for IDX_PLOT in range(8):
    #     duration_deltas = X_new[IDX_PLOT][:,-1]
    #     start_times = np.cumsum(duration_deltas)
    #     start_times /= start_times[-1]
    #     fig, ax = plt.subplots(2, figsize=(8,4))
    #     im1 = ax[0].imshow(X_new[IDX_PLOT][:,:-1].T)
    #     ax[0].set_title('Timbre')
    #     for i in range(8):
    #         ax[1].plot(start_times, X_new[IDX_PLOT][:,i], marker='o')
    #     fig.colorbar(im1, ax=ax[0], orientation='vertical') 
    #     plt.show()


    GEN_EXAMPLES = 3
    shutil.rmtree("./GMM_models/generations")
    os.makedirs(f'./GMM_models/generations', exist_ok=True)
    # for COMPONENT_IDX in range(NUM_CLASSES):
    for COMPONENT_IDX in kept_labels:
        mean = gmm.means_[COMPONENT_IDX]
        covariance = gmm.covariances_[COMPONENT_IDX]
        n_samples = GEN_EXAMPLES
        samples = np.random.multivariate_normal(mean, covariance, size=n_samples)
        new_Z = pca.inverse_transform(samples)
        new_flat = scaler.inverse_transform(new_Z)
        X_new = new_flat.reshape(n_samples, T, C)

        plots_timbres = []
        plots_times = []
        for IDX_PLOT in range(GEN_EXAMPLES):
            duration_deltas = X_new[IDX_PLOT][:,-1]
            duration_deltas = np.clip(duration_deltas, 0.01, 1)
            # print(duration_deltas)
            start_times = np.cumsum(duration_deltas) # clip time deltas between 0 and 1
            # print(start_times)
            start_times -= start_times[0]
            start_times /= start_times[-1]
            plots_timbres.append(X_new[IDX_PLOT])
            plots_times.append(start_times)

        fig, ax = plt.subplots(8, figsize=(4,7), sharex=True)
        for i in range(8):
            ax[i].plot(plots_times[0], plots_timbres[0][:,i], c='b', marker='o', linestyle='--', alpha=0.8, label=f'gen 0')
            ax[i].plot(plots_times[1], plots_timbres[1][:,i], c='r', marker='o', linestyle='--', alpha=0.8, label=f'gen 1')
            ax[i].plot(plots_times[2], plots_timbres[2][:,i], c='tab:orange', marker='o', linestyle='--', alpha=0.8, label=f'gen 2')
            # ax[i,1].plot(interpol_times, interpol_latents_seq[:,i])
            # ax[i,1].plot(simplified_times, newlatents[:,i], marker='o', linestyle='--', alpha=0.8)
            # # ax[i,1].axhline(y=MAX_LATENTS_DIM[i], color='r', alpha=0.7, linestyle='--')
            # # ax[i,1].axhline(y=MIN_LATENTS_DIM[i], color='r', alpha=0.7, linestyle='--')
            ax[i].set_ylabel(f'$t_{i}$', rotation=0)
            ax[i].set_xlim([-0.1,1.1])
            # if i < 6:
            #     ax[i].set_xticks([])
        ax[0].legend()
        ax[0].set_title('new gesture deltas')
        ax[0].set_title('new timbre gesture')
        ax[7].set_xlabel('Time [%]')
        ax[7].set_xlabel('Time [%]')
        fig.align_ylabels()
        if PLOT:
            plt.show()
        else:
            plt.savefig(f'./GMM_models/generations/timbreDiffs-{COMPONENT_IDX}.png')
            plt.close()


        # fig, ax = plt.subplots(8, figsize=(6,6))
        # for i in range(8):
        #     from scipy.interpolate import CubicSpline
        #     cs = CubicSpline(start_times, X_new[IDX_PLOT][:,i])
        #     x_smooth = np.linspace(start_times.min(), start_times.max(), 200)
        #     y_smooth = cs(x_smooth)
        #     ax[i].plot(x_smooth, y_smooth)
        #     ax[i].plot(start_times, X_new[IDX_PLOT][:,i], marker='o', linestyle='--')
        # plt.show()

