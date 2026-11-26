import torch
import mido
import time
import json
import os
from signalflow import *
from synth.benjolin import Benjolin
from synth.granular import Granular
from synth.DX71 import DX71

import numpy as np
import matplotlib.pyplot as plt
from joblib import load
from FO import FactorOracle
from GMM_TRAIN import simplify_vw_nd
from pythonosc import udp_client

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import BayesianGaussianMixture
from sklearn.decomposition import PCA
from joblib import dump


## FUNCTIONS TO ADD
# - block update to one parameter through push button (and blinking LED)
# - change downsampling size (and re-train)
# - animate train button
# - dynamically set timer duration
# - gesture duration stretch
# - inverse motion (opposite direction OR mirror each lantent wrt y)
# - starting configuration based on synth


def sendArray(address, arrayToSend, js_osc_client):
    arrayToSend = [str(n) for n in np.array(arrayToSend).tolist()]
    arrayToSend.insert(0, address)
    msg = ' '.join(arrayToSend)
    js_osc_client.send_message("/meanderPath", msg)

if __name__ == '__main__': 

    PLOT = True
    SAVEFIGS = True
    TIMER = 20 # seconds
    INSTRUMENT = 'BENJOLIN'
    # INSTRUMENT = 'GRANULAR'
    # INSTRUMENT = 'DX71'
    print(f'---STARTING TSACC WITH SYNTH: {INSTRUMENT}---')

    # MIDI input
    MIDI_device_name = "Midi Fighter Twister" # substitute with the name of your MIDI device
    default_input = mido.open_input(MIDI_device_name)
    midi_port_output = mido.open_output(MIDI_device_name)

    sr = 44100
    window_size = 2048
    hop_size = 1024
    config = AudioGraphConfig()
    config.sample_rate = sr
    config.output_buffer_size = 256
    config.output_device_name = "UltraLite-mk5"
    # config.output_device_name = "Scarlett 2i2 USB"
    # config.output_device_name = "External Headphones"
    graph = AudioGraph(config)
    # synthesizer = Benjolin(graph)
    # synthesizer.play()
    if INSTRUMENT == 'BENJOLIN':
        synthesizer = Benjolin(graph)
    elif INSTRUMENT == 'GRANULAR':
        synthesizer = Granular()
    elif INSTRUMENT == 'DX71':
        synthesizer = DX71(graph)
    synthesizer.play()

    if INSTRUMENT == 'BENJOLIN':
        synth_parameters_names = ['parameter-0', 'parameter-1', 'parameter-2', 'parameter-3','parameter-4', 
                                'parameter-5', 'parameter-6', 'parameter-7', 'gain']
    elif INSTRUMENT == 'GRANULAR':
        synth_parameters_names = ['density', 'grain-duration', 'start-position', 'frequency','position_variance', 
                                'duration_variance', 'rate_variance', 'trigger_variance', 'gain']
    elif INSTRUMENT == 'DX71':
        synth_parameters_names = ['frequency', 'c0', 'c1', 'c2', 'lfo_rate', 'l0', 'l1', 'l2', 'gain']

    # INIT SYNTH PARAMETERS
    volume = 0.8
    N_params = len(synthesizer.inputs)
    synth_parameters = np.zeros(N_params).tolist()
    # print(synth_parameters)
    for i, param_name in enumerate(list(synthesizer.inputs.keys())):
        current_p = synthesizer.inputs[param_name].value
        p_fade = Line(current_p, synth_parameters[i], 0.005)
        synthesizer.set_input(param_name, synth_parameters[i]) 
    synth_parameters[8] = volume
    for pp, param_value in enumerate(synth_parameters[:-1]):
        midi_port_output.send(mido.Message('control_change', channel=0, control=int(pp), value=int(127*param_value), time=0))
    midi_port_output.send(mido.Message('control_change', channel=0, control=13, value=int(127*synth_parameters[-1]), time=0))

    # SET UP COLORS
    red = 80
    yellow = 65
    green = 50
    colors = [int(118 / N_params)*i for i in range(N_params)]
    for j in range(N_params-1):
        midi_port_output.send(mido.Message('control_change', channel=1, control=j, value=colors[j]+10, time=0))
    midi_port_output.send(mido.Message('control_change', channel=1, control=8, value=yellow, time=0)) # RECORD GESTURE
    midi_port_output.send(mido.Message('control_change', channel=1, control=12, value=red, time=0)) # RECORD GESTURE
    midi_port_output.send(mido.Message('control_change', channel=1, control=13, value=colors[j+1]+10, time=0)) # VOLUME
    midi_port_output.send(mido.Message('control_change', channel=1, control=14, value=red, time=0)) # BASELINE
    midi_port_output.send(mido.Message('control_change', channel=1, control=15, value=red, time=0)) # MODEL

    # LOAD FLOW MODEL
    device = torch.device('cpu')
    # output = './flow_models'
    # model_name = 'vae_flow_mel_mse_0_gated_cnn_planar_flow_post_maf_3'
    if INSTRUMENT == 'BENJOLIN':
        output = './flow_models'
        model_name = 'vae_flow_mel_mse_0_gated_cnn_planar_flow_post_maf_3'
    elif INSTRUMENT == 'GRANULAR':
        output = './flow_models_granular/new'
        # model_name = 'vae_flow_mel_mse_0_gated_cnn_maf_flow_kl_f_maf_3'
        model_name = 'vae_flow_mel_mse_0_gated_cnn_planar_flow_post_maf_3'
        # model_name = 'vae_mel_mse_0_gated_cnn_flow_post_maf_3'
    elif INSTRUMENT == 'DX71':
        output = './flow_models_DX71'
        # model_name = 'vae_mel_mse_0_gated_cnn_flow_post_maf_3'
        model_name = 'vae_flow_mel_mse_0_gated_cnn_planar_flow_post_maf_3'
    model = torch.load(output + '/' + model_name + '.model', weights_only=False, map_location=device)
    model = model.to(device)
    model.eval()


    # synth_parameters = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    pp = torch.from_numpy(np.clip(np.array(synth_parameters)[:-1], a_min=0.001, a_max=0.999)).float().view(1,-1).to(device)
    # print(pp)
    current_latents = model.regression_model.flow.inverse(pp)[0].detach().numpy()[0]
    # print(current_latents)
    with torch.no_grad():
        # print(model.regression_model.flow.inverse(pp))
        # print(model.regression_model(model.regression_model.flow.inverse(pp)[0]))
        # print(model.regression_model(torch.from_numpy(current_latents).view(1,-1).to(device)))
        z_tilde = torch.from_numpy(current_latents).float().view(1,-1).to(device)
        # print(model.regression_model(torch.from_numpy(current_latents)).view(1,-1).to(device))
        new_synth_parameters = model.regression_model(z_tilde)[0].detach().numpy()
    # print(new_synth_parameters)


    # LOAD TIMBRE-SPACE BOUNDARIES
    logdir = f'{output}/{model_name}'
    full_latents = np.load(f'{logdir}/unscaled_latents.npy')
    # full_latents = np.load(f'{logdir}/latents.npy')
    X = np.array(full_latents)
    MAX_LATENTS_DIM = full_latents.max(axis=0)
    MIN_LATENTS_DIM = full_latents.min(axis=0)

    # OSC CLIENT FOR VISUALIZATION
    full_scaler_plot = StandardScaler()
    X_plot = full_scaler_plot.fit_transform(X)
    pca_plot = PCA(n_components=3)
    X_PCA_plot = pca_plot.fit_transform(X_plot)
    plot_scaler = StandardScaler()
    X_PCA_scaled_plot = plot_scaler.fit_transform(X_PCA_plot)
    ip_send = "127.0.0.1" # localhost
    port_send = 8001 # send port to training server
    js_osc_client = udp_client.SimpleUDPClient(ip_send, port_send)


    # LOAD SEQUENCE MODELS
    gmm = load("./GMM_models/gmm_model.joblib")
    pca = load("./GMM_models/pca_model.joblib")
    scaler = load("./GMM_models/scaler.joblib")
    duration_model = load("./GMM_models/duration_model.joblib")

    params_changed = False
    RECODING = False
    AUTONOMOUS = False
    TURN_ON_AUTONOMOUS = False

    with open("./GMM_models/hyperparameters.json", "r") as file:
        hyperparameters = json.load(file)
    TRAJECTORY_DOWNSAMPLING = hyperparameters['trajectory_downsampling']
    N_AUGMENT = hyperparameters['num_augment']
    AUGMENT_AMT = hyperparameters['augment_amount']
    N_AUGMENT = 5
    AUGMENT_AMT = 0.01
    TRAJECTORY_DOWNSAMPLING = 6

    fade_time = 0.05
    previous_time = 0
    timer_counter = 0
    update_interval_s = hop_size / sr

    start_time = time.time()
    save_dir = f"./GMM_models/perf_recordings/{str(start_time).split('.')[0]}-D"
    os.makedirs(save_dir, exist_ok=True)
    if SAVEFIGS:
        os.makedirs(f'{save_dir}/perf-figures', exist_ok=True)
    graph.start_recording(f"{save_dir}/sound.wav")

    MIN_GESTURE_LEN = TRAJECTORY_DOWNSAMPLING+4

    gestures = []
    gestures_params = []
    timbre_diff_trajs = []
    trajs_durations = []
    try:

        with mido.open_input(MIDI_device_name) as port:
            while True:
                for msg in port.iter_pending():
                    if msg.is_cc(0):
                        synth_parameters[0] = msg.value / 128
                        # current_latents[0] = (msg.value / 127 * (MAX_LATENTS_DIM[0] - MIN_LATENTS_DIM[0])) + MIN_LATENTS_DIM[0]
                        params_changed = True
                        AUTONOMOUS = False
                        midi_port_output.send(mido.Message('control_change', channel=1, control=15, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=15, value=0, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=1, control=14, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=14, value=0, time=0))
                    if msg.is_cc(2):
                        synth_parameters[1] = msg.value / 128
                        # current_latents[1] = (msg.value / 127 * (MAX_LATENTS_DIM[1] - MIN_LATENTS_DIM[1])) + MIN_LATENTS_DIM[1]
                        params_changed = True
                        AUTONOMOUS = False
                        midi_port_output.send(mido.Message('control_change', channel=1, control=15, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=15, value=0, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=1, control=14, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=14, value=0, time=0))
                    if msg.is_cc(3):
                        synth_parameters[2] = msg.value / 128
                        # current_latents[2] = (msg.value / 127 * (MAX_LATENTS_DIM[2] - MIN_LATENTS_DIM[2])) + MIN_LATENTS_DIM[2]
                        params_changed = True
                        AUTONOMOUS = False
                        midi_port_output.send(mido.Message('control_change', channel=1, control=15, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=15, value=0, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=1, control=14, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=14, value=0, time=0))
                    if msg.is_cc(1):
                        synth_parameters[3] = msg.value / 128
                        # current_latents[3] = (msg.value / 127 * (MAX_LATENTS_DIM[3] - MIN_LATENTS_DIM[3])) + MIN_LATENTS_DIM[3]
                        params_changed = True
                        AUTONOMOUS = False
                        midi_port_output.send(mido.Message('control_change', channel=1, control=15, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=15, value=0, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=1, control=14, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=14, value=0, time=0))
                    if msg.is_cc(4):
                        synth_parameters[4] = msg.value / 128
                        # current_latents[4] = (msg.value / 127 * (MAX_LATENTS_DIM[4] - MIN_LATENTS_DIM[4])) + MIN_LATENTS_DIM[4]
                        params_changed = True
                        AUTONOMOUS = False
                        midi_port_output.send(mido.Message('control_change', channel=1, control=15, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=15, value=0, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=1, control=14, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=14, value=0, time=0))
                    if msg.is_cc(5):
                        synth_parameters[5] = msg.value / 128
                        # current_latents[5] = (msg.value / 127 * (MAX_LATENTS_DIM[5] - MIN_LATENTS_DIM[5])) + MIN_LATENTS_DIM[5]
                        params_changed = True
                        AUTONOMOUS = False
                        midi_port_output.send(mido.Message('control_change', channel=1, control=15, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=15, value=0, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=1, control=14, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=14, value=0, time=0))
                    if msg.is_cc(6):
                        # current_latents[6] = (msg.value / 127 * (MAX_LATENTS_DIM[6] - MIN_LATENTS_DIM[6])) + MIN_LATENTS_DIM[6]
                        synth_parameters[6] = msg.value / 128
                        params_changed = True
                        AUTONOMOUS = False
                        midi_port_output.send(mido.Message('control_change', channel=1, control=15, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=15, value=0, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=1, control=14, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=14, value=0, time=0))
                    if msg.is_cc(7):
                        # current_latents[7] = (msg.value / 127 * (MAX_LATENTS_DIM[7] - MIN_LATENTS_DIM[7])) + MIN_LATENTS_DIM[7]
                        synth_parameters[7] = msg.value / 128
                        params_changed = True
                        AUTONOMOUS = False
                        midi_port_output.send(mido.Message('control_change', channel=1, control=15, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=15, value=0, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=1, control=14, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=14, value=0, time=0))
                    if msg.is_cc(13):
                        volume = msg.value / 127
                        # params_changed = True
                        current_p = synthesizer.inputs['gain'].value
                        p_fade = Line(current_p, volume, fade_time)
                        synthesizer.set_input('gain', p_fade)
                    if msg.is_cc(8) and msg.value == 127:

                        if len(timbre_diff_trajs) > 2:
                            print('...re-training model...')
                            # TRAIN MODEL
                            # load previous data
                            LOAD_PREV = False
                            if LOAD_PREV:
                                data_timbre = np.load('./GMM_models/dataset-timbre.npy')
                                data_durations = np.load('./GMM_models/dataset-duration.npy')
                            # concatenate new sequences
                            sequences_data = np.array(timbre_diff_trajs)
                            durations_data = np.array(trajs_durations)
                            if LOAD_PREV:
                                sequences_data = np.concatenate((data_timbre, sequences_data), axis=0)
                                durations_data = np.concatenate((data_durations.ravel(), durations_data.ravel()))

                            # TRAIN DURATION MODEL
                            X_durations = np.array(durations_data)[:-1].reshape(-1,1)
                            y_durations = np.array(durations_data)[1:].reshape(-1,1)
                            duration_scaler = StandardScaler()
                            X_durations = duration_scaler.fit_transform(X_durations)
                            y_durations = duration_scaler.transform(y_durations)
                            duration_model = RandomForestRegressor(n_estimators=50, random_state=42)
                            duration_model.fit(X_durations, y_durations)
                            y_pred = duration_model.predict(X_durations)
                            mse = mean_squared_error(y_durations, y_pred)
                            print(f"Duration MSE: {mse:.4f}")
                            dump(duration_scaler, './GMM_models/duration_scaler.joblib')
                            dump(duration_model, './GMM_models/duration_model.joblib')


                            scaler = StandardScaler()
                            n, T, C = sequences_data.shape
                            X_flat = sequences_data.reshape(n, T * C)
                            Z = scaler.fit_transform(X_flat)
                            # AUGMENT DATA
                            Z_augmented = []
                            rng = np.random.default_rng(seed=42)
                            for i in range(Z.shape[0]):
                                Z_augmented.append(Z[i,:])
                                for _ in range(N_AUGMENT):
                                    Z_augmented.append(np.clip(Z[i,:] + rng.uniform(low=-1*AUGMENT_AMT, high=AUGMENT_AMT, size=Z.shape[1]), 0, 1))
                            Z = np.array(Z_augmented)

                            pca = PCA(n_components=hyperparameters['retain_variance'], svd_solver="full", whiten=True)
                            scores = pca.fit_transform(Z)
                            gmm = BayesianGaussianMixture( n_components=hyperparameters['num_classes'],  
                                                        weight_concentration_prior_type='dirichlet_process', 
                                                        random_state=42 )
                            labels = gmm.fit_predict(scores)
                            active_clusters = np.sum(gmm.weights_ > 0.01)
                            recon = scaler.inverse_transform(pca.inverse_transform(scores))
                            # print(f"Timbre MSE: {np.mean((recon - X_flat) ** 2):.3f}", )
                            # print('-'*30)

                            # save gmm and pca
                            dump(gmm, "./GMM_models/gmm_model.joblib")
                            gmm = load("./GMM_models/gmm_model.joblib")
                            dump(pca, "./GMM_models/pca_model.joblib")
                            pca = load("./GMM_models/pca_model.joblib")
                            dump(scaler, "./GMM_models/scaler.joblib")
                            scaler = load("./GMM_models/scaler.joblib")

                    if msg.control == 12 and msg.value == 127:
                        # START RECORDING GESTURE
                        if AUTONOMOUS:
                            AUTONOMOUS = False
                            midi_port_output.send(mido.Message('control_change', channel=1, control=15, value=red, time=0))
                            midi_port_output.send(mido.Message('control_change', channel=0, control=15, value=0, time=0))
                            midi_port_output.send(mido.Message('control_change', channel=1, control=14, value=red, time=0))
                            midi_port_output.send(mido.Message('control_change', channel=0, control=14, value=0, time=0))

                        if RECODING == False:
                            new_gesture = []
                            new_gesture_params = []
                            previous_time = time.time()
                            RECODING = True
                            midi_port_output.send(mido.Message('control_change', channel=1, control=12, value=green, time=0))
                            print('...starting gesture recording...')
                            sendArray("newGesture", [0], js_osc_client)
                        else:
                            print('...saving gesture...')
                            print('-'*30)
                            # START RECORDING GESTURE
                            gestures.append(new_gesture)
                            gestures_params.append(new_gesture_params)

                            # ANALYZE GESTURE
                            gesture = np.array(new_gesture)
                            if gesture.shape[0] > MIN_GESTURE_LEN:
                                durations = gesture[:,8] # DURATIONS
                                gesture = gesture[:,:8] # TIMBRE GESTURE
                                gesture = (gesture - full_latents.mean(axis=0)) / full_latents.std(axis=0) # NORMALIZE WITH RESPECT TO FULL LATENT SPACE
                                times = np.cumsum(durations)
                                times -= times[0]
                                GESTURE_TIME_DURATION = times[-1]
                                times = times / GESTURE_TIME_DURATION # NORMALIZE TIMES [0-1]
                                simplified_8d_data, simplified_times = simplify_vw_nd(gesture, times, target_count=TRAJECTORY_DOWNSAMPLING)
                                simplified_8d_data_unnorm = simplified_8d_data * full_latents.std(axis=0) + full_latents.mean(axis=0)
                                timbre_diff = np.diff(simplified_8d_data, axis=0) # DIFFERENCE TIMBRE GESTURE
                                times_diff = np.diff(simplified_times) # DIFFERENCE TIMES GESTURE
                                simplified_times_diff = simplified_times[:-1]
                                simplified_times_diff = simplified_times_diff - simplified_times_diff.min()
                                simplified_times_diff /= simplified_times_diff.max()

                                if PLOT:
                                    # plt.rcParams['text.usetex'] = True
                                    fig, ax = plt.subplots(8, 2, figsize=(10,10), sharex=True)
                                    for i in range(8):
                                        ax[i,0].plot(times, gesture[:,i])
                                        ax[i,0].plot(simplified_times, simplified_8d_data[:,i], marker='o', linestyle='--', alpha=0.8, ms=8)
                                        ax[i,1].plot(simplified_times_diff, timbre_diff[:,i], marker='o', linestyle='--', alpha=0.8, ms=8)
                                        ax[i,0].set_ylim([simplified_8d_data[:,i].min()-0.5, simplified_8d_data[:,i].max()+0.5])
                                        ax[i,1].set_ylim([timbre_diff[:,i].min()-0.5, timbre_diff[:,i].max()+0.5])
                                        ax[i,0].set_xlim([0.1,1.1])
                                        ax[i,1].set_xlim([-0.1,1.1])
                                        ax[i,0].set_ylabel(f'$z_{i}$', rotation=0)
                                        ax[i,1].set_ylabel(f'$\Delta z_{i}$', rotation=0)
                                        if i < len(ax) - 1:
                                            ax[i,0].set_xticks([])
                                            ax[i,1].set_xticks([])
                                    ax[0,0].set_title('Timbre-space trajectory $\mathbf{s}$')
                                    ax[0,1].set_title('Difference trajectory $\Delta \mathbf{s}$')
                                    ax[7,0].set_xlabel('Time [%]')
                                    ax[7,1].set_xlabel('Time [%]')
                                    fig.align_ylabels()
                                    if SAVEFIGS:
                                        plt.savefig(f'{save_dir}/perf-figures/{len(trajs_durations)}-traj.png')
                                        plt.close()
                                    else:
                                        plt.show()

                                timbre_trajectory = np.concatenate((simplified_8d_data, simplified_times.reshape(-1,1)), axis=1)
                                timbre_diff_trajectory = np.concatenate((timbre_diff, times_diff.reshape(-1,1)), axis=1)
                                timbre_diff_trajs.append(timbre_diff_trajectory)
                                trajs_durations.append(GESTURE_TIME_DURATION)

                                # SEND TO PLOT
                                pca_traj_plot = plot_scaler.transform(pca_plot.transform(full_scaler_plot.transform(np.array(simplified_8d_data_unnorm))))
                                sendArray("downsampledTrajectory", np.concatenate((pca_traj_plot[1:,:], times_diff.reshape(-1,1)), axis=1).reshape(-1), js_osc_client)

                            RECODING = False
                            midi_port_output.send(mido.Message('control_change', channel=1, control=12, value=red, time=0))
                    if msg.control == 14 and msg.value == 127:
                        TURN_ON_AUTONOMOUS = True
                        BASELINE = True
                    if msg.control == 15 and msg.value == 127:
                        TURN_ON_AUTONOMOUS = True
                        BASELINE = False

                if TURN_ON_AUTONOMOUS:
                    print('...activating autonomous generation...')
                    print(('-'*30))
                    TURN_ON_AUTONOMOUS = False
                    if BASELINE:
                        midi_port_output.send(mido.Message('control_change', channel=1, control=14, value=green, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=1, control=15, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=11, value=0, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=15, value=0, time=0))
                    else:
                        midi_port_output.send(mido.Message('control_change', channel=1, control=14, value=red, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=1, control=15, value=green, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=11, value=0, time=0))
                        midi_port_output.send(mido.Message('control_change', channel=0, control=14, value=0, time=0))

                    # STOP RECORDING AND SAVE GESTURE IF IT WAS ON
                    if RECODING or AUTONOMOUS:
                        # START RECORDING GESTURE
                        gestures.append(new_gesture)
                        gestures_params.append(new_gesture_params)

                        # ANALYZE GESTURE
                        gesture = np.array(new_gesture)
                        if gesture.shape[0] > MIN_GESTURE_LEN:
                            durations = gesture[:,8] # DURATIONS
                            gesture = gesture[:,:8] # TIMBRE GESTURE
                            gesture = (gesture - full_latents.mean(axis=0)) / full_latents.std(axis=0) # NORMALIZE WITH RESPECT TO FULL LATENT SPACE

                            times = np.cumsum(durations)
                            GESTURE_TIME_DURATION = times[-1]
                            times = times / GESTURE_TIME_DURATION # NORMALIZE TIMES [0-1]
                            simplified_8d_data, simplified_times = simplify_vw_nd(gesture, times, target_count=TRAJECTORY_DOWNSAMPLING)
                            timbre_diff = np.diff(simplified_8d_data, axis=0) # DIFFERENCE TIMBRE GESTURE
                            times_diff = np.diff(simplified_times) # DIFFERENCE TIMES GESTURE

                            if PLOT:
                                fig, ax = plt.subplots(8, 2, figsize=(6,6))
                                for i in range(8):
                                    ax[i,0].plot(times, gesture[:,i])
                                    ax[i,0].plot(simplified_times, simplified_8d_data[:,i], marker='o', linestyle='--', alpha=0.8)
                                    ax[i,1].plot(simplified_times[:-1], timbre_diff[:,i], marker='o', linestyle='--', alpha=0.8)
                                    ax[i,0].set_xlim([0.1,1.1])
                                    ax[i,1].set_xlim([-0.1,1.1])
                                fig.align_ylabels()
                                if SAVEFIGS:
                                    plt.savefig(f'{save_dir}/perf-figures/{len(trajs_durations)}-traj.png')
                                    plt.close()
                                else:
                                    plt.show()

                            timbre_trajectory = np.concatenate((simplified_8d_data, simplified_times.reshape(-1,1)), axis=1)
                            timbre_diff_trajectory = np.concatenate((timbre_diff, times_diff.reshape(-1,1)), axis=1)
                            timbre_diff_trajs.append(timbre_diff_trajectory)
                            trajs_durations.append(GESTURE_TIME_DURATION)

                            # SEND TO PLOT
                            pca_traj_plot = plot_scaler.transform(pca_plot.transform(full_scaler_plot.transform(np.array(simplified_8d_data))))
                            sendArray("downsampledTrajectory", np.concatenate((pca_traj_plot[1:,:], times_diff.reshape(-1,1)), axis=1).reshape(-1), js_osc_client)

                        RECODING = False
                        midi_port_output.send(mido.Message('control_change', channel=1, control=12, value=red, time=0))

                    if BASELINE:
                        DURATION = GESTURE_TIME_DURATION # in seconds
                        timbre_diff_new = timbre_diff
                        duration_deltas = times_diff
                        timbre_diff_new_nomask = np.concatenate((timbre_diff, times_diff.reshape(-1,1)), axis=1)
                    else:
                        # LOAD AT THE START
                        gmm = load("./GMM_models/gmm_model.joblib")
                        pca = load("./GMM_models/pca_model.joblib")
                        scaler = load("./GMM_models/scaler.joblib")
                        duration_model = load("./GMM_models/duration_model.joblib")
                        duration_scaler = load("./GMM_models/duration_scaler.joblib")

                        # regress duration
                        prev_duration = duration_scaler.transform(trajs_durations[-1].reshape(1,-1))
                        DURATION = duration_model.predict(prev_duration).reshape(1,-1)
                        DURATION = duration_scaler.inverse_transform(DURATION)[0][0]

                        # regress timbre diffs
                        labels_seq = []
                        for timbre_diff_trajectory in timbre_diff_trajs:
                            T, C = timbre_diff_trajectory.shape
                            Z = scaler.transform(timbre_diff_trajectory.reshape(1,-1))
                            scores = pca.transform(Z)
                            label = gmm.predict(scores)[0]
                            labels_seq.append(int(label))

                        # FO PREDICT NEXT CLASS
                        FO = FactorOracle()
                        FO.train(labels_seq)
                        if PLOT:
                            if SAVEFIGS:
                                FO.visualize(save_dir)
                            else:
                                FO.visualize()
                        new_label = FO.predict()[0]

                        # GENERATE NEW TIMBRE-DIFFERENCE SEQUENCE
                        COMPONENT_IDX = new_label
                        mean = gmm.means_[COMPONENT_IDX]
                        covariance = gmm.covariances_[COMPONENT_IDX]
                        n_samples = 1
                        samples = np.random.multivariate_normal(mean, covariance, size=n_samples)
                        new_Z = pca.inverse_transform(samples)
                        new_flat = scaler.inverse_transform(new_Z)
                        timbre_diff_new = new_flat.reshape(T, C)

                        timbre_diff_new_nomask = timbre_diff_new
                        duration_deltas = timbre_diff_new[:,-1]
                        timbre_diff_new = timbre_diff_new[:,:-1]

                    # CHECK THAT TIME DELTAS ARE NOT TOO SMALL (FUCKS UP INTERPOLATION)
                    times_diffz = np.diff(duration_deltas)
                    COEFF = 0.0001 / TRAJECTORY_DOWNSAMPLING 
                    mask = times_diffz > COEFF
                    mask = np.array([True] + mask.tolist())
                    duration_deltas = duration_deltas[mask]
                    duration_deltas = np.clip(duration_deltas, COEFF / 10, 1)
                    timbre_diff_new = timbre_diff_new[mask,:]

                    simplified_times = np.cumsum(duration_deltas) # clip time deltas between 0 and 1
                    simplified_times -= simplified_times[0]
                    simplified_times /= simplified_times[-1]

                    # COMPUTE NEXT SEQUENCE LATENTS
                    newlatents = []
                    init_latents = current_latents
                    for k in range(timbre_diff_new.shape[0]):
                        new = init_latents + timbre_diff_new[k,:]
                        newlatents.append(new)
                        init_latents = new
                    newlatents = np.array(newlatents)

                    # # CHECK BOUNDARY CONDITIONS
                    # for i in range(newlatents.shape[0]):
                    #     for j in range(newlatents.shape[1]):
                    #         if newlatents[i,j] > MAX_LATENTS_DIM[j]:
                    #             # reflect based on max
                    #             newlatents[i,j] = np.clip(2 * MAX_LATENTS_DIM[j] - newlatents[i,j], MIN_LATENTS_DIM[j], MAX_LATENTS_DIM[j])
                    #         if newlatents[i,j] < MIN_LATENTS_DIM[j]:
                    #             # reflect based on min
                    #             newlatents[i,j] = np.clip(2 * MIN_LATENTS_DIM[j] - newlatents[i,j], MIN_LATENTS_DIM[j], MAX_LATENTS_DIM[j])

                    simplified_times_plot = simplified_times
                    newlatents_plot = newlatents
                    # GENERATE INTERPOLATIONS
                    interpol_latents_seq = []
                    for k in range(8):
                        from scipy.interpolate import CubicSpline
                        cs = CubicSpline(simplified_times, newlatents[:,k])
                        interpol_times = np.linspace(0, simplified_times.max(), 200)
                        interpol_latents = cs(interpol_times)
                        # interpol_latents = np.clip(interpol_latents, MIN_LATENTS_DIM[k], MAX_LATENTS_DIM[k])
                        interpol_latents_seq.append(interpol_latents)
                    interpol_latents_seq = np.array(interpol_latents_seq).T

                    if PLOT:
                        fig, ax = plt.subplots(8, 2, figsize=(11,11), sharex=True)
                        for i in range(8):
                            ax[i,0].plot(simplified_times, timbre_diff_new[:,i], marker='o', linestyle='--', alpha=0.8)
                            ax[i,1].plot(interpol_times, interpol_latents_seq[:,i])
                            ax[i,1].plot(simplified_times, newlatents[:,i], marker='o', linestyle='--', alpha=0.8)
                            # ax[i,1].axhline(y=MAX_LATENTS_DIM[i], color='r', alpha=0.7, linestyle='--')
                            # ax[i,1].axhline(y=MIN_LATENTS_DIM[i], color='r', alpha=0.7, linestyle='--')
                        #     ax[i,0].set_ylabel(f'$t_{i}$', rotation=0)
                        # ax[0,0].set_title('new gesture deltas')
                        # ax[0,1].set_title('new timbre gesture')
                        # ax[7,0].set_xlabel('Time [%]')
                        # ax[7,1].set_xlabel('Time [%]')
                            ax[i,0].set_ylabel('$\Delta \hat{z}$'+f'$_{i}$', rotation=0)
                            ax[i,1].set_ylabel('$\hat{z}$'+f'$_{i}$', rotation=0)
                            if i < len(ax) - 1:
                                ax[i,0].set_xticks([])
                                ax[i,1].set_xticks([])
                        ax[0,0].set_title('Generated difference trajectory $\Delta \mathbf{s}$')
                        ax[0,1].set_title('Corresponding timbre-space trajectory $\mathbf{s}$')
                        ax[7,0].set_xlabel('Time [%]')
                        ax[7,1].set_xlabel('Time [%]')
                        fig.align_ylabels()
                        if SAVEFIGS:
                            plt.savefig(f'{save_dir}/perf-figures/{len(trajs_durations)}-agent.png')
                            plt.close()
                        else:
                            plt.show()

                    # USE INTERPOLATION FOR GENERATION
                    simplified_times = interpol_times
                    newlatents = interpol_latents_seq

                    # SAVE GENERATE TRAJECTORIES
                    timbre_diff_trajs.append(timbre_diff_new_nomask)
                    trajs_durations.append(DURATION)
                    # gestures.append(interpol_latents_seq) # we don't append machine gestures to the data

                    times_activate = simplified_times * DURATION
                    counter = 0 # in seconds
                    trajectory_index_counter = 0

                    # START AUTONOMOUS MODE
                    AUTONOMOUS = True


                    # SEND TO PLOT
                    pca_traj_plot = plot_scaler.transform(pca_plot.transform(full_scaler_plot.transform(np.array(newlatents_plot))))
                    sendArray("downsampledTrajectory", np.concatenate((pca_traj_plot, simplified_times_plot.reshape(-1,1)), axis=1).reshape(-1), js_osc_client)

                if AUTONOMOUS:
                    if counter > times_activate[trajectory_index_counter]:
                        # diff_latents = timbre_diff_new[trajectory_index_counter,:]
                        # current_latents = current_latents + diff_latents
                        current_latents = newlatents[trajectory_index_counter,:]
                        params_changed = True
                        trajectory_index_counter += 1
                        # print(counter)
                    if BASELINE:
                        midi_port_output.send(mido.Message('control_change', channel=0, control=14, value=int(127*counter/DURATION), time=0))
                    else:
                        midi_port_output.send(mido.Message('control_change', channel=0, control=15, value=int(127*counter/DURATION), time=0))

                    counter += update_interval_s
                    if counter >= DURATION:
                        AUTONOMOUS = False
                        if BASELINE:
                            midi_port_output.send(mido.Message('control_change', channel=1, control=14, value=red, time=0))
                            midi_port_output.send(mido.Message('control_change', channel=0, control=14, value=0, time=0))
                        else:
                            midi_port_output.send(mido.Message('control_change', channel=1, control=15, value=red, time=0))
                            midi_port_output.send(mido.Message('control_change', channel=0, control=15, value=0, time=0))

                    current_latents = np.clip(current_latents, MIN_LATENTS_DIM, MAX_LATENTS_DIM)
                    norm_current_latents = (current_latents - MIN_LATENTS_DIM) / (MAX_LATENTS_DIM - MIN_LATENTS_DIM)
                    # update live controller
                    for pp, latent_value in enumerate(norm_current_latents.tolist()):
                        midi_port_output.send(mido.Message('control_change', channel=0, control=int(pp), value=int(127*latent_value), time=0))

                if params_changed:
                    # print(current_latents)
                    # print(synth_parameters)
                    if AUTONOMOUS:
                        new_current_latents = np.clip(current_latents, MIN_LATENTS_DIM, MAX_LATENTS_DIM)
                        # print(new_current_latents)
                        with torch.no_grad():
                            z_tilde = torch.from_numpy(new_current_latents).float().view(1,-1).to(device)
                            new_synth_parameters = model.regression_model(z_tilde)[0].detach().numpy()
                        # print(new_synth_parameters)
                        mask = np.isnan(new_synth_parameters.tolist())
                        # print(mask)
                        new_synth_parameters[mask] = np.array(synth_parameters)[:-1][mask]
                        synth_parameters = np.clip(new_synth_parameters, 0.001, 0.999).tolist()
                        # print(synth_parameters)
                        synth_parameters.append(volume)
                        # print('-'*20)
                    else:
                        with torch.no_grad():
                            # COMPUTE LATENTS FROM PARAMS
                            synth_parameters = np.clip(synth_parameters, 0.001, 0.999).tolist()
                            pp = torch.from_numpy(np.array(synth_parameters)[:-1]).float().view(1,-1).to(device)
                            new_current_latents = model.regression_model.flow.inverse(pp)[0].detach().numpy()
                            new_current_latents[np.isnan(new_current_latents)] = 0
                            new_current_latents = np.clip(new_current_latents, MIN_LATENTS_DIM, MAX_LATENTS_DIM)[0]
                    current_latents = new_current_latents


                    # update synth parameters
                    for i, param_name in enumerate(synth_parameters_names):
                        # print(f'{param_name}: {synthesizer.inputs[param_name].value:.3f}')
                        current_p = synthesizer.inputs[param_name].value
                        p_fade = Line(current_p, synth_parameters[i], fade_time)
                        synthesizer.set_input(param_name, p_fade)

                    this_time = time.time()
                    # latents = [0,0,0,0,0,0,0,0,0]
                    latents = new_current_latents.tolist()
                    time_delta = this_time - previous_time
                    latents = latents + [time_delta]
                    # synth_parameters[9] = this_time - previous_time
                    synth_parameters_w_delta = synth_parameters + [time_delta]
                    previous_time = this_time
                    if RECODING:
                        new_gesture.append(np.array(latents))
                    if RECODING or AUTONOMOUS:
                        new_gesture_params.append(np.array(synth_parameters_w_delta))
                        # SCALE 4 PLOT AND SEND
                        pca_latents_plot = plot_scaler.transform(pca_plot.transform(full_scaler_plot.transform(np.array(latents[:8]).reshape(1,-1))))[0]
                        sendArray("updateLatents", pca_latents_plot, js_osc_client)
                    params_changed = False
                    timer_counter = 0
                    # SEND PARAMETER UPDATE
                    sendArray("updateParameters", synth_parameters_w_delta, js_osc_client)
                    # updateVisualization(current_latents, synth_parameters, js_osc_client, full_scaler_plot, pca_plot, plot_scaler)
                else:
                    if TIMER:
                        if timer_counter > TIMER:
                            if len(timbre_diff_trajs) > 2:
                                TURN_ON_AUTONOMOUS = True
                                BASELINE = False
                                print('...inactivity timer triggered...')
                            timer_counter = 0
                        if len(timbre_diff_trajs) > 2 and not AUTONOMOUS and not RECODING:
                            midi_port_output.send(mido.Message('control_change', channel=0, control=11, value=int(127*timer_counter/TIMER), time=0))
                        if not AUTONOMOUS:
                            timer_counter += update_interval_s

                time.sleep(update_interval_s)

    except KeyboardInterrupt:
        graph.stop_recording()
        np.save(f'{save_dir}/params.npy', np.array(gestures_params, dtype=object), allow_pickle=True)
