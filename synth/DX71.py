import argparse
import sys
from signalflow import *
import numpy as np
import soundfile as sf
import os
import matplotlib.pyplot as plt


class FMOpFeed (Patch):
    def __init__(self, graph, f0, coarse, level, fb_amt, fm=None):
        super().__init__()

        self.buf = Buffer(1, 44100)
        self.buf_reader = FeedbackBufferReader(self.buf)

        amplitude = ScaleLinExp(level, 0, 1, 0.0005, 1)
        frequency = f0 * coarse
        if fm is not None:
            frequency = frequency + (f0 * (fm + self.buf_reader * fb_amt) * 14)
        sine = SineOscillator(frequency)
        graph.add_node(FeedbackBufferWriter(self.buf, sine * amplitude, 0.05))

        self.output = sine * amplitude


class DX71(Patch):
    def __init__(self, graph, parameter_values: list = [0,0,0,0,0,0,0,0,0]):
        super().__init__()

        frequency = self.add_input("frequency", parameter_values[0])
        c0 = self.add_input("c0", parameter_values[1])
        l0 = self.add_input("l0", parameter_values[2])
        c1 = self.add_input("c1", parameter_values[3])
        l1 = self.add_input("l1", parameter_values[4])
        c2 = self.add_input("c2", parameter_values[5])
        l2 = self.add_input("l2", parameter_values[6])
        lfo_rate = self.add_input("lfo_rate", parameter_values[7])
        gain = self.add_input("gain", parameter_values[8])

        frequency = ScaleLinExp(input=frequency, a=0, b=1, c=50, d=1000)
        c0 = Round(ScaleLinLin(input=c0, a=0, b=1, c=0, d=10))
        c0 = If(a=c0, value_if_true=c0, value_if_false=0.5)
        l0 = ScaleLinLin(input=l0, a=0, b=1, c=0, d=1)
        c1 = Round(ScaleLinLin(input=c1, a=0, b=1, c=0, d=10))
        c1 = If(a=c1, value_if_true=c1, value_if_false=0.5)
        l1 = ScaleLinLin(input=l1, a=0, b=1, c=0, d=1)
        c2 = Round(ScaleLinLin(input=c2, a=0, b=1, c=0, d=10))
        c2 = If(a=c2, value_if_true=c2, value_if_false=0.5)
        l2 = ScaleLinLin(input=l2, a=0, b=1, c=0, d=1)
        lfo_rate = ScaleLinLin(input=lfo_rate, a=0, b=1, c=0.5, d=10)

        # lfo_rate = 1.0
        lfo_am_level = 0.2
        lfo_pm_level = 0.1
        lfo = TriangleLFO(lfo_rate, -1, 1)
        frequency = frequency * (1.0 + 0.1 * lfo * lfo_pm_level)
        # self.bufOP1 = Buffer(1, 44100)
        # self.bufOP1_reader = FeedbackBufferReader(self.bufOP1)
        # self.bufOP0 = Buffer(1, 44100)
        # self.bufOP0_reader = FeedbackBufferReader(self.bufOP0)
        params = [[c2,l2,0.9], [c1,l1,0], [c0,l0, 0]]
        op2 = FMOpFeed(graph, frequency, *params[0])
        op1 = FMOpFeed(graph, frequency, *params[1], fm=op2)
        # graph.add_node(FeedbackBufferWriter(self.bufOP1, op1, 0.05))
        op0 = FMOpFeed(graph, frequency, *params[2], fm=op1+op2)
        # graph.add_node(FeedbackBufferWriter(self.bufOP0, op0, 0.05))
        filtered = SVFilter(input=(op0 + op1 + op2),
                            filter_type="low_pass", 
                            cutoff=frequency+2000, 
                            resonance=0.3)
        output = Tanh(10 * filtered)  * (1 + lfo * lfo_am_level) * gain

        self.output = output
        self.set_auto_free(False)


class Synth:
    def __init__(self, 
                synth_name: str,
                sample_rate=44100,
                window_size = 2048,
                hop_size = 512
                ):
        self.config = AudioGraphConfig()
        self.config.sample_rate = sample_rate
        self.config.output_buffer_size = hop_size
        self.synth_name = synth_name
        self.window_size = window_size
        self.hop_size = hop_size
        self.fade_time = hop_size / sample_rate / 8
        self.connectGraph()
    def connectGraph(self):
        # intialize graph
        self.graph = AudioGraph(output_device=AudioOut_Dummy(2), start=False)
        # initialize buffers
        self.buffer = Buffer(1, self.hop_size)
        self.buf = Buffer(1, self.hop_size)
        # intialize graph
        if self.synth_name == 'DX71':
            self.synth = DX71(self.graph) 
        self.synth.play()
    def forward(self):
        # make a new recorder
        self.src_rec = BufferRecorder(self.buf, self.synth)
        self.graph.play(self.src_rec)
        self.graph.render_to_buffer(self.buffer)
        return self.buf.data[0,:]
    def resetParameters(self, new_parameters_names: list, new_parameters_values: list):
        for i, param_name in enumerate(new_parameters_names):
            self.synth.set_input(param_name, new_parameters_values[i]) 
    # def resetParameters(self, new_parameters: list):
    #     for i, param_name in enumerate(list(self.synth.inputs.keys())):
    #         self.synth.set_input(param_name, new_parameters[i]) 
    def fadeParameters(self, new_parameters: list, fade_time: float=None):
        if fade_time is None:
            fade_time = self.fade_time
        for i, param_name in enumerate(list(self.synth.inputs.keys())):
            current_p = self.synth.inputs[param_name].value
            p_fade = Line(current_p, new_parameters[i], fade_time)
            self.synth.set_input(param_name, p_fade) 
    def getInputs(self):
        return self.synth.inputs
    def resetGraph(self):
        if self.graph:
            self.graph.destroy()
        self.connectGraph()
    def close(self):
        self.graph.destroy()



if __name__ == "__main__":

    # parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--SAVE_FILEPATH', type=str, default='./synth/00_dataset',
                        help='path of where to save the soundfile')
    parser.add_argument('--SYNTH_PARAMETERS', type=str, default='0.5-0.5-0.5-0.5-0.5-0.5-0.5-0.5',
                        help='Granular parameters')
    parser.add_argument('--RECORDING_TIME', type=int, default=30,
                        help='recording time in seconds')
    parser.add_argument('--SAMPLE_RATE', type=int, default=44100,
                        help='sample rate')
    parser.add_argument('--WINDOW_SIZE', type=int, default=4096,
                        help='FFT window size')
    parser.add_argument('--HOP_SIZE', type=int, default=2048,
                        help='FFT hop size')
    args = parser.parse_args(sys.argv[1:])

    ## DEFINE SCRIPT PARAMETERS
    SAVE_FILEPATH = args.SAVE_FILEPATH
    SYNTH_PARAMETERS = args.SYNTH_PARAMETERS
    RECORDING_TIME = args.RECORDING_TIME
    sr = args.SAMPLE_RATE
    window_size = args.WINDOW_SIZE
    hop_size = args.HOP_SIZE

    synth_parameters_names = ['frequency', 'c0', 'c1', 'c2', 'lfo_rate', 'l0', 'l1', 'l2', 'gain']

    # RECORDING_TIME = 30 # recording time in seconds
    # sr, window_size, hop_size = 44100, 4096, 2048
    recording_time_samples = RECORDING_TIME * sr
    synth = Synth('DX71', sr, window_size, hop_size)
    N_params = len(synth.getInputs())
    # synth_parameters = np.random.rand(N_params).tolist()
    synth_parameters = SYNTH_PARAMETERS.split('-')
    synth_parameters = [float(sy) for sy in synth_parameters]
    synth_parameters.append(1)
    synth.resetParameters(synth_parameters_names, synth_parameters)

    STEPS = int(recording_time_samples / hop_size)
    src_array = np.zeros((hop_size*STEPS))
    # total = np.zeros((hop_size*STEPS))
    # rms_src = []
    # cent_src = []
    for n in range(STEPS):
        src_sound = synth.forward()
        # synth_parameters = np.random.rand(N_params).tolist()
        # synth.fadeParameters(synth_parameters)
        src_array[:-hop_size] = src_array[hop_size:] 
        src_array[-hop_size:] = src_sound[-hop_size:] 
        # rms_src.append(librosa.feature.rms(y=src_array[-hop_size*2:], frame_length=window_size, hop_length=hop_size)[0,-2])
        # cent_src.append(librosa.feature.spectral_centroid(y=src_array, sr=sr, n_fft=window_size, hop_length=hop_size)[0,-2])

    sf.write(f'{SAVE_FILEPATH}/{SYNTH_PARAMETERS}.wav', np.array(src_array), sr, subtype='PCM_24')
    # sf.write('total.wav', np.array(total), sr, subtype='PCM_24')

    # fig, ax = plt.subplots(1, figsize=(8, 4))
    # librosa.display.waveshow(y=src_array, sr=sr, x_axis='time', ax=ax, alpha=0.5)
    # ax.set_xlabel('time [s]')
    # ax.set_title(f'SRC_Theremin')
    # plt.show()

    # rms = librosa.feature.rms(y=src_array, frame_length=window_size, hop_length=hop_size)
    # plt.plot(rms[0], label='src')
    # plt.plot(np.array(rms_src), label='src_mean')
    # plt.legend()
    # plt.show()

    # cent = librosa.feature.spectral_centroid(y=src_array, sr=sr, n_fft=window_size, hop_length=hop_size)
    # plt.plot(cent[0], label='src')
    # plt.plot(np.array(cent_src), label='src_mean')
    # plt.legend()
    # plt.show()
