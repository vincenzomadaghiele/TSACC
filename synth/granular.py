import argparse
import sys
from signalflow import *
import numpy as np
import soundfile as sf
import os
import matplotlib.pyplot as plt
# import librosa


# class Granular(Patch):
#     def __init__(self, parameter_values: list = [0,0,0,0,0,0,0,0,0]):
#         super().__init__()

#         frequency = self.add_input("frequency", parameter_values[0])
#         duration = self.add_input("grain-duration", parameter_values[1])
#         position = self.add_input("start-position", parameter_values[2])
#         rate = self.add_input("rate", parameter_values[3])
#         position_variance = self.add_input("position_variance", parameter_values[4])
#         duration_variance = self.add_input("duration_variance", parameter_values[5])
#         rate_variance = self.add_input("rate_variance", parameter_values[6])
#         trigger_variance = self.add_input("trigger_variance", parameter_values[7])
#         gain = self.add_input("gain", parameter_values[8])
#         # A = self.add_input(f"A", parameter_values[7])
#         # D = self.add_input(f"D", parameter_values[8])
#         # S = self.add_input(f"S", parameter_values[9])
#         # R = self.add_input(f"R", parameter_values[10])
#         # gate = self.add_input("gate", 1.0)

#         # scaling parameters
#         # buf = Buffer("synth/samples/bowed-guitar.wav")
#         buf = Buffer("samples/tibetan-ball.wav")
#         frequency = ScaleLinExp(input=frequency, a=0, b=1, c=1, d=50)
#         duration = ScaleLinExp(input=duration, a=0, b=1, c=0.1, d=2)
#         position = ScaleLinLin(input=position, a=0, b=1, c=0, d=buf.duration)
#         rate = ScaleLinExp(input=rate, a=0, b=1, c=0.3, d=4)
#         position_variance = ScaleLinLin(input=position_variance, a=0, b=1, c=0, d=int(buf.duration/2))
#         duration_variance = ScaleLinLin(input=duration_variance, a=0, b=1, c=0, d=1)
#         rate_variance = ScaleLinLin(input=rate_variance, a=0, b=1, c=0, d=2)
#         trigger_variance = ScaleLinLin(input=trigger_variance, a=0, b=1, c=0, d=1)
#         # A = ScaleLinLin(input=A, a=0, b=1, c=0.001, d=0.1)
#         # D = ScaleLinLin(input=D, a=0, b=1, c=0.01, d=0.3)
#         # S = ScaleLinLin(input=S, a=0, b=1, c=0.5, d=3)
#         # R = ScaleLinLin(input=R, a=0, b=1, c=0.6, d=2)

#         # define synthesizer
#         # env = ADSREnvelope(A, D, S, R, gate=gate)
#         # clock = Impulse(frequency=frequency)
#         grain_frequency = WhiteNoise(frequency=frequency, min=frequency-frequency*trigger_variance, max=frequency+frequency*trigger_variance)
#         # clock = RandomImpulse(grain_frequency)
#         clock = Impulse(frequency=grain_frequency)
#         granulator = Granulator(buffer = buf,
#                                 clock = clock,
#                                 pan = -1,
#                                 amplitude = 1.0,
#                                 pos = position + RandomUniform(-1*position_variance, position_variance, clock=clock),
#                                 rate = rate + RandomUniform(-1*rate_variance, rate_variance, clock=clock),
#                                 duration = duration + RandomUniform(-1*duration_variance, duration_variance, clock=clock),
#                                 max_grains = 2048,
#                                 wrap = True)
#         granulator.set_buffer("envelope", EnvelopeBuffer("triangle"))
#         output = granulator * gain #+ clock

#         self.output = output
#         self.set_auto_free(False)


class Granular(Patch):
    def __init__(self, base_pitch_hz: float = None, 
                 parameter_values: list = [0,0,0,0,0,0,0,0,0]):
        super().__init__()

        density = self.add_input("density", parameter_values[0])
        duration = self.add_input("grain-duration", parameter_values[1])
        position = self.add_input("start-position", parameter_values[2])
        rate = self.add_input("frequency", parameter_values[3]) # in Hz
        position_variance = self.add_input("position_variance", parameter_values[4])
        duration_variance = self.add_input("duration_variance", parameter_values[5])
        rate_variance = self.add_input("rate_variance", parameter_values[6])
        trigger_variance = self.add_input("trigger_variance", parameter_values[7])
        gain = self.add_input("gain", parameter_values[8])

        # scale parameters
        buf = Buffer("./synth/samples/tibetan-ball_short.wav")
        rate = Clip(ScaleLinExp(input=rate, a=0, b=1, c=200, d=5000), 200, 5000)
        density = Clip(ScaleLinExp(input=density, a=0, b=1, c=1, d=200), 1, 200)
        duration = Clip(ScaleLinExp(input=duration, a=0, b=1, c=0.1, d=2), 0.1, 2)
        position = Clip(ScaleLinLin(input=position, a=0, b=1, c=0, d=int(buf.duration - (buf.duration/2))), 0, int(buf.duration - (buf.duration/2)))
        position_variance = Clip(ScaleLinLin(input=position_variance, a=0, b=1, c=0, d=int(buf.duration/4)), 0, int(buf.duration/4))
        duration_variance = Clip(ScaleLinLin(input=duration_variance, a=0, b=1, c=0, d=1), 0, 1)
        rate_variance = Clip(ScaleLinLin(input=rate_variance, a=0, b=1, c=0, d=0.1), 0, 0.1)
        trigger_variance = Clip(ScaleLinLin(input=trigger_variance, a=0, b=1, c=0, d=1), 0, 1)

        # define synthesizer
        grain_frequency = WhiteNoise(frequency=density, min=density-density*trigger_variance, max=density+density*trigger_variance)
        grain_frequency.set_seed(666)

        base_pitch_hz = 388
        if base_pitch_hz:
            rate = rate / base_pitch_hz # rate [50-11050]
        else:
            rate = ScaleLinExp(input=rate, a=0, b=1, c=0.3, d=4)
        clock = Impulse(frequency=grain_frequency) #* env
        granulator = Granulator(buffer = buf,
                                clock = clock,
                                pan = -1,
                                amplitude = 1.0,
                                pos = position + RandomUniform(-1*position_variance, position_variance, clock=clock),
                                rate = rate + RandomUniform(-1*rate_variance, rate_variance, clock=clock),
                                duration = duration + RandomUniform(-1*duration_variance, duration_variance, clock=clock),
                                max_grains = 32,
                                wrap = True)
        granulator.set_buffer("envelope", EnvelopeBuffer("triangle"))
        output = Tanh(granulator) * gain
        # output = [output, output]

        # forward
        self.set_output(output)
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
        if self.synth_name == 'Granular':
            # sample_path = "./samples/tibetan-ball.wav"
            self.synth = Granular() 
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

    synth_parameters_names = ['density', 'grain-duration', 'start-position', 'frequency',
                              'position_variance', 'duration_variance', 'rate_variance', 
                              'trigger_variance', 'gain']

    # RECORDING_TIME = 30 # recording time in seconds
    # sr, window_size, hop_size = 44100, 4096, 2048
    recording_time_samples = RECORDING_TIME * sr
    synth = Synth('Granular', sr, window_size, hop_size)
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
