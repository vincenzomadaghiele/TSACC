import argparse
import sys
from signalflow import *
import numpy as np
import soundfile as sf
import os
import matplotlib.pyplot as plt
# import librosa

class Rungler(Patch):
    def __init__(self, PULSE1, PULSE2, graph):
        super().__init__()
        sh1, sh2, sh3, sh4, sh5, sh6, sh7, sh8 = 0, 0, 0, 0, 0, 0, 0, 0

        buf = Buffer(1, 44100)
        buf_reader = FeedbackBufferReader(buf)
        
        ## RUNGLER
        XOR = Pow(a=Clip(GreaterThan(a=PULSE1, b=0.5), min=0, max=1.0), b=buf_reader)
        clock = GreaterThan(a=PULSE2, b=0)
        sh1 = SampleAndHold(input=XOR, clock=clock)
        sh2 = SampleAndHold(input=sh1, clock=clock)
        sh3 = SampleAndHold(input=sh2, clock=clock)
        sh4 = SampleAndHold(input=sh3, clock=clock)
        sh5 = SampleAndHold(input=sh4, clock=clock)
        sh6 = SampleAndHold(input=sh5, clock=clock)
        sh7 = SampleAndHold(input=sh6, clock=clock)
        sh8 = SampleAndHold(input=sh7, clock=clock)
        graph.add_node(FeedbackBufferWriter(buf, sh8, 0.05))
        RUNGLER = (sh6/8) + (sh7/4) + (sh8/2)
        self.output = RUNGLER
        self.set_auto_free(False)


class Benjolin(Patch):
    def __init__(self, graph: AudioGraph, parameter_values: list = [0,0,0,0,0,0,0,0,0]):
        super().__init__()

        FRQ01 = self.add_input("parameter-0", parameter_values[0])
        FRQ02 = self.add_input("parameter-1", parameter_values[1])
        RUN01 = self.add_input("parameter-2", parameter_values[2])
        RUN02 = self.add_input("parameter-3", parameter_values[3])
        FIL_FRQ = self.add_input("parameter-4", parameter_values[4])
        FIL_RES = self.add_input("parameter-5", parameter_values[5])
        FIL_RUN = self.add_input("parameter-6", parameter_values[6])
        FIL_SWP = self.add_input("parameter-7", parameter_values[7])
        gain = self.add_input("gain", parameter_values[8])

        ## PARAMETERS
        FRQ01 = ScaleLinLin(input=FRQ01, a=0, b=1, c=0, d=127)
        FRQ02 = ScaleLinLin(input=FRQ02, a=0, b=1, c=0, d=127)
        RUN01 = ScaleLinLin(input=RUN01, a=0, b=1, c=0, d=127)
        RUN02 = ScaleLinLin(input=RUN02, a=0, b=1, c=0, d=127)
        FIL_FRQ = ScaleLinLin(input=FIL_FRQ, a=0, b=1, c=0, d=127)
        FIL_RES = ScaleLinLin(input=FIL_RES, a=0, b=1, c=0, d=127)
        FIL_RUN = ScaleLinLin(input=FIL_RUN, a=0, b=1, c=0, d=127)
        FIL_SWP = ScaleLinLin(input=FIL_SWP, a=0, b=1, c=0, d=127)

        buf_pulse01 = Buffer(1, graph.output_buffer_size)
        buf_pulse02 = Buffer(1, graph.output_buffer_size)
        
        buf_pulse01_reader = FeedbackBufferReader(buf_pulse01)
        buf_pulse02_reader = FeedbackBufferReader(buf_pulse02)
        RUNGLER = Rungler(buf_pulse01_reader, buf_pulse02_reader, graph)

        ## OSCILLATOR 1
        O1 = ScaleLinLin(input=FRQ01, a=0, b=127, c=-61, d=80) + RUNGLER * (RUN01 / 2)
        O1 = MidiNoteToFrequency(a=Clip(input=O1, min=-60, max=127))
        O1_tri = TriangleOscillator(frequency=O1)
        O1_pls = SquareOscillator(frequency=O1)
        graph.add_node(FeedbackBufferWriter(buf_pulse01, O1_pls, graph.output_buffer_size / graph.sample_rate))

        ## OSCILLATOR 2
        O2 = ScaleLinLin(input=FRQ02, a=0, b=127, c=-59, d=80) + RUNGLER * (RUN02 / 2)
        O2 = MidiNoteToFrequency(a=Clip(input=O2, min=-60, max=127))
        O2_tri = TriangleOscillator(frequency=O2)
        O2_pls = SquareOscillator(frequency=O2)
        graph.add_node(FeedbackBufferWriter(buf_pulse02, O2_pls, graph.output_buffer_size / graph.sample_rate))

        PWM = GreaterThan(a=O1_tri, b=O2_tri)
        output = (RUNGLER + PWM) * 0.5

        ## FILTER
        filter_f0 = FIL_FRQ + (FIL_RUN * RUNGLER) + (FIL_SWP * O2_tri)
        filter_f0 = MidiNoteToFrequency(a = Clip(input=filter_f0, min=0, max=127))
        filter_res = ScaleLinLin(input=FIL_RES, a=0, b=127, c=0.1, d=0.9)
        filter_out = SVFilter(input=output, filter_type='low_pass', cutoff=filter_f0, resonance=filter_res)
        output = filter_out * ScaleLinLin(input=FIL_RES, a=0, b=127, c=2, d=12)
        output = SVFilter(input=output, filter_type='high_pass', cutoff=10, resonance=0.0)
        output = Compressor(input=output, threshold=0.2, ratio=4, attack_time=0.01, release_time=0.1)
        output = output * gain

        self.output = [output, output]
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
		if self.synth_name == 'Benjolin':
			self.synth = Benjolin(self.graph) 
		self.synth.play()
	def forward(self):
		# make a new recorder
		self.src_rec = BufferRecorder(self.buf, self.synth)
		self.graph.play(self.src_rec)
		self.graph.render_to_buffer(self.buffer)
		return self.buf.data[0,:]
	def resetParameters(self, new_parameters: list):
		for i, param_name in enumerate(list(self.synth.inputs.keys())):
			self.synth.set_input(param_name, new_parameters[i]) 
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
	parser.add_argument('--SAVE_FILEPATH', type=str, default='./00_dataset',
						help='path of where to save the soundfile')
	parser.add_argument('--SYNTH_PARAMETERS', type=str, default='0.1-0.1-0.1-0.1-0.1-0.1-0.1-0.1',
						help='Benjolin parameters')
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



	# RECORDING_TIME = 30 # recording time in seconds
	# sr, window_size, hop_size = 44100, 4096, 2048
	recording_time_samples = RECORDING_TIME * sr
	synth = Synth('Benjolin', sr, window_size, hop_size)
	N_params = len(synth.getInputs())
	# synth_parameters = np.random.rand(N_params).tolist()
	synth_parameters = SYNTH_PARAMETERS.split('-')
	synth_parameters = [float(sy) for sy in synth_parameters]
	synth_parameters.append(1)
	synth.resetParameters(synth_parameters)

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
