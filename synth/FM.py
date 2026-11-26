from signalflow import *
import time
import numpy as np
import random
import math

class FMOp (Patch):
    def __init__(self, f0, coarse, level, fm=None):
        """
        FM operator that follows the exponential output curve of the Yamaha DX7:
        https://sound.stackexchange.com/a/42979/33063
        """
        super().__init__()
        amplitude = ScaleLinExp(level, 0, 1, 0.0005, 1)
        frequency = f0 * coarse
        if fm is not None:
            frequency = frequency + (f0 * fm * 14)
        sine = SineOscillator(frequency)
        self.output = sine * amplitude

class FM(Patch):
    def __init__(self, parameter_values: list = [0,0,0,0,0,0,0,0,0]):
        super().__init__()

        frequency = self.add_input("frequency", parameter_values[0])
        c0 = self.add_input("parameter-1", parameter_values[1])
        l0 = self.add_input("parameter-2", parameter_values[2])
        c1 = self.add_input("parameter-3", parameter_values[3])
        l1 = self.add_input("parameter-4", parameter_values[4])
        c2 = self.add_input("parameter-5", parameter_values[5])
        l2 = self.add_input("parameter-6", parameter_values[6])
        gain = self.add_input("gain", parameter_values[8])

        frequency = ScaleLinExp(input=frequency, a=0, b=1, c=50, d=5000)
        c0 = ScaleLinLin(input=c0, a=0, b=1, c=0, d=10)
        l0 = ScaleLinLin(input=l0, a=0, b=1, c=0, d=1)
        c1 = ScaleLinLin(input=c1, a=0, b=1, c=0, d=10)
        l1 = ScaleLinLin(input=l1, a=0, b=1, c=0, d=1)
        c2 = ScaleLinLin(input=c2, a=0, b=1, c=0, d=10)
        l2 = ScaleLinLin(input=l2, a=0, b=1, c=0, d=1)
        # lfo = ScaleLinLin(input=lfo, a=0, b=1, c=0, d=0.05)

        # frequency = SineLFO(0.1, frequency + ((frequency * lfo) - lfo/2), frequency + ((frequency * lfo) + lfo/2))
        # crossfade = SineLFO(0.5)

        params = [[c0,l0], [c2,l2], [c1,l1]]
        op2 = FMOp(frequency, *params[2])
        op1 = FMOp(frequency, *params[1], fm=op2)
        op0 = FMOp(frequency, *params[0], fm=op1+op2)
        # filter
        output = Tanh(10 * (op0 + op1)) * gain

        self.output = output
        self.set_auto_free(False)

class EuclideanFM(Patch):
    def __init__(self, clock, parameter_values: list = [0,0,0,0,0,0,0,0]):
        super().__init__()

        self.clock = clock
        # self.cutoff = self.add_input("cutoff", parameter_values[0])
        # self.resonance = self.add_input("resonance", parameter_values[1])
        self.divider = self.add_input("divider", parameter_values[0])
        # self.sequence_length = self.add_input("sequence_length", parameter_values[1])
        # self.num_events = self.add_input("num_events", parameter_values[2])
        self.gain = self.add_input("gain", parameter_values[1])

        # self.cutoff = ScaleLinLin(input=self.cutoff, a=0, b=1, c=50, d=8000)
        # self.resonance = ScaleLinLin(input=self.resonance, a=0, b=1, c=0.96, d=0.99)
        self.divider = Round(ScaleLinLin(input=self.divider, a=0, b=1, c=2, d=8))
        # self.sequence_length = Round(ScaleLinLin(input=self.sequence_length, a=0, b=1, c=4, d=24))
        # self.num_events = Round(ScaleLinLin(input=self.num_events, a=0, b=1, c=4, d=8))
        # print(self.divider)
        # print(self.sequence_length)
        # print(self.num_events)
        # self.divider.poll(0.5)
        # self.sequence_length.poll(0.5)
        # self.num_events.poll(0.5)


        sequence = Sequence([ 60, 62, 64, 65, 67, 69, 71, 72 ], ClockDivider(self.clock, self.divider))
        frequency = MidiNoteToFrequency(sequence)
        output = TriangleOscillator(frequency)

        # self.eu = Euclidean(ClockDivider(self.clock, self.divider), self.sequence_length, self.num_events)
        # # output = SVFilter(self.eu, "low_pass", cutoff=self.cutoff, resonance=self.resonance)
        # output = self.eu

        # # define wavetables
        # wavetable_size = 4096
        # square = np.zeros(wavetable_size)
        # for n in range(1, 300, 2):
        #     square += np.sin(np.arange(wavetable_size) * n * np.pi * 2.0 / wavetable_size) / n
        # square_buf = Buffer([square])
        # saw = np.zeros(wavetable_size)
        # for n in range(1, 300):
        #     saw += np.sin(np.arange(wavetable_size) * n * np.pi * 2.0 / wavetable_size) / n
        # saw_buf = Buffer([saw])

        # buffer2D = Buffer2D([square_buf, saw_buf])
        # # frequency = SineLFO(0.1, 60, 61)
        # wavetable = Wavetable2D(buffer2D, frequency, SineLFO(0.5)) * 0.1
        # wavetable3 = Wavetable2D(buffer2D, frequency * 0.99, SineLFO(0.4)) * 0.1
        # wavetable2 = Wavetable2D(buffer2D, frequency * 0.999, SineLFO(0.6)) * 0.1
        # output = (wavetable + wavetable2 + wavetable3) / 3

        self.output = output * self.gain
        self.set_auto_free(False)



if __name__ == "__main__":

    # AUDIO GRAPH
    config = AudioGraphConfig()
    config.output_buffer_size = 256
    # config.output_device_name = "UltraLite-mk5"
    # config.input_device_name = "UltraLite-mk5"
    graph = AudioGraph(config=config, start=True)

    # GET SYNTH PROPERTIES
    # clock = Impulse(8)
    # synth = EuclideanFM(clock=clock, parameter_values = [0.5, 0.5, 0.5, 0.5])
    synth = FM()
    param_names = list(synth.inputs.keys())
    param_names.remove("gain")
    N_params = len(param_names)
    synth.play()
    synth.set_input("gain", 0.9) 

    # PLAYBACK PROPERTIES
    metro = 2
    random_metro = 1
    # PLAY
    while True:
        new_parameters = np.random.rand(N_params).tolist()
        print(new_parameters)
        for i, param_name in enumerate(param_names):
            current_p = synth.inputs[param_name].value
            p_fade = Line(current_p, new_parameters[i], metro)
            synth.set_input(param_name, p_fade) 
            time.sleep(metro + random.random() * random_metro)
    # graph.wait()
