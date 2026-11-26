from signalflow import *
import mido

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
        self.output = XOR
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
        gain = self.add_input("parameter-8", parameter_values[8])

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

        self.output = output
        self.set_auto_free(False)


if __name__ == '__main__': 
    
    # MIDI input
    MIDI_device_name = "Midi Fighter Twister" # substitute with the name of your MIDI device
    default_input = mido.open_input(MIDI_device_name)

    sr = 44100
    window_size = 2048
    hop_size = 1024
    config = AudioGraphConfig()
    config.sample_rate = sr
    config.output_buffer_size = 256
    config.output_device_name = "MacBook Pro Speakers"
    config.input_device_name = "MacBook Pro Microphone"
    graph = AudioGraph(config)
    
    # O1_tri = TriangleOscillator(frequency=0)
    # O2_pls = SquareOscillator(frequency=0)
    benjolin = Benjolin(graph)
    graph.play(benjolin)

    with mido.open_input(MIDI_device_name) as port:
        while True:
            for msg in port.iter_pending():
                # if msg.is_cc(0):
                #     O1_tri.frequency = MidiNoteToFrequency(msg.value)
                #     print(f"OSC1: {msg.value}")
                # if msg.is_cc(3):
                #     O2_pls.frequency = MidiNoteToFrequency(msg.value)
                #     print(f"OSC2: {msg.value}")
                
                if msg.is_cc(0):
                    benjolin.set_input("parameter-0", msg.value / 127)
                if msg.is_cc(1):
                    benjolin.set_input("parameter-2", msg.value / 127)
                if msg.is_cc(2):
                    benjolin.set_input("parameter-3", msg.value / 127)
                if msg.is_cc(3):
                    benjolin.set_input("parameter-1", msg.value / 127)
                if msg.is_cc(4):
                    benjolin.set_input("parameter-4", msg.value / 127)
                if msg.is_cc(5):
                    benjolin.set_input("parameter-5", msg.value / 127)
                if msg.is_cc(6):
                    benjolin.set_input("parameter-6", msg.value / 127)
                if msg.is_cc(7):
                    benjolin.set_input("parameter-7", msg.value / 127)
                if msg.is_cc(8):
                    benjolin.set_input("parameter-8", msg.value / 127)
