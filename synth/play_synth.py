from benjolin import Benjolin
from granular import Granular
import mido
from signalflow import *
import numpy as np
import time 

if __name__ == '__main__': 

    # MIDI INPUT
    MIDI_device_name = "Midi Fighter Twister" # substitute with the name of your MIDI device
    default_input = mido.open_input(MIDI_device_name)
    midi_port_output = mido.open_output(MIDI_device_name)

    # INITIALIZE AUDIO GRAPH
    sr = 44100
    window_size = 2048
    hop_size = 1024
    config = AudioGraphConfig()
    config.sample_rate = sr
    config.output_buffer_size = 256
    # config.input_device_name = "Scarlett 2i2 USB"
    config.input_device_name = "UltraLite-mk5"
    # config.output_device_name = "UltraLite-mk5"
    # config.output_device_name = "Scarlett 2i2 USB"
    # config.output_device_name = "External Headphones"
    config.output_device_name = "UltraLite-mk5"
    # config.output_device_name = "BlackHole 16ch"
    graph = AudioGraph(config)
    # synthesizer = Benjolin(graph)
    sample_path = "./samples/tibetan-ball.wav"
    synthesizer = Granular(sample_path)
    synthesizer.play()

    # INITIALIZE SYNTHESIS PARAMETERS
    N_params = len(synthesizer.inputs)
    synth_inputs = ['density', 'grain-duration', 'start-position', 'frequency',
                    'position_variance', 'duration_variance', 'rate_variance', 
                    'trigger_variance', 'gain']
    synth_parameters = np.zeros(N_params).tolist()
    fade_time = 0.005
    for i, param_name in enumerate(synth_inputs):
        current_p = synthesizer.inputs[param_name].value
        p_fade = Line(current_p, synth_parameters[i], fade_time)
        synthesizer.set_input(param_name, synth_parameters[i]) 
    synth_parameters[-1] = 0.8
    volume = 0.8
    for pp, param_value in enumerate(synth_parameters):
        midi_port_output.send(mido.Message('control_change', channel=0, control=int(pp), value=int(127*param_value), time=0))

    colors = [int(118 / N_params)*i for i in range(N_params)]
    for j in range(N_params):
        midi_port_output.send(mido.Message('control_change', channel=1, control=j, value=colors[j]+10, time=0))


    UPDATE_INTERVAL = hop_size / sr

    with mido.open_input(MIDI_device_name) as port:
        while True:
            for MIDImsg in port.iter_pending():
                if MIDImsg.is_cc(0):
                    synth_parameters[0] = MIDImsg.value / 128
                if MIDImsg.is_cc(1):
                    synth_parameters[1] = MIDImsg.value / 128
                if MIDImsg.is_cc(2):
                    synth_parameters[2] = MIDImsg.value / 128
                if MIDImsg.is_cc(3):
                    synth_parameters[3] = MIDImsg.value / 128
                if MIDImsg.is_cc(4):
                    synth_parameters[4] = MIDImsg.value / 128
                if MIDImsg.is_cc(5):
                    synth_parameters[5] = MIDImsg.value / 128
                if MIDImsg.is_cc(6):
                    synth_parameters[6] = MIDImsg.value / 128
                if MIDImsg.is_cc(7):
                    synth_parameters[7] = MIDImsg.value / 128
                if MIDImsg.is_cc(8):
                    synth_parameters[8] = MIDImsg.value / 128

            # UPDATE SYNTH PARAMETERS
            # print('-' * 40)
            for i, param_name in enumerate(synth_inputs):
                current_p = synthesizer.inputs[param_name].value
                p_fade = Line(current_p, synth_parameters[i], fade_time)
                synthesizer.set_input(param_name, p_fade)

            time.sleep(UPDATE_INTERVAL)
