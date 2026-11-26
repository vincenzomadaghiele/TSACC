import subprocess
import itertools
import numpy as np
from concurrent.futures import ThreadPoolExecutor

def task(args):
    print(f"Starting task {args}")
    subprocess.call(args.split(' '))
    return 

if __name__ == '__main__': 

    # CONFIG
    SAVE_FILEPATH = './8parGranular'
    RECORDING_TIME = 10
    sr = 44100
    window_size = 4096
    hop_size = 2048

    # COMPUTE ALL PARAMETER COMBINATIONS
    param_step_for_corpus_gen = 4
    N_synth_parameters = 8
    Benjolin_tot_parameters = 8
    elements = np.array(range(0, param_step_for_corpus_gen)) / param_step_for_corpus_gen * 0.85 + 0.1
    permutations = [p for p in itertools.product(elements, repeat=N_synth_parameters)] 
    ppp = []
    # for pp in permutations:
    for _ in range(10000):
        # pp = list(pp)
        pp = list(np.random.rand(8))
        for _ in range(Benjolin_tot_parameters - N_synth_parameters):
            pp.append(0)
        pp = np.clip(np.array(pp), a_min=0, a_max=1).tolist()
        ppp.append('-'.join([str(p)[:5] for p in pp]))
    print(len(permutations))
    permutations = ppp
    print(permutations[0])

    # permutations = ['0.8-0.8-0.8-0.8-0.8-0.2-0.2-0.2',
    #                 '0.8-0.8-0.8-0.8-0.8-0.8-0.8-0.8',
    #                 '0.3-0.3-0.8-0.8-0.8-0.2-0.2-0.2']

    # COMPUTE COMMANDS TO EXTRACT SOUND
    commands = []
    for params in permutations:
        command = f'python3 granular.py --SAVE_FILEPATH {SAVE_FILEPATH} --SYNTH_PARAMETERS {params} --RECORDING_TIME {RECORDING_TIME} --SAMPLE_RATE {sr} --WINDOW_SIZE {window_size} --HOP_SIZE {hop_size}'
        commands.append(command)

    # EXECUTE WITH MULTI-THREADING
    MAX_WORKERS = 5
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = list(executor.map(task, commands))
