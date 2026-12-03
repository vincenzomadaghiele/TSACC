# TSACC: a Timbre-Space Agent for Continuous Control of Synthesizers via Turn-Taking on Gesture Trajectories

TSACC (Timbre Space Agent for Continuous Control) is a music co-improvisation system in which control of a sound synthesizer is shared by a human musician and an artificial agent. The system is designed for turn-taking interactions, where both the human and the agent can control multiple parameters of the same synthesizer in alternation. The system relies on a timbre-based representation, learned in a preparatory offline stage, that links the synthesizer's parameter space to its sonic response through normalizing flows. This normalizing flows model provides a latent timbre space in which parameter trajectories correspond to perceptual changes in sound. The artificial agent is trained online during performance to generate timbre-space trajectories, as the human musician demonstrates examples of how the agent should respond to human-generated gestural variations of the synthesis parameters. 

<img src="https://github.com/vincenzomadaghiele/TSACC/blob/main/TSACC.jpeg" alt="drawing"  width="100%"/>


<!-- More information about the project is in the paper:
> Vincenzo Madaghiele, Stefano Fasciani, Tejaswinee Kelkar, Çagri Erdem.
> [**MAAL: a multi-agent autonomous live looper for improvised co-creation of musical structures**]().
> In _Proceedings of AI and Music Creativity Conference (AIMC) 2025_, 10-12 September 2025, Bruxelles (BE).
 -->

## Installation
Open a terminal and run the following instructions to install the dependencies:
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Train a normalizing flows model
1. Define a Synthesizer as a signalflow Patch and save it as ```synth/<synth-name>.py```, or choose one of the pre-defined synthesizers (Benjolin, Granular or FM). 

2. Make a dataset by extracting sound and parameter combinations from the synthesizer:
```
python3 synth/extract_audio.py
```

3. Train a normalizing flows model on the dataset of the corresponding synthesizer:
```
python3 01_normalizing_flows/flow_train.py
```

## Play with TSACC
TSACC relies on DJ Tech Tools MIDI Figther Twister. To work with other controllers one might implement soft takeover of parameters. To play with TSACC run:
```
python3 live.py
```

To train a BGM model on previously recorded data:
```
python3 train.py
```

To examine previously recorded data:
```
python3 stats.py
```
