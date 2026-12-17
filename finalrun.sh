#!/usr/bin/env bash
set -euo pipefail
cd $HOME/phys440/final

SEED=93



VENV_DIR=$HOME/phys440/task1/task1.venv


export UV_PROJECT_ENVIRONMENT=task1.venv
uv run finaltask1.py --csv /home/NateEmpire/phys440/task1/adhdata.csv --sampling-rate 128 --window-seconds 10 --vae-epochs 200 --number-generated 200 --latent-size 32 --seed "$SEED" --epochs 60 --channels Fp1 Fp2 F3 F4 Fz F7 F8 C3 C4 P3 P4 T7 T8 P7 P8 Cz Pz


#channels used here:
#Frontal: Fp1 Fp2 F3 F4 Fz F7 F8
#all but frontal: C3 C4 P3 P4 O1 O2 T7 T8 P7 P8 Cz Pz

#Centralparietal lobe: P3 Pz P4 P7 P8 C3 Cz C4
#all but centralparietal: Fp1 Fp2 F3 F4 Fz F7 F8 T7 T8 O1 O2
#temporal: T7 T8
#occipital: O1 O2
#gpuid = ${1:-0}


#make executable --> chmod +x run.sh (for linux idk for mac...)
#inputs added to end: (only need csv and sampling rate really --> given from data)
#usage: task1.py [-h] [--csv CSV]
#		 [--sampling-rate SAMPLING_RATE]
#                [--window-seconds WINDOW_SECONDS]
#		 [--epochs EPOCHS]
#                [--vae-epochs VAE_EPOCHS]
#		 [--batch-size BATCH_SIZE]
#                [--number-generated NUMBER_GENERATED]
#                [--latent-size LATENT_SIZE]
#		 [--output OUTPUT]
#		 [--channels channels]
#sampling rate is 128 Hz according to data
#csv can be changed but will need to be modified depending on data type --> defaults to adhdata.csv
#window-seconds: duration for each EEG window in seconds --> defaults to 10
#epochs: #training epochs for the classifier --> defaults to 30
#vae-epochs: #training epochs for the VAE generator --> defaults to 50
#batch-size: batch size for pytorch data loaders --> defaults to 16
#(batch size is the size of the subset of training data processed in one iteration) --> working in smaller chunks
#number-generated: #new/syntheic EEG windows to generate (defaults to 100)
#latent-size: dimension size of the VAE latent space (size for hidden parameters for training data) --> defaults to 32
#output: just the directory for where you want outputs to go (results, models,plots,etc) --> defaults to "results"
#channels: single spaced channel inputs (ex only frontal: Fp1 Fp2 F3 F4 F7 Fz F8)
#--> default:  Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fz Cz Pz
#running on Linux :) :
#	./run.sh


#using adhd data and see what activated layers show, then train a model off those activations --> test ecoder and get activations then run main model with activations of all encoders --> adhd or not
