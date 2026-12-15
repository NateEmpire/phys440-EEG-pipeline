
#!/usr/bin/env python3

#---------------
#EEG ADHD CLASSIFICATION + SYNTHETIC EEG GENERATION
#---------------
#i know i can put notes in "" but i cant change it from green and i hate that

#Input CSV columns:
   # Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2,
   # F7, F8, T7, T8, P7, P8, Fz, Cz, Pz,
   # Class, ID

#Labels:
	#Control = 0
	#ADHD    = 1

#The CSV contains consecutive time points, so the program
#splits each subject's recording into fixed-length windows.

#Outputs:
#    results/adhd_classifier.pt
#    results/adhd_vae.pt
#    results/synthetic_adhd_eeg.npy
#    results/features.csv
#    results/test_predictions.csv
#    results/eeg_comparison.png

#INPUTS REQUIRED TO RUN in ./run.sh

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from scipy.signal import find_peaks, welch

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
#---------------
#1) configuring the system --> adding randomness for pytorch and labelling data
#---------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
#setting my ndvidia device (only 1 on my pc)

DEFAULT_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4",
    "P3", "P4", "O1", "O2", "F7", "F8",
    "T7", "T8", "P7", "P8", "Fz", "Cz", "Pz",
]
#the one data set so far uses 19 channels

LABEL_MAP = {
    "CONTROL": 0,
    "ADHD": 1,
}
#manually labelling the data for the learning model

print("PyTorch device:", DEVICE)
#just to ensure you're using the right thing, try not to use cpu

#--------
# 2) reading the csv, needed converter since the data is not in csv format, mostly checking if the right shape and error checks
#--------

def load_csv_windows(filename,sampling_rate,window_seconds, channels):
#
#    reading the continuous raw csv data
#    and turning it into fixed-length windows --> 10seconds? to be changed/added when running
#
#    Each output window has shape:
#        (channels, time_points)
#
#    The final dataset has shape:
#        (windows, channels, time_points)
#
#    Rows within each subject are kept in their existing order.
#   A window never crosses a subject boundary.
#

    print("\nReading CSV:", filename)
    print("Selected channels:", channels)
    # Read only the required columns.
    required_columns = channels + ["Class", "ID"]

    df = pd.read_csv(filename,usecols=lambda column: column in required_columns,)

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing CSV columns: {missing_columns}")

    text_labels = (df["Class"].astype(str).str.strip().str.upper())
    unknown_labels = sorted( set(text_labels.unique()) - set(LABEL_MAP))

    if unknown_labels:
        raise ValueError(f"Unexpected Class values: {unknown_labels}. " "Expected ADHD and Control.")

    df["label"] = text_labels.map(LABEL_MAP)

    if df["ID"].isna().any():
        raise ValueError("Some rows have a missing subject ID.")
    #--------
    # Converting EEG channels to numeric values
    #--------
    for channel in channels:
        df[channel] = pd.to_numeric(df[channel],errors="coerce")

    if df[channels].isna().any().any():
        raise ValueError("Some EEG values are missing or not valid/numeric")

    if not np.isfinite(df[channels].to_numpy(dtype=np.float32)).all():
        raise ValueError("EEG contains infinite or invalid values.")

    if sampling_rate <= 0 or window_seconds <= 0:
        raise ValueError("Sampling rate and window duration must be positive.")

    samples_per_window = int(round(sampling_rate * window_seconds))
	#actual important variable amidst the mess of error checks, calculates how many rows/time-steps belong to a single window based on sampling frequency
    if samples_per_window < 64:
        raise ValueError("Window contains fewer than 64 samples.""Increase duration or chec sampling rate.")

    # -----------------------
    # Segment recordings separately for each subject.
    # -----------------------

    windows = []
    labels = []
    subject_ids = []

    subject_labels = {}

    # sort=False preserves the order in which subjects first
    # occur. Within each group, original row order is preserved.
    for subject_id, group in df.groupby("ID", sort=False):
	#essentially grouping data by ID
	#for loop but looping through the ID numbers independently so never mixing
        subject_label_values = group["label"].unique()

        if len(subject_label_values) != 1:
            raise ValueError(f"Subject {subject_id} has inconsistent labels.")

        subject_label = int(subject_label_values[0])
        subject_labels[subject_id] = subject_label

        signal = group[channels].to_numpy(dtype=np.float32)

        number_samples = len(signal)

        number_windows = (number_samples // samples_per_window)

        if number_windows == 0:
            print(
                f"Warning: skipping subject {subject_id}; "
                "recording is shorter than one window (check window-seconds?)."
            )
            continue

        # Incomplete trailing samples are discarded.
        usable_samples = (number_windows * samples_per_window)

        signal = signal[:usable_samples]

	#how we have our data rn:
        # (windows, samples, channels)
        signal = signal.reshape(number_windows,samples_per_window,len(channels))

        # PyTorch Conv1d expects a specific order so we reshpae and transpose data and append to set
        # need -> (windows, channels, samples) so we transpose/reshape
        signal = np.transpose(signal,(0, 2, 1))

        for window in signal:
            windows.append(window)
            labels.append(subject_label)
            subject_ids.append(str(subject_id))

    if not windows:
        raise ValueError("No complete EEG windows were created.")
	#np.stack to join the sequence of arrays allong a new axis --> combining the different arrays in windows into 1 numpy array
    eeg = np.stack(windows).astype(np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    subject_ids = np.asarray(subject_ids, dtype=str)

    print("\nDATA SUMMARY")
    print("------------")
    print("Subjects in CSV:", df["ID"].nunique())
    print("EEG channels:", len(channels))
    print("Sampling rate:", sampling_rate, "Hz")
    print("Window duration:", window_seconds, "seconds")
    print("Samples per window:", samples_per_window)
    print("EEG array shape:", eeg.shape)
    print("Control windows:", np.sum(labels == 0))
    print("ADHD windows:", np.sum(labels == 1))

    # Confirmin that the subjects used in the window dataset
    # keep one consistent label
    for subject_id in np.unique(subject_ids):
        subject_window_labels = np.unique(labels[subject_ids == subject_id])
        if len(subject_window_labels) != 1:
            raise ValueError(f"Inconsistent window labels for {subject_id}")

    return eeg, labels, subject_ids


#--------------------=
# 3. Raw EEG normalization for the CNN and VAE
#---------------------

def normalize_eeg(eeg):
#    Standardizes each window and channel over time:
#
#       z(t) = (x(t) - mean(x)) / std(x)
#
#    doing this so it looks at waveform shape rather than absolute
#    voltage level.
#
#    The original EEG data is not overwritten here. The norm
#    is used for the raw learning nn branches later on.


    means = eeg.mean(axis=2, keepdims=True)
    stds = eeg.std(axis=2, keepdims=True)

    stds = np.maximum(stds, 1e-8)
	#prevents a division by 0 --> i dont think this will be an issue, none of the data just starts to flatline

    return ((eeg - means) / stds).astype(np.float32)
#applying the Z-score norm --> model can evaluate relative shape fluctuations rather than absolute mirovolt variations

# ----------------
# 4. defining and extracting key features like mean,slope,std,etc
# -----------------

#the LIST right now has 27 statistical/spectral metrics included DO MOVE ABOVE BECAUSE WHY HERE???
FEATURE_NAMES = [
    "mean",
    "std",
    "rms",
    "minimum",
    "maximum",
    "range",
    "median",
    "mean_absolute_slope",
    "slope_std",
    "maximum_positive_slope",
    "maximum_negative_slope",
    "zero_crossing_rate",
    "peak_count_per_second",
    "mean_peak_prominence",
    "mean_peak_distance_seconds",
    "delta_power",
    "theta_power",
    "alpha_power",
    "beta_power",
    "gamma_power",
    "delta_relative_power",
    "theta_relative_power",
    "alpha_relative_power",
    "beta_relative_power",
    "gamma_relative_power",
    "dominant_frequency",
    "spectral_entropy",
]


def extract_features(eeg, sampling_rate):
#
#    Input:
#        eeg: (windows, channels, samples)
#
#    Output:
#        (windows, channels * 27) feature matrix.
#
#    Measurements are calculated separately for each channel
#    and concatenated into one feature vector per window.
#
#    This function uses the original signal amplitudes, not
#    the normalized CNN input.
#

    nyquist = sampling_rate / 2
#nyquist is the max frequency we can take without distortion --> google limit for digital signal processing

    bands = [
        ("delta", 0.5, 4.0),
        ("theta", 4.0, 8.0),
        ("alpha", 8.0, 13.0),
        ("beta", 13.0, 30.0),
        ("gamma", 30.0, min(80.0, nyquist)),
    ]
#defining standard frequency band bounds (Delta: 0.5-4Hz, theta: 4-8 Hz, alpha: 8-13 Hz, beta: 13-30 Hz, gamma: 30-80hz or the nyquist limit
#working in bands to help look at overall structure/patterns
#--> not sure how this would do without bands and exact frequencies?

    all_rows = []

    for window in eeg:

        row = []

        for x in window:

            #Amplitude statistics
            mean = np.mean(x)
            std = np.std(x)
            rms = np.sqrt(np.mean(x ** 2))

            minimum = np.min(x)
            maximum = np.max(x)
            signal_range = maximum - minimum
            median = np.median(x)

            # Slopes between adjacent samples.
            # Units --> signal amplitude per sample.
            slopes = np.diff(x)
		#calculating difference between adjacent time points to measure wave sharpness

            mean_abs_slope = np.mean(np.abs(slopes))
            slope_std = np.std(slopes)
            max_positive_slope = np.max(slopes)
            max_negative_slope = np.min(slopes)

            # Zero-crossing rate (how often the sign changes
            zero_crossings = np.sum(np.diff(np.signbit(x)))

            zero_crossing_rate = (zero_crossings / max(len(x) - 1, 1))

            # Peak detection --> prominence is how distinct that peak is compared to its surroundings
	    #using scipy.find_peaks --> scans signal to locate local peaks based on prominence and min distance
            peaks, properties = find_peaks(
		x,prominence=max(0.5 * std, 1e-12),
                distance=max(1,int(0.02 * sampling_rate),
                ),
            )

            duration_seconds = len(x) / sampling_rate
            peak_count_per_second = (len(peaks) / duration_seconds)

            if len(peaks) > 0:
                mean_peak_prominence = np.mean(properties["prominences"])
            else:
                mean_peak_prominence = 0.0

            if len(peaks) > 1:
                mean_peak_distance_seconds = (np.mean(np.diff(peaks)) / sampling_rate)
            else:
                mean_peak_distance_seconds = 0.0

            #Welch power spectral density --> calculating power across our frequency bands
		#used to measure frequency distribution
		#(delta theta alpha beta and gamma defined before), also finding dominant frequencies and spectral entropy ;) in the next part
            frequencies, psd = welch(x,fs=sampling_rate,nperseg=min(len(x),max(32, int(sampling_rate * 2))))

            band_powers = []

            for name, low, high in bands:

                mask = ((frequencies >= low) & (frequencies < high))

                if high > low and np.sum(mask) >= 2:
			#np.trapezoid integrates the area under the power spectral desnity curve inside each band --> to calculate absolute band power
                    power = np.trapezoid(psd[mask],frequencies[mask])
                else:
                    power = 0.0

                band_powers.append(float(power))

            band_powers = np.asarray(band_powers,dtype=np.float64)
            total_power = np.sum(band_powers) + 1e-12
            relative_powers = band_powers / total_power

            #Dominant frequency and spectral entropy
		#to check if valid, just checking if in band frequencies, i could of course change this to pull from actual variables
            valid = ((frequencies >= 0.5) & (frequencies <= min(80.0, nyquist)))

            f = frequencies[valid]
            p = psd[valid]

            if len(p) > 0 and np.sum(p) > 0:
                dominant_frequency = float(f[np.argmax(p)])
                probability = p / np.sum(p)
                spectral_entropy = -np.sum(probability* np.log(probability + 1e-12))
#computing spectral entropy to measure signal complexity/irregularity 
# /= -> spectral entropy / np.log(max(len(prob...)
#https://www.numberanalytics.com/blog/spectral-entropy-deep-dive-time-frequency-analysis
                spectral_entropy /= np.log(max(len(probability), 2))
            else:
                dominant_frequency = 0.0
                spectral_entropy = 0.0

            channel_features = [
                mean,
                std,
                rms,
                minimum,
                maximum,
                signal_range,
                median,
                mean_abs_slope,
                slope_std,
                max_positive_slope,
                max_negative_slope,
                zero_crossing_rate,
                peak_count_per_second,
                mean_peak_prominence,
                mean_peak_distance_seconds,
                *band_powers.tolist(),
                *relative_powers.tolist(),
                dominant_frequency,
                spectral_entropy,
            ]

            row.extend(channel_features)

        all_rows.append(row)

    return np.asarray(all_rows, dtype=np.float32)


#---------------------
# 5. splitting trainning
#---------------------
def split_by_subject(labels, subject_ids, seed):
#
#    Creates three distinct groups of subjects:
#
#       60% training
#       20% validation
#       20% test
#
#    Exact percentages can vary because whole subjects must
#    remain together
#
#    Validation selects the best training epoch
#    Test data is reserved for final evaluation
#

    # each subject must have only one class label
    subject_table = {}

    for subject, label in zip(subject_ids, labels):

        if subject in subject_table:
            if subject_table[subject] != int(label):
                raise ValueError(f"Subject {subject} has multiple labels.")
        else:
            subject_table[subject] = int(label)

    if len(subject_table) < 10:
        raise ValueError("Very few independent subjects are available.")

    # First reserve a test group
	#scipy.GroupShuffleSplit(...) splitter that groups data by ID, set rn to 300 different random shuffling configurations
	#here allocating 60% to training, 20% to validation, and 20% to test sets
	#the seed ensures randomization for everytime the script runs --> we defined seed earlier to reproduce data
    test_splitter = GroupShuffleSplit(n_splits=300,test_size=0.20,random_state=seed)
	#init a tracking variable to hold the index split once shuffle is made
    selected = None
	#creating an array of zeros matching the total #windows --> groupshufflesplit requires an array of input features as its first argument to know how many samples exist, tho it doesnt actually use this
    dummy_x = np.zeros(len(labels))
	#looping through generated splts --> ensuring all data with same ID stay togehter
    for trainval_idx, test_idx in test_splitter.split(dummy_x,labels,groups=subject_ids):

#just verifying we have both types of data --> not just adhd, or just control
        if (len(np.unique(labels[trainval_idx])) == 2 and len(np.unique(labels[test_idx])) == 2):
            selected = (trainval_idx, test_idx)
            break

    if selected is None:
        raise ValueError("Unable to create a test group containing both classes")

#returns: trainval_idx --> indices for combined training and validation subjects
#test_idx --> indices for test subjects
#if something valid is found --> saved in "selected"
    trainval_idx, test_idx = selected

    # Split the remaining subjects into a validation group
	#takes the remaining 80% and splits again --> ~25% of this set = 20% of total dataset
	#also seed+1 to randomize differently than last test set
    validation_splitter = GroupShuffleSplit(
        n_splits=300,
        test_size=0.25,
        random_state=seed + 1,
    )

    selected = None

#validation_splitter.split --> runs the split only on the remaining training/validation pool
    for train_idx_local, val_idx_local in (
        validation_splitter.split(
            dummy_x[trainval_idx],
            labels[trainval_idx],
            groups=subject_ids[trainval_idx],
        )
    ):

        train_idx = trainval_idx[train_idx_local]
        val_idx = trainval_idx[val_idx_local]

        if (
            len(np.unique(labels[train_idx])) == 2
            and len(np.unique(labels[val_idx])) == 2
        ):
            selected = (train_idx, val_idx, test_idx)
            break

    if selected is None:
        raise ValueError("Unable to create proper groups with both classes, check number in each")

    train_idx, val_idx, test_idx = selected

    # Assert that no subject crosses a split, checking if the splitting worked
    train_subjects = set(subject_ids[train_idx])
    val_subjects = set(subject_ids[val_idx])
    test_subjects = set(subject_ids[test_idx])

#checking that no data is shared across sets
    assert train_subjects.isdisjoint(val_subjects)
	#none in training set appears in validation set
    assert train_subjects.isdisjoint(test_subjects)
	#none in training set appears in test set
    assert val_subjects.isdisjoint(test_subjects)
	#none in validation set appears in test set

    print("\nSUBJECT SPLIT")
    print("-------------")

    for name, indices in [
        ("Training", train_idx),
        ("Validation", val_idx),
        ("Test", test_idx),
    ]:

        print(
            f"{name}: {len(indices)} windows, "
            f"{len(np.unique(subject_ids[indices]))} subjects, "
            f"{np.sum(labels[indices] == 0)} control windows, "
            f"{np.sum(labels[indices] == 1)} ADHD windows"
        )

    return train_idx, val_idx, test_idx


#------------------
# 6. PYTORCH DATASET
#------------------

class EEGDataset(Dataset):
#    std pytorch dataset container --> combinding tensors together
#    Stores three items for each window:
#
#        raw EEG
#        features
#        target label (0 or 1 for ADHD or CONTROL)
#

    def __init__(self, eeg, features, labels):

        self.eeg = torch.tensor(eeg, dtype=torch.float32)
        self.features = torch.tensor(features, dtype=torch.float32)

        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return (self.eeg[index],self.features[index],self.labels[index])


#-----------------------------
# 7. CNN: learning patterns directly from EEG data
#------------------------------
class EEGCNN(nn.Module):
#    3-layer 1D convolutional netword (conv1d, BatchNorm1d, ReLU, MaxPool1d)
#	--> extracts hierachical spatial-temporal patterns from raw EEG windows (multi-channeld in this set)
#    Conv1d filters slide along time and learn waveform patterns.
#
#    The network does not need manually labelled peaks.
#    Its filters and later representations are learned from data.
#

    def __init__(self, channels):

        super().__init__()

        self.network = nn.Sequential(

            nn.Conv1d( #takes in the 19 channels and applies 32 independent convolutional filters --> computes the wieghted cross-correlation across time
                channels, 32,
                kernel_size=7, padding=3, #kernel size of 7 means that at any given step, the filter looks across a window of 7 consecutive time points simultaneously to evaluate local wave patterns (slopes,shar spikes, wave crests, etc)
            ),					#padding = (kernel_size -1 )/2
            nn.BatchNorm1d(32), #normalizes the activations across the batch dimensions
            nn.ReLU(), #applies the rectified linear unit (https://en.wikipedia.org/wiki/Rectified_linear_unit) --> introduces non-linearity so the network can model complex, non-linear patterns
            nn.MaxPool1d(2), #downsamples teh time axis by a factor of 2 (slides a window of size 2 and keeps only the max value, which cuts the sequence length in half while making the extracted features translation-invariant
				#hhttps://docs.pytorch.org/docs/2.15/generated/torch.nn.MaxPool1D.html

            nn.Conv1d(32, 64,kernel_size=7, padding=3,),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128,kernel_size=7, padding=3,),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.AdaptiveAvgPool1d(1), #this forcefully pulls down any time dimension is left down to a length of exactly 1
        )

    def forward(self, eeg):
o 
        # Input: (batch, channels, time)
        x = self.network(eeg)

        # Output: (batch, 128) (gets rid of trailing time dimension, give a 128 dimensional vector)
        return x.squeeze(-1)


# ----------------------
# 8. COMBINED CLASSIFIER
# ----------------------
class ADHDClassifier(nn.Module):
#
#    combining CNN raw feature branch (128 outputs) and a dense feature netowrk (64 outputs)
#    combining (concatenate--> connect or link in series) them into a unified 192-dimensional vector (matrix?) fed into a binary classifcation output layer (logit)
#    CNN branch:
#        Raw EEG -> 128 learned values
#
#    Feature branch:
#        Engineered features -> 64 learned values
#
#    Combined branch:
#        Concatenate 128 + 64 values -> one logit
#

    def __init__(self, channels, number_features):

        super().__init__()

        self.cnn = EEGCNN(channels) #passing EEG data through the EEGCNN convolutional layers 

        self.feature_network = nn.Sequential(
            nn.Linear(number_features, 128), #applying an affine linear transformation to the incoming data (turning 27 features into 128)
            nn.ReLU(),
            nn.Dropout(0.3), #30% dropout rate --> 30% randomly turn off to prevent overfitting

            nn.Linear(128, 64), #compressing feature set from 128 to 64
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(192, 64), #merging the two features 128 CNN features + 64 extracted features
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, eeg, features):

        raw_representation = self.cnn(eeg)
        feature_representation = (self.feature_network(features))
        combined = torch.cat([raw_representation, feature_representation],dim=1)

        # Return logits, not probabilities.
        return self.classifier(combined).squeeze(1)


# -----------------------------
# 9. TRAINING FUNCTION
#----------------------------
#single pas over data loader batch --> doing optimizer weight updates during training or during validation
def run_epoch(
    model,
    loader,
    loss_function,
    optimizer=None,
):
#
#    One epoch of training or validation.
#
#    Training:
#        forward -> loss -> backward -> optimizer update
#
#    Validation:
#        forward -> loss only; no parameter updates
#

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_examples = 0

    for eeg, features, labels in loader:

        eeg = eeg.to(DEVICE)
        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            logits = model(eeg, features)

            loss = loss_function(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

        batch_size = len(labels)
        total_loss += loss.item() * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


#trains model using binary cross-entrop with logits loss --> nn.BCEWithLogitsLOSS
#https://docs.pytorch.org/docs/2.14/generated/torch.nn.BCEWithLogitsLoss.html
#and using AdamW optimizer, tracking validation loss to keep best model state
#https://docs.pytorch.org/docs/main/generated/torch.optim.adamw.AdamW_class.html

def train_classifier(model,train_loader,validation_loader,epochs):
#
#    Train with binary cross-entropy.
#
#    Keep the parameter state with the lowest validation loss.
#    The test set is not used to select the model.
#

    loss_function = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)

    best_validation_loss = float("inf")
    best_state = None
    best_epoch = 0

    for epoch in range(epochs):

        train_loss = run_epoch(model,train_loader,loss_function,optimizer)

        validation_loss = run_epoch(model,validation_loader,loss_function)

        print(
            f"Classifier epoch {epoch + 1:03d} | "
            f"train={train_loss:.5f} | "
            f"validation={validation_loss:.5f}"
        )

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss
            best_epoch = epoch + 1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_epoch, best_validation_loss


# --------------------------------
# 10. EVALUATE ON HELD-OUT SUBJECTS
# =-------------------------------
#evaluating the trained model on unseen test subjects
#--> computing the classification metrics -> Accuracy/F1-score, ROC-AUC, Confusion matrix) and exports predicitons (i think set to test_predicitions.csv)
#https://www.geeksforgeeks.org/machine-learning/metrics-for-machine-learning-model/
def evaluate_classifier(model, loader, output_directory, channels, best_epoch, best_val_loss, seed):

    model.eval()

    all_probabilities = []
    all_labels = []

    with torch.no_grad():

        for eeg, features, labels in loader:

            logits = model(eeg.to(DEVICE),features.to(DEVICE),)
            probabilities = torch.sigmoid(logits)
            all_probabilities.extend(probabilities.cpu().numpy())
            all_labels.extend(labels.numpy())

    probabilities = np.asarray(all_probabilities)
    labels = np.asarray(all_labels, dtype=int)
    predictions = (probabilities >= 0.5).astype(int)

#super important --> predictions = (probabilities >= 0.5... the threshold is 0.5 --> change this to a variable?


    acc =  float(accuracy_score(labels, predictions))
    bal_acc =  float(balanced_accuracy_score(labels, predictions))
    prec = float(precision_score(labels, predictions, zero_division=0))
    rec = float(recall_score(labels, predictions, zero_division=0))
    f1 = float(f1_score(labels, predictions, zero_division=0))

    if len(np.unique(labels)) == 2:
        roc_auc = float(roc_auc_score(labels, probabilities))
    else:
        roc_auc = None

    cm = confusion_matrix(labels, predictions, labels=[0, 1])

    print("METRIC RESULTS")
    print("Accuracy:", acc)
    print("Balanced accuracy:", bal_acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("F1:", f1)
    print("ROC-AUC", roc_auc if roc_auc is not None else "only one class")
    print("\nConfusion matrix (true rows, predicted columns):")
    print(cm)


    metrics_summary = {
        "seed": seed,
        "channels": channels,
        "num_channels": len(channels),
        "best_epoch": best_epoch,
        "best_validation_loss": float(best_val_loss),
        "test_windows": int(len(labels)),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "Precision": prec,
        "Recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": {
            "TN": int(cm[0,0]),
            "FP": int(cm[0,1]),
            "FN": int(cm[1,0]),
            "TP": int(cm[1,1]),
        },
    }
    with open(output_directory / "metrics_log.json", "w") as jf:
        json.dump(metrics_summary, jf, indent=4)

    with open(output_directory / "metrics_log.txt", "w") as tf:
        tf.write("METRICS_SUMMARY")
        tf.write("="* 30 + "\n")
        tf.write(f"Seed: {seed}\n")
        tf.write(f"Channels: ({len(channels)}: {'.'.join(channels)}\n")
        tf.write(f"Best epoch: {best_epoch}\n")
        tf.write(f"Best Val Loss: {best_val_loss:.6f}\n")
        tf.write(f"Test windows: {len(labels)}\n")
        tf.write("="* 30 + "\n")
        tf.write(f"Accuracy: {acc:.6f}\n")
        tf.write(f"Balanced Accuracy: {bal_acc:.6f}\n")
        tf.write(f"Precision: {prec:.6f}\n")
        tf.write(f"Recall: {rec:.6f}\n")
        tf.write(f"F1 Score: {f1:.6f}\n")
        tf.write(f"ROC-AUC: {roc_auc:.6f}\n" if roc_auc is not None else "ROC-AUC")
        tf.write("="* 30 + "\n")
        tf.write("Confusion Matrix (rows=True[0,1], columns=prediction[0,1]:\n")
        tf.write(f" TN={cm[0,0]} FP={cm[0,1]}\n")
        tf.write(f" FN={cm[1,0]} TP={cm[1,1]}\n")

    with open(output_directory / "test_predictions.csv","w",newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["true_label","predicted_label","ADHD_score",])

        for truth, prediction, score in zip(labels, predictions, probabilities):
            writer.writerow([int(truth),int(prediction),float(score)])

# ------------------------
# 11. VARIATIONAL AUTOENCODER
# ------------------------
#generative moel containing encoder (downsamples EEG into a latent statistical distribution)
#https://www.geeksforgeeks.org/deep-learning/latent-space-in-deep-learning/
#then a reparameterization layer and a decoder with transposed convolutions to reconstruct signals 
	#(ConvTrasnpose1d -->https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.conv_transpose1d.html)
class EEGVAE(nn.Module):
#
#    Encoder:
#        EEG -> latent mean and log variance
#
#    Sampling:
#        z = mean + standard deviation * random noise
#
#    Decoder:
#        latent vector -> reconstructed EEG
#
#    The VAE is trained on ADHD-labelled training windows only.
#

    def __init__(
        self,
        channels,
        time_points,
        latent_size=32, #default latent size = 32
    ):

        super().__init__()

        self.channels = channels
        self.time_points = time_points
        self.latent_size = latent_size

        self.encoder = nn.Sequential( #3 1D convolution layers but stride =2 so cuts temporal length in half at each layer, time dimension is aggressively downsampled while the features expand 
            nn.Conv1d(channels, 32,kernel_size=7, stride=2, padding=3),
            nn.ReLU(),

            nn.Conv1d(32, 64,kernel_size=7, stride=2, padding=3),
            nn.ReLU(),

            nn.Conv1d(64, 128,kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
        )

        with torch.no_grad():
		#throwing a dummy variable in there to calculate the exact flattened size dynamically
            dummy = torch.zeros(1, channels, time_points)
            encoded = self.encoder(dummy)

        self.encoded_shape = tuple(encoded.shape[1:])
        flattened_size = encoded[0].numel()

	#these two linear layers map the flattened encoder outputs down to target size (default latent space =32)
        self.mean_layer = nn.Linear(flattened_size, latent_size)

        self.log_variance_layer = nn.Linear(flattened_size, latent_size)

        self.decoder_input = nn.Linear(latent_size, flattened_size)

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(128, 64,kernel_size=7, stride=2,padding=3, output_padding=1),
            nn.ReLU(),

            nn.ConvTranspose1d(64, 32,kernel_size=7, stride=2,padding=3, output_padding=1),
            nn.ReLU(),

            nn.ConvTranspose1d(32, channels,kernel_size=7, stride=2,padding=3, output_padding=1),
        )

    def encode(self, x):

        x = self.encoder(x).flatten(start_dim=1)

        mean = self.mean_layer(x)
        log_variance = self.log_variance_layer(x)

        return mean, log_variance

    def reparameterize(self, mean, log_variance):

        standard_deviation = torch.exp(0.5 * log_variance)

        random_noise = torch.randn_like(standard_deviation)

        return mean + standard_deviation * random_noise

    def decode(self, z):

        x = self.decoder_input(z)

        x = x.reshape(-1, *self.encoded_shape)

        x = self.decoder(x)

        # Match the original sample count.
        return x[:, :, :self.time_points]

    def forward(self, x):

        mean, log_variance = self.encode(x)

        z = self.reparameterize(mean, log_variance)

        reconstructed = self.decode(z)

        return reconstructed, mean, log_variance


def vae_loss(original, reconstructed, mean, log_variance):
#computing total loss as a combination of reconstruction erorr (mean squared error)
#	and latent space regularization (KL divergence)
#	--> https://www.geeksforgeeks.org/deep-learning/understanding-kl-divergence-in-pytorch/ 
#                 (scalled by beta = 0.001 --> this is in the documentation)
#    VAE objective:
#
#        total = reconstruction loss + beta * KL divergence
#
#    Reconstruction loss encourages faithful waveforms.
#    KL divergence regularizes the latent distribution.
#

    reconstruction_loss = nn.functional.mse_loss(reconstructed,original,reduction="mean")

    kl_divergence = -0.5 * torch.mean(1+ log_variance- mean.pow(2)- log_variance.exp())

    beta = 0.001

    total_loss = (reconstruction_loss+ beta * kl_divergence)

    return total_loss, reconstruction_loss, kl_divergence

#trains the VAE exclusively on ADHD training windows and samples random latent noise vecotrs to generate synthetic ADHD EEG arrays (should save to synthetic_adhd_eeg.npy_
def train_vae(adhd_eeg,epochs,batch_size,latent_size):

#    adhd_eeg has shape:
#        (ADHD windows, channels, samples)


    if len(adhd_eeg) < 2:
        raise ValueError("Too few ADHD training windows to train the VAE.")

    dataset = torch.utils.data.TensorDataset(torch.tensor(adhd_eeg, dtype=torch.float32))

    loader = DataLoader(dataset,batch_size=min(batch_size, len(dataset)),shuffle=True)

    model = EEGVAE(channels=adhd_eeg.shape[1],time_points=adhd_eeg.shape[2],latent_size=latent_size,
        ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-5)

    for epoch in range(epochs):

        model.train()
        total_loss = 0.0

        for (batch,) in loader:

            batch = batch.to(DEVICE)

            optimizer.zero_grad()

            reconstructed, mean, log_variance = model(batch)
            loss, _, _ = vae_loss(batch,reconstructed, mean, log_variance)
            #loss, reconstruction, kl = vae_loss(
             #   batch,
              #  reconstructed,
               # mean,
               # log_variance,
            #)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"VAE epoch {epoch + 1:03d} | "f"loss={total_loss / len(loader):.5f}")

    return model

#generating from above
def generate_synthetic_eeg(model, number_generated):

    model.eval()

    with torch.no_grad():

        latent_vectors = torch.randn(number_generated,model.latent_size,device=DEVICE)

        generated = model.decode(latent_vectors)

    return generated.cpu().numpy().astype(np.float32)


# saving results and plotting


def save_feature_table(features, labels, subject_ids, filename, channels):

    names = [
        f"channel_{channel}_{feature}"
        for channel in channels
        for feature in FEATURE_NAMES
    ]

    with open(filename, "w", newline="") as file:

        writer = csv.writer(file)
        writer.writerow(["subject_id","label",*names,])

        for subject, label, row in zip(subject_ids, labels, features):
            writer.writerow([subject,int(label),*row.tolist()])


#plotting channel 1 of one real training window and one generated window
#--> both are in normalized untis
#12. plotting a comparison as an example
def plot_eeg_comparison(real_eeg,synthetic_eeg,sampling_rate,first_channel_name, filename):

    real = real_eeg[0, 0]
    synthetic = synthetic_eeg[0, 0]

    time_real = np.arange(len(real)) / sampling_rate
    time_synthetic = np.arange(len(synthetic)) / sampling_rate

    fig, axes = plt.subplots(2, 1, figsize=(12, 7))

    axes[0].plot(time_real, real)
    axes[0].set_title("Real ADHD training EEG (normalized)")
    axes[0].set_ylabel("Normalized amplitude")

    axes[1].plot(time_synthetic, synthetic)
    axes[1].set_title("Synthetic EEG generated by the VAE")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Normalized amplitude")

    fig.tight_layout()
    fig.savefig(filename, dpi=160)
    plt.close(fig)


#------------------
# 13. main pipeline (data prep and arg parsing)
#------------------

def main():

    parser = argparse.ArgumentParser(description="Classify EEG and generate synthetic EEG.")

    parser.add_argument("--csv",default="adhdata.csv",help="Input CSV file",)

    parser.add_argument("--sampling-rate",type=float,required=True,help="Actual EEG sampling rate in Hz")

    parser.add_argument("--window-seconds",type=float,default=10.0,help="Duration of each EEG window")

    parser.add_argument("--epochs",type=int,default=30)

    parser.add_argument("--vae-epochs",type=int,default=50)

    parser.add_argument("--batch-size",type=int,default=16)

    parser.add_argument("--number-generated",type=int,default=100)

    parser.add_argument("--latent-size",type=int,default=32)

    parser.add_argument("--seed", type=int,required=True)

    parser.add_argument("--output",default="results")

    parser.add_argument("--channels", nargs="+", default=DEFAULT_CHANNELS, help="Space separated list of EEG channels to include ex: --channels Fp1 Fp2 F3...")

    args = parser.parse_args()

    channels = list(dict.fromkeys(args.channels))
    if not channels:
        raise ValueError("At least one EEG channel must be provied")


    # Set global seed from argument

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive.")

    if args.epochs < 1 or args.vae_epochs < 1:
        raise ValueError("Epoch counts must be positive.")

    if args.batch_size < 1 or args.number_generated < 1:
        raise ValueError("Batch size and generated count must be positive.")

    output_directory = Path(args.output) / str(args.seed)
    output_directory.mkdir(parents=True,exist_ok=True)
   # Save all arguments and parameters to a text file for parameter tracking
    configs_data = vars(args).copy()
    configs_data["channels"]= channels
    with open(output_directory / "experiment_config.json", "w") as jf:
        json.dump(configs_data, jf, indent=4)

    args_file_path = output_directory / "experiment_config.txt"
    with open(args_file_path, "w") as f:
        f.write(f"Seed: {args.seed}\n")
        f.write("-" * 30 + "\n")
        for arg, value in sorted(vars(args).items()):
            f.write(f"{arg}: {value}\n")
    print(f"Saved experiment configuration to {args_file_path}")

    # A. Read CSV and create windows
    eeg_original, labels, subject_ids = load_csv_windows(
        args.csv,
        args.sampling_rate,
        args.window_seconds,
        channels,
    )

    # B. Split by subject before fitting any scaler or model
    train_idx, val_idx, test_idx = split_by_subject(labels,subject_ids, args.seed)

    # C. Raw-waveform normalization
    eeg = normalize_eeg(eeg_original)

    # D. Extract candidate features
    print("\nExtracting EEG features...")

    features = extract_features(eeg_original, args.sampling_rate)

    save_feature_table(
        features,
        labels,
        subject_ids,
        output_directory / "features.csv",
        channels,
    )

    # E. Fit feature scaling on TRAINING data only
    scaler = StandardScaler()

    train_features = scaler.fit_transform(features[train_idx]).astype(np.float32)

    val_features = scaler.transform(features[val_idx]).astype(np.float32)

    test_features = scaler.transform(features[test_idx]).astype(np.float32)

    np.savez(
        output_directory / "feature_scaler.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
    )

    # F. Build PyTorch datasets
    train_dataset = EEGDataset(eeg[train_idx], train_features, labels[train_idx])
    val_dataset = EEGDataset(eeg[val_idx], val_features, labels[val_idx])
    test_dataset = EEGDataset(eeg[test_idx], test_features, labels[test_idx])

    train_loader = DataLoader(train_dataset, batch_size=min(args.batch_size, len(train_dataset)),shuffle=True)
    val_loader = DataLoader(val_dataset,batch_size=args.batch_size,shuffle=False)
    test_loader = DataLoader(test_dataset,batch_size=args.batch_size,shuffle=False)

    # G. Train combined CNN + feature-classifier
    model = ADHDClassifier(
        channels=eeg.shape[1],
        number_features=train_features.shape[1],
    ).to(DEVICE)

    print("\nTraining ADHD classifier...")
    model, best_epoch, best_val_loss = train_classifier(model, train_loader, val_loader, args.epochs)

    torch.save(model.state_dict(), output_directory / "adhd_classifier.pt")

    # H. Evaluate exactly once on the held-out/unused test subjects
    evaluate_classifier(
        model,
        test_loader,
        output_directory,
        channels,
        best_epoch,
        best_val_loss,
        args.seed,
    )

    # I. Select only ADHD windows belonging to training subjects
    adhd_train_idx = train_idx[labels[train_idx] == 1]
    adhd_train_eeg = eeg[adhd_train_idx]

    print("\nADHD training windows for generator:",len(adhd_train_eeg))
    print("Independent ADHD training subjects:",len(np.unique(subject_ids[adhd_train_idx])))

    # J. Train VAE and generate synthetic signals
    print("\nTraining EEG VAE...")
    vae = train_vae(adhd_train_eeg, args.vae_epochs, args.batch_size, args.latent_size)
    torch.save(vae.state_dict(),output_directory / "adhd_vae.pt")

    print("\nGenerating synthetic EEG...")
    synthetic_eeg = generate_synthetic_eeg(vae,args.number_generated)

    np.save(output_directory / "synthetic_adhd_eeg.npy",synthetic_eeg)

    # K. Plot real and generated/synthetic waveforms
    plot_eeg_comparison(
        adhd_train_eeg,
        synthetic_eeg,
        args.sampling_rate,
        channels[0],
        output_directory / "eeg_comparison.png",
    )


    print("\nPIPELINE COMPLETE")
    print("-----------------")
    print("Results directory:", output_directory.resolve())
    print("Classifier: adhd_classifier.pt")
    print("Metrics log: metrics_log.txt / metrics_log.json")
    print("Generator: adhd_vae.pt")
    print("Synthetic EEG: synthetic_adhd_eeg.npy")
    print("Features: features.csv")
    print("Predictions: test_predictions.csv")
    print("Plot: eeg_comparison.png")


if __name__ == "__main__":
    main()


