import h5py
import torch
import numpy as np
import scipy.io
import pandas as pd ### importing data from local
    

def load_data(file_name: str) -> tuple:
    """
    This function loads the dataset specified in the config file.


    Args:
        dataset (str or dictionary):    In case you want to load your own dataset,
                                        you should specify the path to the data (and label if applicable)
                                        files in the config file in a dictionary fashion under the key "dataset".

    Raises:
        ValueError: If the dataset is not found in the config file.

    Returns:
        tuple: A tuple containing the train and test data and labels.
    """

    d_path = "../Data/"+ file_name

    if file_name in ['all_train.csv','all_test.csv','WinnipegDataset.txt','accelerometer.csv'] :
        df = pd.read_csv(d_path)
        X = np.array(df.iloc[:,1:])
        y = np.array(df.iloc[:,0])
        k = len(np.unique(y))
        return X, y , k

    elif file_name in ['mnist_train.csv','emnist-balanced-train.csv','emnist-digits-train.csv','emnist-letters-train.csv','ablone.csv','dionis.csv','helena.csv']:
        df = pd.read_csv(d_path ,header=None)
        X = np.array(df.iloc[:,1:])
        y = np.array(df.iloc[:,0])
        k = len(np.unique(y))
        return X, y , k

    elif file_name in ['gisette3.txt','occupancy.txt','occupancy1.txt','page-blocks.txt','winequality-white.txt','leaves.txt','winequality-red.txt',
                    'movement_libras.txt','letter.txt','sensor_readings_24.txt','avila-tr.txt','avila-ts.txt','clean2.txt','EEG_eye.txt',
                    'gisette2.txt','isolet_large.txt','isolet_small.txt','magic.txt','spambase.txt','arcene.txt','arcene2.txt','gisette_combine.txt',
                    'gisette23.txt','isolet.txt','smartphones.txt','gas_sensor.txt','mnist.txt','usps.txt','occupancy-final.txt','ionosphere.txt',
                    'SCC.txt','olivetti.txt','Appenticites.txt','waveform.txt','twonorm.txt','MiniBooNE_PID.txt','mini.txt','ch_font_2.txt',
                    'sports.txt','mnist-final.txt','cifar10.txt'] :
        df = pd.read_csv(d_path,sep='\t',header=None)
        X = np.array(df.iloc[:,:-1])
        y = np.array(df.iloc[:,-1])
        k = len(np.unique(y))
        return X, y , k

    elif file_name in ['shuttle.txt','Sensorless_drive_diagnosis.txt'] :
        df = pd.read_csv(d_path,sep=' ',header=None)
        X = np.array(df.iloc[:,:-1])
        y = np.array(df.iloc[:,-1])
        k = len(np.unique(y))
        return X, y , k

    elif file_name in ['clickstream.csv','Dry Bean.csv','VEvent.csv','_BitcoinHeistRansomwareAddres.csv','pendigits.txt','covtype.txt','transfusion.txt',
                    'banknote_authentication.txt','coil100.csv','jmnist.csv','hog-tr.csv','cifar100.csv','Iris.csv']:
        df = df = pd.read_csv(d_path,header=None)
        X = np.array(df.iloc[:,:-1])
        y = np.array(df.iloc[:,-1])
        k = len(np.unique(y))
        return X, y , k

    elif file_name in ['ablone.txt']:
        df = pd.read_csv(d_path,sep='\t',header=None)
        X = np.array(df.iloc[:,1:])
        y = np.array(df.iloc[:,0])
        k = len(np.unique(y))
        return X, y , k


    elif file_name in ['s1.txt','s2.txt','s3.txt','s4.txt','a2.txt','a3.txt','unbalance.txt','demo-asc.txt','demo-asc-2.txt'
,'blobs-9.txt','varied-variances-10K.txt','blobs-K-9-N-10M.txt','spiral-K-2-N-100K.txt'
,'varied-variances-K-3-N-15K.txt','spirals-K-4-N-200K.txt','spiralss-K-2-N-100K.txt','temp-varied.txt',
 'temp-circles.txt','temp-circles-2.txt','temp-spirals.txt','temp-blobs.txt','temp-circles-large.txt',
 'temp-circles-large-2.txt','temp-blobs-large.txt','temp-varied-2.txt','temp-varied-3.txt',
 'temp-spirals-2.txt','temp-blobs-large-2.txt','temp-blobs-large-3.txt','temp-blobs-large-4.txt',
 'blobs-large-10.txt','varied-variances-K-3-N-15K-2.txt']:
        df = pd.read_csv(d_path,sep='\t',header=None)
        X = np.array(df.iloc[:,:-1])
        y = np.array(df.iloc[:,-1])
        k = len(np.unique(y))
        return X, y , k

    elif file_name in ['DS2_class_k=9.txt','spirals-K-2-N-100K.txt','circless-K-4-N-1M.txt','circles-K-10-N-2M.txt','noisy-blobs-50.csv']:
        df = pd.read_csv(d_path,header=None)
        X = np.array(df.iloc[:,:-1])
        y = np.array(df.iloc[:,-1])
        k = len(np.unique(y))
        return X, y , k

    else :
        df = pd.read_csv(d_path,header=None)
        X = np.array(df.iloc[:,:-1])
        y = np.array(df.iloc[:,-1])
        k = len(np.unique(y))
        return X, y , k
