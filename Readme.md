# SpectralNet

<p align="center">
    <img src="https://github.com/shaham-lab/SpectralNet/blob/main/figures/twomoons.png">

SpectralNet is a Python package that performs spectral clustering with deep neural networks.<br><br>
This package is based on the following paper - [SpectralNet](https://openreview.net/pdf?id=HJ_aoCyRZ)

# E-SPECTRALNET

E-SpectralNet is a Python package that performs spectral clustering with deep neural networks faster than the SpectralNet.<br><br>

## Installation

Create a virtual enviroment and activate it.

Use python = 3.11

```bash
python3.11 -m venv venv
source venv/bin/activate
```

```bash
pip install -r requirements.txt
```

For MNIST dataset:

```bash
python examples/cluster_mnist.py
```

if you want to use your own dataset, you can use the following code:

keep the dataset in .csv format in Data folder and make sure the last column is the label.

```bash
python examples/all_datas_in_one.py
```

In examples folder you can find the results of the experiments. 

Cluster Accuracy and NMI will be printed in the console.
