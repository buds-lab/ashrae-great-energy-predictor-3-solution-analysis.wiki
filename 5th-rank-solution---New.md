# Reproducing 5th rank solution

The following is the procedure to reproduce the 5th ranked solution. A detailed description of the solution can be found in [this Kaggle post](https://www.kaggle.com/c/ashrae-energy-prediction/discussion/127086).

## Direcory structure
 - model                      : model binaries used in generating solution
 - output                     : model predictions
 - train_code                  : code to rebuild models from scratch
 - predict_code                : code to generate predictions from model binaries
 - ensemble_code               : code to ensemble predictions
 - preproceeding_code          : code to preproceeding
 - prepare_data                : preproceeding data
 - external_data               : 
   - `leak.feather` - downloaded from https://www.kaggle.com/yamsam/ashrae-leak-data-station 
   - `submission_simple_data_cleanup.csv` - downloaded from https://www.kaggle.com/purist1024/ashrae-simple-data-cleanup-lb-1-08-no-leaks
   - `submission_half_and_half.csv` - downloaded from https://www.kaggle.com/rohanrao/ashrae-half-and-half

## System configuration
The following are the hardware and software configuration of the system in which this solution was reproduced. 

### Hardware 

The original solution was developed on a server with the following hardware configuration. - 
 - Intel Xeon Gold 6126 @ 2.60GHz x2(12Core/24Thread, Skylake)
 - DDR4-2666 DIMM ECC REG 32GB x 12 = 384GB
 - Ubuntu 16.04.5 LTS

However, we are able to reproduce the solution using a desktop computer with the following configuration.
 - HP EliteDesk (CentOS Linux 7)
 - Intel Core i7-4790 CPU @ 3.60GHz x 8
 - 16GB RAM

### Software
This solution was originally developed using Python 3.6.8 on Ubuntu 16.04.5 LTS. 

The list of packages required to reproduce this solution is given the `requirements.txt`. Note that we have removed some of the unnecessary packages from the original requirements.txt provided by the competitor. 

### Setting up a Python virtual environment.

**Prerequisites**: We assume that Python 3.6.8 and the `pip3` package manager were already installed on the system. If not, install them first using the below links before continuing with this post.
 - [How to Install Python 3 on CentOS 7](https://linuxize.com/post/how-to-install-python-3-on-centos-7/)
 - [How to Install Pip on CentOS 7](https://linuxize.com/post/how-to-install-pip-on-centos-7/)

```
$ python3.6 --version
Python 3.6.8
```

```
$ pip3 --version
pip 19.0.3 from /usr/local/lib/python3.6/site-packages/ip (python 3.6)
```

Let's start by setting up a python virtual environment first. This is required to keep all the required libraries within an isolated environment so that our changes do not affect the existing configuration. 

We install the `virtualenv` package using `pip3`

```
# pip3 install virtualenv
```

Next, we need to create a new python virtual environment which is based on Python 3.6.8. 








### Data setup

  - First, we need to install the [Kaggle API](https://github.com/Kaggle/kaggle-api).
  - Next, we need to set up the input data folder by executing the following commands that download the original competition datasets.

```
$ mkdir input
$ cd input
$ kaggle competitions download -c ashrae-energy-prediction
$ unzip ashrae-energy-prediction.zip
$ rm ashrae-energy-prediction.zip
$ cd ../
```

### Data pre-processing

We need to execute the following python scripts to prepare and preprocess the input dataset.
```
$ python ./preproceeding_code/prepare_data.py
$ python ./ensemble_code/leak_data_drop_bad_rows.py
$ python ./preproceeding_code/prepare_data_simplified.py
```

### Model development
To reproduce the solution from scratch we need to execute the following commands 

  1. Model training

  `$ sh ./train_code/train_model.sh`

  2. Model prediction 

  `$ sh predict_code/predict_model.sh`

### Model ensembling
Finally, the ensembling of models is done by executing the following python script.

  `$ python ./ensemble_code/weighted_average_ensemble.py`
