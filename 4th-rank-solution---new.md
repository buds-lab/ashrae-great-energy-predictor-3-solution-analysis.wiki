# Reproducing 4th ranked solution

The 4th ranked solution's private leaderboard score is 1.235 whereas the public score was 0.936 with a
rank of 48. The technical detail of this solution has been summarized by the competitor in [this Kaggle post](https://www.kaggle.com/c/ashrae-energy-prediction/discussion/124788). In this post, we describe the code structure and step-by-step instructions on how to reproduce this solution from scratch.

## Directory structure

This solution consists of the following list of directories and files.

 - `input` - Input dataset (the original competition dataset).
 - `output` - Output files created by each notebook and the final submission file.
 - `exception_label` - IPython notebooks for generating exception labels or outliers.
 - `model1` - IPython notebooks for the first model (2 folds XGBoost) training and prediction.
 - `model2` - IPython notebooks for the second model (5 folds XGBoost) training and prediction.
 - `model3` - IPython notebooks for the third model (3 folds LightGBM) training and prediction.
 - `blend_of_model` - IPython notebooks for model ensembling and for creating the final submission file.

## System configuration

The following are the hardware and software specifications of the system on which this solution was reproduced from scratch.

### Hardware

The hardware specifications of the system are:

  - HP EliteDesk (CentOS Linux 7)
  - Intel Core i7-4790 CPU @ 3.60GHz x 8 cores
  - 16 GB RAM and 16 GB Swap memory

**Note:** *The competitor had originally developed this solution using the [Kaggle Notebooks](https://www.kaggle.com/kernels). At the time of writing, the current [hardware specifications of a Kaggle Notebook](https://www.kaggle.com/docs/notebooks#technical-specifications) is:* 
   - CPU Specifications: 4 CPU cores and 16 Gigabytes of RAM
   - GPU Specifications: 2 CPU cores and 13 Gigabytes of RAM

**Note:** *Some notebooks, particularly model #1 and model #2, have used GPUs to accelerate the training process. However, in our setup, we have disabled the relevant code (see details below) and used CPUs only*.

### Software
This solution was originally developed using the online [Kaggle Notebooks]() that provides Python 3.0 environment with pre-installed common libraries. In order to reproduce this solution on our local machine, we used the Kaggle's official [CPU-only Python docker image](https://github.com/Kaggle/docker-python) as a container. 

**Prerequisites:** We assume that the `Docker` and `Git` were already installed on the system. If not already installed, one can install them by referring to the below links.
  - [Installing Git on CentOS 7]()
  - [Docker for Linux Servers](https://docs.docker.com/install/)

1. **Download the solution**

We will start by check out the solution code from GitHub using the `git` command if it was not already downloaded.

```
$ pwd
/home/redhat
$ git clone git://github.com/buds-lab/ashrae-great-energy-predictor-3-solution-analysis.git
```

The contents of `rank-4` directory should be looking like this.

```
$ cd ashrae-great-energy-predictor-3-solution-analysis/solutions/rank-4
$ pwd
/home/redhat/ashrae-great-energy-predictor-3-solution-analysis/solutions/rank-4
$ ls -l
total 30784
drwxrwxr-x  3 redhat redhat     4096 Mar 20 23:46 exception_label
drwxrwxr-x  3 redhat redhat     4096 Mar 23 13:36 model1
drwxrwxr-x  3 redhat redhat     4096 Mar 23 17:01 model2
drwxrwxr-x  2 redhat redhat     4096 Mar 19 14:23 model3
-rw-rw-r--  1 redhat redhat   235013 Mar 19 14:23 MODEL SUMMARY.docx
drwxrwxr-x 30 redhat redhat     4096 Mar 20 23:25 output
-rw-rw-r--  1 redhat redhat     4238 Mar 19 14:23 readme.md
-rw-rw-r--  1 redhat redhat 31221401 Mar 19 14:23 solution explaining.mp4
```

2. **Set up the docker container**

Next, we set up the `kaggle-python` container image locally using the below commands. 
This step can be skipped if the `kaggle-python` container was already set up on the system by using the [[instructions given here|Kaggle's-docker-python-setup]]. 

```
$ docker -v
Docker version 19.03.5, build 633a0ea
```

Next, we use the below command to pull the CPU-only `kaggle-python` image:
```
$ sudo docker pull kaggle/python
```

This command will take several minutes to download and setup of the `kaggle/python` image locally.

3. **Starting Jupyter notebook within the Docker container**

Once the docker is installed and the Kaggle's [docker-python](https://github.com/Kaggle/docker-python) image is pulled locally, we start the Jupyter notebook under this container using the below command:

```
$ pwd
/home/redhat/ashrae-great-energy-predictor-3-solution-analysis/solutions/rank-4
$ sudo docker run -v $PWD:/tmp/working -w=/tmp/working -p 8888:8888 --rm -it kaggle/python bash -c "pip install xgboost==0.90; pip install jupyter_contrib_nbextensions; pip install jupyter_nbextensions_configurator; jupyter contrib nbextension install --user; jupyter notebook --notebook-dir=/tmp/working --ip='*' --port=8888 --no-browser --allow-root"
```

This command will start the Jupyter notebook within the `kaggle/python` docker container. Once Jupiter notebook starts successfully, you may see a URL that looks like this

```
http://df2f674cac7a:8888/?token=6102d3b125ffe5513d77bd437ee930db5d8ec23612978523&token=6102d3b125ffe5513d77bd437ee930db5d8ec23612978523
```

You need to copy this URL and change `df2f674cac7a` to `localhost` and paste it on the browser. This will list out the contents of `rank-4` from which you can open and run the required solution notebooks.

**Note**: *You may see some error messages when starting the Jupyter notebook as some libraries are not available or not compatible. You may simply ignore them if the Jupyer notebooks start successfully and if you are able to see the URL. Note also that this command also installs an updated version of the `xgboost` library before starting the Jupyter notebook. This is required because the docker image comes with `xgboost` version 0.8 whereas the online Kaggle kernel uses version 0.9.*

## Reproducing the solution

The reproduction of this solution involves four steps:

  - Setting up the input dataset
  - Data pre-processing (generating exception labels or outliers)
  - Model development and prediction
  - Model ensembling

We explain these steps and the required commands in detail below.

### Setting up the input dataset

First, we download and set up the [original competition dataset](https://www.kaggle.com/c/ashrae-energy-prediction/data) using the Kaggle API*'s command-line interface. The installation instructions can be found [here]().

We execute the following commands sequentially to download and extract the original competition dataset into the input data directory.

```
$ pwd
/home/redhat/ashrae-great-energy-predictor-3-solution-analysis/solutions/rank-5
$ mkdir input
$ cd input
$ kaggle competitions download -c ashrae-energy-prediction
$ unzip ashrae-energy-prediction.zip
$ rm ashrae-energy-prediction.zip
$ ls -l
$ cd ../
```

### Data pre-processing (generating exception labels or outliers)
After setting up the input dataset, the next step is to pre-process the dataset to prepare the exception labels or outliers which are excluded from the model development and prediction process. 

Unlike other solutions, the competitor had used a tedious process, both automatic and manual steps, to identify and eliminate the outlier data points. We need to execute the following IPython notebooks sequentially to get the final exception label file `train_exception.pkl` which is required by other notebooks.
 
   1. `ashrae-data-minification.ipynb` - this notebook reads the original competition dataset files, minimizes the memory usage, and saves them as `.pkl` files that are used by other notebooks. This notebook will run for X minutes.

   2. `ashrae-baseline-lgbm.ipynb` - a fork of [this public kernel](https://www.kaggle.com/kyakovlev/ashrae-baseline-lgbm) using lightgbm model. This notebook will run for X minutes.

   3. `ashrae-baseline-lgbm-predict.ipynb` - this notebook make predictions using the models created by the previous notebook `ashrae-baseline-lgbm.ipynb`. This notebook will run for X minutes.

   4. `ashrae-eda-2.ipynb` - Exploratory Data Analysis (EDA) notebook that assigns exception labels to the training set after manually visualizing the data points. This notebook also uses the final submission files created by the `ashrae-baseline-lgbm.ipynb` and `ashrae-baseline-lgbm-predict.ipynb`. This notebook will run for X minutes.

   5. `ashrae-test-exception-label.ipynb` - This notebook generates exception labels for the test dataset and it will run for X minutes

   6. `ashrae-eda-exception-label1.ipynb` - This notebook updates the exception labels generated by the previous notebook. This notebook will run for X minutes

   7. `fork-of-ashrae-eda-exception-label2.ipynb` - This notebook updates the exception labels for different time slots that we manually identified as outliers. This notebook will run for x minutes.

   8. `ashrae-eda-exception-label5.ipynb` - This notebook also updates the exception labels for different time slots that we manually identified as outliers. This notebook will run for x minutes.

   9. `fork-of-ashrae-eda-exception-label5.ipynb` - This notebook also updates the exception labels for different time slots that we manually identified as outliers. This is the final notebook of pre-processing that creates the final exception label file named `train_exception.pkl`. This notebook will run for x minutes.

**Note:**  *We encountered some missing python library issues while running these notebooks. The list of issues and their fixes can be found [here](). Also, the `test-lgb-model` was a private dataset shared by the competitor.* 

### Model development
There are three models involved in this solution. They are implemented independently and their predictions are combined to make the final submission file.

#### Model #1

* How long does it take for each of these notebooks to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 

The first model is a 2-folds XGBoost model. We need to execute the following notebooks sequentially to general the prediction file.

  1. `as-data-minification.ipynb` -this notebook reads the original competition dataset files, minimizes the memory usage, and saves them as `.pkl` files.
  2. `fork-of-as-2kfold-model6-train-df.ipynb` - prepration of training dataset with features
  3. `fork-of-as-2kfold-model6-test-df.ipynb` - prepration of testing dataset with features 
  4. `fork-of-as-2kfold-model6-xgb-fr7d12-fold0.ipynb` - training an xgb model using the first fold of training set
  5. `fork-of-as-2kfold-model6-xgb-fr7d12-fold1.ipynb` - training an xgb model using the second fold of training set 
  6. `fork-of-as-2kfold-model6-xgb-fr7d12-pred.ipynb` - makes final predictions using the previous models

Note: Set the `tree_method` parameter to `gpu_hist` to use GPU. But we haven't tested this because some python libraries failed to work with GPU (e.g. catboost), out of the box.

#### Model #2

* How long does it take for each of these notebooks to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 
The second model is a 5-folds XGBoost model for meter 0. We need to execute the following notebooks sequentially to general the prediction file.

  1. `ashrae-feather-format-for-fast-loading` - prepare feather format datasets for faster loading
  2. `as-meter2-no-1099-xgb-meter0-fold0.ipynb` - training an xgb model using the first fold training set for meter 0
  3. `as-meter2-no-1099-xgb-meter0-fold1.ipynb` - training an xgb model using the second fold training set for meter 0
  4. `as-meter2-no-1099-xgb-meter0-fold2.ipynb` - training an xgb model using the third fold training set for meter 0
  5. `as-meter2-no-1099-xgb-meter0-fold3.ipynb` - training an xgb model using the fourth fold training set for meter 0
  6. `as-meter2-no-1099-xgb-meter0-fold4.ipynb` - training an xgb model using the fifth fold training set for meter 0
  7. `as-meter2-no-1099-xgb-meter0.ipynb` - makes final predictions for meter 0
  8. `as-meter2-no-1099-xgb-meter1.ipynb` - training an xgb model and makes predictions for meter 1
  9. `as-meter2-no-1099-xgb-meter2.ipynb` - training an xgb model and makes predictions for meter 2
  10. `as-meter2-no-1099-xgb-meter3.ipynb` - training an xgb model and makes predictions for meter 3
  11. `as-meter2-no-1099-xgb.ipynb` - combines all predictions into a single prediction file for model #2

#### Model #3

* How long does it take for each of these notebooks to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 
The third model is a public kernel. We need to execute the below notebook to general the prediction file.
  1. `ashrae-kfold-lightgbm-without-leak-1-08.ipynb` - this is a fork of [this public kernel](https://www.kaggle.com/aitude/ashrae-kfold-lightgbm-without-leak-1-08) that uses k-fold lightgbm model without using the leaked dataset

### Blend of models

* How long does it take for each of these notebooks to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 

The individual prediction files from the above three models are combined to generate the final submission file. We need to execute the following notebook to generate the final submission file.
  1. `as-leakage-replace-new.ipynb`



## Issues and fixes
Here is the list of issues and their possible fixes in addition to those mentioned above.
  1. xgboost version issue.
