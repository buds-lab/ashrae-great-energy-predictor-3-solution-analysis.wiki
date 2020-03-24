# Reproducing 4th ranked solution

The 4th ranked solution's private leaderboard score is 1.235 whereas the public score was 0.936 with a
rank of 48. The technical detail of this solution has been summarized by the competitor in [this Kaggle post](https://www.kaggle.com/c/ashrae-energy-prediction/discussion/124788). We describe here the code structure and step-by-step instructions on how to reproduce this solution from scratch.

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

**Note:** *The competitor had originally developed this solution using the [Kaggle Notebooks](https://www.kaggle.com/kernels). At the time of writing, the current [hardware specifications of a Kaggle Notebook](https://www.kaggle.com/docs/notebooks#technical-specifications) are:* 
   - CPU Specifications: 4 CPU cores and 16 Gigabytes of RAM
   - GPU Specifications: 2 CPU cores and 13 Gigabytes of RAM

**Note:** *Some notebooks, particularly model #1 and model #2, have used GPUs to accelerate the training process. However, in our setup, we have modified the relevant code (see details below) to use CPUs only*.

### Software
This solution was originally developed using the online [Kaggle Notebooks]() that provide Python 3.0 environment with pre-installed common libraries. In order to reproduce this solution on our local machine, we used the Kaggle's official [CPU-only Python docker image](https://github.com/Kaggle/docker-python) as a container. 

**Prerequisites:** We assume that the `pip3`, `Git`, and `Docker` were already installed on the system. If not already installed, one can install them by referring to the below links.
  - [How to Install Python 3 on CentOS 7](https://linuxize.com/post/how-to-install-pip-on-centos-7/)
  - [Installing Git on CentOS 7](https://linuxize.com/post/how-to-install-git-on-centos-7/)
  - [Docker for Linux Servers](https://docs.docker.com/install/)

1. **Download the solution**

   We will start by check out the solution code from GitHub using the `git` command if it was not already downloaded.

   ```
   $ pwd
   /home/redhat
   $ git clone git://github.com/buds-lab/ashrae-great-energy-predictor-3-solution-analysis.git
   ```

   After check out, the contents of `rank-4` directory should be looking like this.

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

2. **Instal Kaggle API**

   The [Kaggle API](https://github.com/Kaggle/kaggle-api) is a python package that enables accessing competition datasets using a command-line interface. This is required for us to download the original competition dataset and the output files from third-party kernels. 

   We install the Kaggle API using `pip3`

   ```
   $ pip3 install kaggle
   ```

   Let's make sure it works properly and also verify the version
   ```
   $ kaggle --version
   Kaggle API 1.5.6
   ```

   After the installation, we also need to set up the API credentials before using it. You need to have a Kaggle account and the details can be found [here](https://github.com/Kaggle/kaggle-api).

3. **Set up the input dataset**

   Next, we download and set up the [original competition dataset](https://www.kaggle.com/c/ashrae-energy-prediction/data) using the Kaggle API's command-line interface. 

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

4. **Set up the docker container**

   Next, we set up the `kaggle-python` docker container locally using the below commands. This step can be skipped if the container was already set up on the system by using the [[instructions given here|Kaggle's-docker-python-setup]]. 

   ```
   $ docker -v
   Docker version 19.03.5, build 633a0ea
   ```

   Next, we use the below command to pull the CPU-only `kaggle-python` image:
   ```
   $ sudo docker pull kaggle/python
   ```

   This command will take several minutes to download and setup of the `kaggle-python` container locally.

5. **Starting Jupyter notebook within the Docker container**
   Once the docker is installed and the Kaggle's [docker-python](https://github.com/Kaggle/docker-python) image is pulled locally, we start the Jupyter notebook under this container using the below command:

   ```
   $ pwd
   /home/redhat/ashrae-great-energy-predictor-3-solution-analysis/solutions/rank-4
   $ sudo docker run -v $PWD:/tmp/working -w=/tmp/working -p 8888:8888 --rm -it kaggle/python bash -c "pip install    xgboost==0.90; pip install jupyter_contrib_nbextensions; pip install jupyter_nbextensions_configurator; jupyter contrib nbextension install --user; jupyter notebook --notebook-dir=/tmp/working --ip='*' --port=8888 --no-browser --allow-root"
   ```

   This command will start the Jupyter notebook within the `kaggle/python` docker container. Once Jupiter notebook starts successfully, you may see a URL that looks like this

   ```
   http://df2f674cac7a:8888/?token=6102d3b125ffe5513d77bd437ee930db5d8ec23612978523&token=6102d3b125ffe5513d77bd437ee930db5d8ec23612978523
   ```

   We need to copy this URL and change `df2f674cac7a` to `localhost` and paste it on the browser. This will list out the contents of `rank-4` directory from which we can open and run the required solution notebooks.

   **Note**: *You may see some error messages when starting the Jupyter notebook as some libraries are not available or not compatible. You may simply ignore them if the Jupyer notebook starts successfully and if you are able to see the URL. Note also that this command installs an updated version of the `xgboost` library before starting the Jupyter notebook. This is required because the docker image comes with `xgboost` version 0.8 whereas the online Kaggle kernel uses version 0.9.*

## Reproducing the solution

The reproduction of this solution involves three steps:

  - Data pre-processing (generating exception labels or outliers).
  - Model development and prediction.
  - Model ensembling.

We explain these steps and the required commands in detail below.

**Note**: *We have to execute one notebook at a time and shut down the current notebook before starting the next one to reuse the main memory*.

### Data pre-processing (generating exception labels or outliers)
After setting up the input dataset, the next step is to pre-process the dataset to prepare the exception labels or outliers which are excluded from the model development and prediction process. 

Unlike other solutions, the competitor had used a tedious process, both automatic and manual steps, to identify and eliminate the outlier data points. We need to execute the following IPython notebooks sequentially to get the final exception label file `train_exception.pkl` which is required by other notebooks.
 
   1. `ashrae-data-minification.ipynb` - this notebook reads the original competition dataset files, minimizes the memory usage, and saves them as `.pkl` files that are used by other notebooks. This notebook will run for 2 minutes.

   2. `ashrae-baseline-lgbm.ipynb` - a fork of [this public kernel](https://www.kaggle.com/kyakovlev/ashrae-baseline-lgbm) using lightgbm model. This notebook will run for 150 minutes.

   3. `ashrae-baseline-lgbm-predict.ipynb` - this notebook make predictions using the models created by the previous notebook `ashrae-baseline-lgbm.ipynb`. This notebook will run for 24 minutes.

   4. `ashrae-eda-2.ipynb` - Exploratory Data Analysis (EDA) notebook that assigns exception labels to the training set after manually visualizing the data points. This notebook also uses the final submission files created by the `ashrae-baseline-lgbm.ipynb` and `ashrae-baseline-lgbm-predict.ipynb`. This notebook will run for 3 minutes.

   5. `ashrae-test-exception-label.ipynb` - This notebook generates exception labels for the test dataset and it will run for 2 minutes.

   6. `ashrae-eda-exception-label1.ipynb` - This notebook updates the exception labels generated by the previous notebook. This notebook will run for 18 minutes.

   7. `fork-of-ashrae-eda-exception-label2.ipynb` - This notebook updates the exception labels for different time slots that we manually identified as outliers. This notebook will run for 6 minutes.

   8. `ashrae-eda-exception-label5.ipynb` - This notebook also updates the exception labels for different time slots that we manually identified as outliers. This notebook will run for 10 minutes.

   9. `fork-of-ashrae-eda-exception-label5.ipynb` - This notebook also updates the exception labels for different time slots that we manually identified as outliers. This is the final notebook of pre-processing that creates the final exception label file named `train_exception.pkl`. This notebook will run for 2 minutes.


**Note:**  *We encountered some missing python library issues while running these notebooks. The list of issues and their fixes can be found [here](). Also, the `test-lgb-model` was a private dataset shared by the competitor.* 

### Model development
There are three models involved in this solution. They are implemented independently and their predictions are combined to make the final submission file.

#### First model - 2 folds XGBoost

The first model is a 2 folds XGBoost model. We need to execute the following notebooks sequentially to general the final prediction file of this model. 

  1. `as-data-minification.ipynb` - This notebook reads the original competition dataset files from `input/ashrae-energy-prediction/`, minimizes the memory usage, and saves them as `.pkl` files within the `./output/as-data-minification/` directory. This notebook runs for 2 minutes.

  2. `fork-of-as-2kfold-model6-train-df.ipynb` - This notebook extracts the features and stores the training dataset file `train_df.pml` in to the `output/fork-of-as-2kfold-model6-train-df` directory. This notebook runs for 5 minutes.

  3. `fork-of-as-2kfold-model6-test-df.ipynb` - This notebook extracts the features and stores the testing dataset file `test_df.pml` in to the `output/fork-of-as-2kfold-model6-test-df` directory. This notebook runs for 8 minutes.

  4. `fork-of-as-2kfold-model6-xgb-fr7d12-fold0.ipynb` - This notebook trains an XGBoost model using the first fold training set and stores the binary model into `output/fork-of-as-2kfold-model6-xgb-fr7d12-fold0/xgb_kfold_1.bin`. This notebook runs for 58 minutes. 

  5. `fork-of-as-2kfold-model6-xgb-fr7d12-fold1.ipynb` - This notebook trains an XGBoost model using the second fold training set and stores the binary model into `output/fork-of-as-2kfold-model6-xgb-fr7d12-fold1/xgb_kfold_2.bin`. This notebook also runs for 60 minutes. 

  6. `fork-of-as-2kfold-model6-xgb-fr7d12-pred.ipynb` - This notebook makes the 2-fold XGBoost model predictions using previously created model binary finals and saves the final prediction file into `output/fork-of-as-2kfold-model6-xgb-fr7d12-pred/submission.csv`. This notebook runs for 22 minutes. 

**Note**: *We encountered `xgboost` library issue as the docker image comes with `xgboost` version 0.8 whereas the online Kaggle kernel uses version 0.9. More details about this issue and the fix can be found in the `issues and fixes` section at the bottom of this page. In addition to this, we also set the `tree_method` parameter to `hist`, instead of `gpu_hist`, to use the CPUs only*.

#### Second model - 5 folds XGBoost per meter type

The second model is a 5-folds XGBoost model one per each meter type. We need to execute the following notebooks sequentially to general the final prediction file.

  1. `ashrae-feather-format-for-fast-loading.ipynb` - This notebook prepares feather format dataset files for faster loading. It reads the original raw datasets from `input/ashrae-energy-prediction/` and saves them as `.ftr` files within the `./output/ashrae-feather-format-for-fast-loading/` directory. This notebook runs for 2 minutes.

  2. `as-meter2-no-1099-xgb-meter0-fold0.ipynb` - This notebook extracts the features, trains an XGBoost model using the first fold training set from meter 0, and stores the model prediction into `output/as-meter2-no-1099-xgb-meter0-fold0/submission.csv`. This notebook runs for about 115 minutes. 

  3. `as-meter2-no-1099-xgb-meter0-fold1.ipynb` - This notebook extracts the features, trains an XGBoost model using the second fold training set from meter 0, and stores the model prediction into `output/as-meter2-no-1099-xgb-meter0-fold1/submission.csv`. This notebook runs for about 85 minutes. 

  4. `as-meter2-no-1099-xgb-meter0-fold2.ipynb` - This notebook extracts the features, trains an XGBoost model using the third fold training set from meter 0, and stores the model prediction into `output/as-meter2-no-1099-xgb-meter0-fold2/submission.csv`. This notebook runs for about 294 minutes. 

  5. `as-meter2-no-1099-xgb-meter0-fold3.ipynb` - This notebook extracts the features, trains an XGBoost model using the third fold training set from meter 0, and stores the model prediction into `output/as-meter2-no-1099-xgb-meter0-fold3/submission.csv`. This notebook runs for about 110 minutes. 

  6. `as-meter2-no-1099-xgb-meter0-fold4.ipynb` - This notebook extracts the features, trains an XGBoost model using the third fold training set from meter 0, and stores the model prediction into `output/as-meter2-no-1099-xgb-meter0-fold4/submission.csv`. This notebook runs for about 70 minutes. 

  7. `as-meter2-no-1099-xgb-meter0.ipynb` - This notebook combines the prediction from all individual fivefold models and creates a single submission file for meter 0, `output/as-meter2-no-1099-xgb-meter0/submission.csv`, after accounting for exception labels. This notebook runs for 4 minutes.

  8. `as-meter2-no-1099-xgb-meter1.ipynb` - This notebook extracts the features, trains a 5-fold XGBoost model using the training set from meter 1, and stores the model prediction into `output/as-meter2-no-1099-xgb-meter1/submission.csv`. This notebook runs for 230 minutes. 

  9. `as-meter2-no-1099-xgb-meter2.ipynb`- This notebook extracts the features, trains a 5-fold XGBoost model using the training set from meter 2, and stores the model prediction into `output/as-meter2-no-1099-xgb-meter2/submission.csv`. This notebook runs for 26 minutes. 

  10. `as-meter2-no-1099-xgb-meter3.ipynb`- This notebook extracts the features, trains a 5-fold XGBoost model using the training set from meter 3, and stores the model prediction into `output/as-meter2-no-1099-xgb-meter3/submission.csv`. This notebook runs for 12 minutes. 

  11. `as-meter2-no-1099-xgb.ipynb` - This notebook combines all predictions from meter 0, 1, 2, and 3 and creates a single prediction file into `output/as-meter2-no-1099-xgb/submission.csv`. This notebook runs for 3 minutes.

#### Third model - 3 folds LightGBM

The third model is based on a public kernel that uses a 3 folds LightGBM model. We need to execute the below notebook to generate the final prediction file from this model.

  1. `ashrae-kfold-lightgbm-without-leak-1-08.ipynb` - This notebook is a fork from [this public kernel](https://www.kaggle.com/aitude/ashrae-kfold-lightgbm-without-leak-1-08) that uses a 3-fold lightGBM model without using the leaked dataset. This notebook runs for 37 minutes.

### Model ensembling

The individual prediction files from the above three models are combined to generate the final submission file. We need to execute the following notebook to generate the final submission file.

  1. `as-leakage-replace-new.ipynb` - This notebook calculates the weights for each model using the leaked dataset and stores the combined final submission file into `output/final_submission.csv`. This notebook runs for 5 minutes.

In summary, the entire solution would take about 23 hours to complete. It requires manual intervention to start and stop each IPython notebook as per the above steps.

## Issues and fixes
Here is the list of issues and their possible fixes in addition to those mentioned above.

  1. **Jupyter notebook start errors**

   The command for starting Jupyter notebook under the container will show the following error messages.
   ```
   mxnet 1.3.0.post0 has requirement numpy<1.15.0,>=1.8.2, but you'll have numpy 1.15.2 which is incompatible.
   kmeans-smote 0.1.0 has requirement imbalanced-learn<0.4,>=0.3.1, but you'll have imbalanced-learn 0.5.0.dev0 which is incompatible.
   kmeans-smote 0.1.0 has requirement numpy<1.15,>=1.13, but you'll have numpy 1.15.2 which is incompatible.
   fastai 0.7.0 has requirement torch<0.4, but you'll have torch 0.4.1 which is incompatible.
   anaconda-client 1.7.2 has requirement python-dateutil>=2.6.1, but you'll have python-dateutil 2.6.0 which is incompatible.
   imbalanced-learn 0.5.0.dev0 has requirement scikit-learn>=0.20, but you'll have scikit-learn 0.19.1 which is incompatible.
   ```
These errors can be ignored as this solution does not use any of these libraries.

  2. **Plotly errors**

   Some notebooks may through the following plotly errors.

   ```
   ImportError: cannot import name 'subplots'
   ModuleNotFoundError: No module named 'plotly.express'
   ```

   The plotly library installed in the local kaggle-python image is `3.3.0` whereas the online kaggle notebook uses the latest version `4.5.2.`. Since plotly function are not used any of the notebooks, this error is fixed by commenting out the below two import statements. 
   ```
   # from plotly import tools, subplots
   # import plotly.express as px
   ```

  3. **XGBoostError: Unknown objective function reg:squarederror**
     This error also occurs because the local docker image comes with xgboost version 0.8 whereas the online Kaggle kernel uses version 0.9. This fixed by installing xgboost version 0.9 before starting the Jupyter notebook.

  4. **XGBoostError: Exception in gpu_hist: NCCL failure :unhandled cuda error**
     This error occurs when using *tree_method='gpu_hist'* in the XGBoost model as the the library looks for GPUs on the machine. This is fixed by changing `gpu_hist` to `hist`.
