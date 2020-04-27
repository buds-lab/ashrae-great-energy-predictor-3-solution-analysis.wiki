The 2nd ranked solution achieved a score of 0.937 (rank 12) in the public leaderboard and 1.232 in the private leaderboard. The technical detail of this solution has been summarized by the competitor in this Kaggle post. We describe here the code structure and step-by-step instructions on how to reproduce this solution from scratch.

## Directory structure
 - `code` - all IPython notebooks
 - `input` - input datasets and leaked datasets
 - `sub` - Model output files and the final submission file

## System configuration and setup
The following are the hardware and software specifications of the system on which this solution was reproduced.

### Hardware 
The hardware specifications of the system are:
  - Cloud Computing Service: AWS EC2 
  - Instance Type: [g4dn.4xlarge (16 vCPUs, 64 GB RAM, and 120 GB disk)](https://aws.amazon.com/ec2/instance-types/g4/)
  - AMI: Deep Learning AMI (Ubuntu 18.04) Version 27.0 - ami-0a7789c77135a5f8a
  - GPU: Tesla K80 

The details on how to launch a Deep Learning AMI can be found [here](https://aws.amazon.com/getting-started/hands-on/get-started-dlami/). After launching, we connected to the instance using `PuTTY`. The details can be found [here](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/putty.html).

### Software
The Deep Learning AMI comes with pre-installed Anaconda-based Python environments and GPU software for developing deep learning models. We used the `tensorflow_p36` environment to reproduce this solution. 

#### 1. Activating the `tensorflow_p36` environment

We will start by activating the `tensorflow_p36` environment.

```
ubuntu@ip-172-31-29-207:~$ source activate tensorflow_p36
WARNING: First activation might take some time (1+ min).
Installing TensorFlow optimized for your Amazon EC2 instance......
Env where framework will be re-installed: tensorflow_p36
Instance g4dn.4xlarge is identified as a GPU instance, removing tensorflow-serving-cpu
Installation complete.
(tensorflow_p36) ubuntu@ip-172-31-29-207:~$
```

Next, we will check the `Python` and `pip` versions.

```
(tensorflow_p36) ubuntu@ip-172-31-29-207:~$ python --version
Python 3.6.6 :: Anaconda, Inc.
(tensorflow_p36) ubuntu@ip-172-31-29-207:~$ pip --version
pip 19.3.1 from /home/ubuntu/anaconda3/envs/tensorflow_p36/lib/python3.6/site-packages/pip (python 3.6)
```

Next, let's also check GPU details using the `nvidia-smi` command.

```
(tensorflow_p36) ubuntu@ip-172-31-29-207:~$ nvidia-smi
Mon Apr 25 16:24:09 2020
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 435.21       Driver Version: 435.21       CUDA Version: 10.1     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|===============================+======================+======================|
|   0  Tesla T4            Off  | 00000000:00:1E.0 Off |                    0 |
| N/A   65C    P0    30W /  70W |      0MiB / 15109MiB |      0%      Default |
+-------------------------------+----------------------+----------------------+

+-----------------------------------------------------------------------------+
| Processes:                                                       GPU Memory |
|  GPU       PID   Type   Process name                             Usage      |
|=============================================================================|
|  No running processes found                                                 |
+-----------------------------------------------------------------------------+
```

#### 2. Set up a Jupyter Notebook Server
As this solution has been developed using Jupyter Notebooks, we need to set up a Jupyter Notebook Server on this instance. The details can be found [here](https://docs.aws.amazon.com/dlami/latest/devguide/setup-jupyter.html).

#### 3. Installation of Kaggle API
The [Kaggle API](https://github.com/Kaggle/kaggle-api) is a python package that enables accessing competition datasets using a command-line interface. This is required for us to download the original competition dataset and the output files from third-party kernels. 

We install the Kaggle API using `pip`

```
(tensorflow_p36) ubuntu@ip-172-31-29-207:~$ pip install kaggle
```

Let's make sure it works properly and verify the version.
```
(tensorflow_p36) ubuntu@ip-172-31-29-207:~$ kaggle --version
Kaggle API 1.5.6
```
After the installation, we also need to set up the API credentials before using it. You need to have a Kaggle account and the details can be found [here](https://github.com/Kaggle/kaggle-api).

## Reproducing the solution

The following are the steps to reproducing this solution:
 - Download the solution and set up the input datasets
 - Model training and prediction
 - Ensembling  

We explain these steps and the required commands in detail below. 

#### 1. Download the solution and input datasets

We clone the solutions from the GitHub repository using the `git` command.

```
(tensorflow_p36) ubuntu@ip-172-31-29-207:~$ pwd
/home/ubuntu
(tensorflow_p36) ubuntu@ip-172-31-29-207:~$ git clone git://github.com/buds-lab/ashrae-great-energy-predictor-3-solution-analysis.git
```

The contents of `rank-2` directory should be looking like this.
```
(tensorflow_p36) ubuntu@ip-172-31-29-207:~/ashrae-great-energy-predictor-3-solution-analysis/solutions/rank-2$ ls -l -R
.:
total 300
-rw-rw-r-- 1 ubuntu ubuntu 287867 Apr 27 13:00 'ASHRAE - Great Energy Predictor III solution.pdf'
-rw-rw-r-- 1 ubuntu ubuntu   1416 Apr 27 13:00  README.md
drwxrwxr-x 2 ubuntu ubuntu   4096 Apr 27 13:00  code
drwxrwxr-x 2 ubuntu ubuntu   4096 Apr 27 13:00  input
drwxrwxr-x 2 ubuntu ubuntu   4096 Apr 27 13:00  sub

./code:
total 9192
-rw-rw-r-- 1 ubuntu ubuntu 2397315 Apr 27 13:00 cb.ipynb
-rw-rw-r-- 1 ubuntu ubuntu    7839 Apr 27 13:00 ensemble.ipynb
-rw-rw-r-- 1 ubuntu ubuntu  104603 Apr 27 13:00 ffnn-site-10.ipynb
-rw-rw-r-- 1 ubuntu ubuntu  108023 Apr 27 13:00 ffnn-site-11.ipynb
-rw-rw-r-- 1 ubuntu ubuntu   99975 Apr 27 13:00 ffnn-site-12.ipynb
-rw-rw-r-- 1 ubuntu ubuntu   96591 Apr 27 13:00 ffnn-site-13.ipynb
-rw-rw-r-- 1 ubuntu ubuntu  109770 Apr 27 13:00 ffnn-site-3.ipynb
-rw-rw-r-- 1 ubuntu ubuntu  101642 Apr 27 13:00 ffnn-site-5.ipynb
-rw-rw-r-- 1 ubuntu ubuntu   98456 Apr 27 13:00 ffnn-site-6.ipynb
-rw-rw-r-- 1 ubuntu ubuntu   96521 Apr 27 13:00 ffnn-site-7.ipynb
-rw-rw-r-- 1 ubuntu ubuntu  131400 Apr 27 13:00 ffnn-site-8.ipynb
-rw-rw-r-- 1 ubuntu ubuntu  115936 Apr 27 13:00 ffnn-site-9.ipynb
-rw-rw-r-- 1 ubuntu ubuntu    2567 Apr 27 13:00 ffnn-sites-all.ipynb
-rw-rw-r-- 1 ubuntu ubuntu 2584003 Apr 27 13:00 lgb.ipynb
-rw-rw-r-- 1 ubuntu ubuntu  143241 Apr 27 13:00 pubv1.ipynb
-rw-rw-r-- 1 ubuntu ubuntu   24406 Apr 27 13:00 pubv2.ipynb
-rw-rw-r-- 1 ubuntu ubuntu   47375 Apr 27 13:00 pubv3.ipynb
-rw-rw-r-- 1 ubuntu ubuntu   45949 Apr 27 13:00 pubv4.ipynb
-rw-rw-r-- 1 ubuntu ubuntu 3061203 Apr 27 13:00 xgb.ipynb

./input:
total 0

./sub:
total 0

```

Next, we download the Kaggle competition dataset using the `kaggle` command and extract them into the `input/ashrae-energy-prediction` directory.

```
(tensorflow_p36) $ pwd
/home/ubuntu/ashrae-great-energy-predictor-3-solution-analysis/solutions/rank-2/
(tensorflow_p36) $ mkdir input/ashrae-energy-prediction
(tensorflow_p36) $ cd input/ashrae-energy-prediction
(tensorflow_p36) $ kaggle competitions download -c ashrae-energy-prediction
(tensorflow_p36) $ unzip ashrae-energy-prediction.zip
(tensorflow_p36) $ ls -l
total 2937920
-rw-rw-r-- 1 ubuntu ubuntu  397104766 Apr 21 18:58 ashrae-energy-prediction.zip
-rw-rw-r-- 1 ubuntu ubuntu      45527 Oct 10  2019 building_metadata.csv
-rw-rw-r-- 1 ubuntu ubuntu  447562511 Oct 10  2019 sample_submission.csv
-rw-rw-r-- 1 ubuntu ubuntu     366922 Nov 26 08:27 site0-building4-orig.csv
-rw-rw-r-- 1 ubuntu ubuntu 1462461085 Oct 10  2019 test.csv
-rw-rw-r-- 1 ubuntu ubuntu  678616640 Oct 10  2019 train.csv
-rw-rw-r-- 1 ubuntu ubuntu   14787908 Oct 10  2019 weather_test.csv
-rw-rw-r-- 1 ubuntu ubuntu    7450075 Oct 10  2019 weather_train.csv
(tensorflow_p36) $ cd ../../

```

Next, we download the leaked datasets using the `kaggle` command and extract them into the `input/leakdata` directory.

```
(tensorflow_p36) $ pwd
/home/ubuntu/ashrae-great-energy-predictor-3-solution-analysis/solutions/rank-2/
(tensorflow_p36) $ mkdir input/leakdata
(tensorflow_p36) $ cd input/leakdata
(tensorflow_p36) $ kaggle datasets download berserker408/ashare-leakdata
(tensorflow_p36) $ unzip ashare-leakdata.zip
(tensorflow_p36) $ ls -l
total 1002284
-rw-rw-r-- 1 ubuntu ubuntu 161934837 Apr 27 16:46 ashare-leakdata.zip
-rw-rw-r-- 1 ubuntu ubuntu 794181625 Jan 13 04:19 leak.csv
-rw-rw-r-- 1 ubuntu ubuntu  70219989 Jan 13 04:20 site4_leak_rrr_v1.csv
(tensorflow_p36) $ cd ../../

```

