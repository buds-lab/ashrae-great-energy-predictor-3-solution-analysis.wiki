# Reproducing 3rd rank solution

The following is the procedure to reproduce the third-rank solution. A detailed description of the solution can be found in [this Kaggle post](https://www.kaggle.com/c/ashrae-energy-prediction/discussion/124984).


## Directory structure
 - main - Notebooks for data preprocessing, model development and ensembling
 - Catboost on GPU - Catboost models

## System configuration

*What are the specifications of the machine/hardware/AWS node that was used to replicate?*

We need to instantiate two [Amazon EC2 instances](https://aws.amazon.com/ec2/pricing/on-demand/) with the following configurations to reproduce this solution. 

For all notebooks except catboost:
  - Cloud Computing Services: AWS 
  - Instance Type: m5a.8xlarge (32 vCPU, 128 GB memory) 
  - AMI ID: Deep Learning AMI (Ubuntu) Version 18.0 (ami-07b18f799864a106a)
  - Python: Python 3.6.8 : Anaconda, Inc. (python packages are detailed separately in `requirements.txt`)
  
For Catboost with GPU:  
  - Cloud Computing Services: AWS  
  - Instance Type: p3.2xlarge (8 vCPU, 61 GB remory)
  - AMI ID: Deep Learning AMI (Ubuntu 16.04) Version 26.0 (ami-0e30cdd8359d89531)   
  - Python: Python 3.6.6 : Anaconda, Inc. (python packages are detailed separately in `requirements.txt`) 
  
## Reproducing the solution

### Data setup 
 - First, we need to install the [Kaggle API](https://github.com/Kaggle/kaggle-api).
 - Next, we need to execute the below shell command to download the competition dataset.

   `$ kaggle competitions download -c ashrae-energy-prediction`

### Data preprocessing

*How long does it take for each of these notebooks to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 

Next, we run the following two notebooks to pre-process the dataset and to prepare the leaked dataset.
  1. `generate_datasets.ipynb`
  2. `generate_leak_data.ipynb` 

### Model development and prediction

*How long does it take for each of these notebooks to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 

Next, we need to run the below notebooks sequentially

  1. `level1--submission_multimeter003.ipynb`
  2. `level1--submission_multimeter004_nobuild.ipynb`
  3. `level1--submission_nn001-DenseNN.ipynb`
  4. `level1--submission_nn007lofo--CNN.ipynb`
  5. `level1--submission_whatsyourcv3_0052_trncl.ipynb`
  6. `level1--submission_withoutleak001.ipynb`

Next, we need to run the catboost models. Note that we need to run this on the second Amazon EC2 instance which uses GPU.
  7. `Catboost on GPU/level1--catboost002--Catboost.ipynb`

Note: After running the catboost model copy the .csv.gz to the main directory.

### Ensembling

*How long does it take for each of these notebooks to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 

Finally, we need to run the below notebook to ensemble the individual predictions and to create the final submission file.
  1. `level2--ensembling_model.ipynb`
