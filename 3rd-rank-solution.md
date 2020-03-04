# Reproducing 3rd rank solution

The following is the procedure to reproduce the third-rank solution.


## Directory structure
 - main - Notebooks for data preprocessing, model development and ensembling
 - Catboost on GPU - Catboost models

## System configuration
For all notebooks except catboost:
  - Cloud Computing Services: AWS . 
  - Instance Type: m5a.8xlarge (32 vCPU, 128MB) . 
  - AMI ID: Deep Learning AMI (Ubuntu) Version 18.0 (ami-07b18f799864a106a) . 
  - Python: Python 3.6.8 :: Anaconda, Inc. (python packages are detailed separately in `requirements.txt`):  
  
For Catboost:  
  - Cloud Computing Services: AWS  
  - Instance Type: p3.2xlarge (8 vCPU, 61MB) . 
  - AMI ID: Deep Learning AMI (Ubuntu 16.04) Version 26.0 (ami-0e30cdd8359d89531)   
  - Python: Python 3.6.6 :: Anaconda, Inc. (python packages are detailed separately in `requirements.txt`):  
  

## Reproducing the solution

### Data setup 
 - Install the [Kaggle API](https://github.com/Kaggle/kaggle-api) is installed. 
 - Next, we need to execute the below shell command to download the competition dataset.

   `$ kaggle competitions download -c ashrae-energy-prediction`

### Data preprocessing
We run the following notebooks to pre-process the dataset and prepare the leaked dataset.
  1. `generate_datasets.ipynb`
  2. `generate_leak_data.ipynb` 

### Model development and prediction
Next, we need to run the below notebooks sequentially
  1. `level1--submission_multimeter003.ipynb`
  2. `level1--submission_multimeter004_nobuild.ipynb`
  3. `level1--submission_nn001-DenseNN.ipynb`
  4. `level1--submission_nn007lofo--CNN.ipynb`
  5. `level1--submission_whatsyourcv3_0052_trncl.ipynb`
  6. `level1--submission_withoutleak001.ipynb`

Next, we need to run the catboost models 
  7. `Catboost on GPU/level1--catboost002--Catboost.ipynb`

Note: After running the catboost model copy the .csv.gz to the main directory.

### Ensembling
Run the below notebook to ensemble the predictions from the above notebooks
  1. `level2--ensembling_model.ipynb`



