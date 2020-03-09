# Reproducing 1st rank solution

The following is the procedure to reproduce the first-rank solution. A detailed description of the solution can be found in [this Kaggle post](https://www.kaggle.com/c/ashrae-energy-prediction/discussion/124709).

## Directory structure
  - ashrae - ashrae Python package
  - data - competition dataset
  - input - all input dataset (pre-processed and leadked data)
  - cleanup_model - Clean up models
  - kfold_model - k-fold models
  - meter_split_model - meter split models
  - models - all other models
  - output - output files
  - processed - processed files
  - scripts - batch scripts

## System configuration
 - Kaggle kernel or [Kaggle Python docker image](https://github.com/Kaggle/docker-python) image. The detailed instructions for setting up the Kaggle Python docker image can be found [[here|Kaggle's-docker-python-setup]].
 - Install the local `ashrae` python package
    - This package offers some utility and helper functions for this competition. To use this package, we have to add `ashrae` directory path to the `~/.bashrc` file. 

## Reproducing the solution

### Data preparation
#### Competition dataset
 - Download all data from https://www.kaggle.com/c/ashrae-energy-prediction/data and unzip and move all csv files into 'input' directory.

Alternatively, run this script
```
$ ./init.sh
```
#### Leak Data
 - Download leak data from https://www.kaggle.com/yamsam/ashrae-leak-data-station/output and move it into `input` directory.
 - Download leak data (drop missing value version) from https://www.kaggle.com/yamsam/ashrae-leak-data-station-drop-null/output and move it into `input` directory.

### Pre-processing 
Next, run the `prepare_data.py` script. This will create feather format files and pre-processed datasets into the `processed` directory. 

```$ python prepare_data.py``` 

### Model development and prediction
#### Model training
The below command is used to train and save all the models.
```
$ ./train.sh
```

This script will execute the python scripts to train three catboost models (one per meter type, primary_use, and site), three lightgbm models (one per meter type, primary_use, and site), and one mlp model for meter type.

Alternatively, trained models can also be downloaded from the [shared google drive](https://drive.google.com/drive/folders/1E0Ua1zoJ8fGppSAnS8_fFviZDoyn_EOG).


#### Model prediction
The below command is used to make predictions using previous trained models
```
$ ./predict.sh
```

### Ensembling
The below command is used to combines all model predictions into the final submission file.
```
$ ./ensemble.sh
```