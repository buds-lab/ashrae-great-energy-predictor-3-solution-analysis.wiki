# Reproducing 1st rank solution

The following is the procedure to reproduce the first-rank solution.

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
 - Kaggle kernel or [Kaggle Python docker image](https://github.com/Kaggle/docker-python) image.
 - Install the local `ashrae` Python package
    - This package offers some utility and helper functions for this competition. To use this package, we have to add the path of the `ashrae` directory to the `~/.bashrc` file. 

## Reproducing the solution

### Data preparation
#### Competition dataset
 - Download all data from https://www.kaggle.com/c/ashrae-energy-prediction/data and unzip and move all csv files into 'input' directory.

Alternatively, run this script
```
./init.sh
```
#### Leak Data
 - Download leak data from https://www.kaggle.com/yamsam/ashrae-leak-data-station/output and move it into 'input' directory.
 - Download leak data (drop missing value version) from https://www.kaggle.com/yamsam/ashrae-leak-data-station-drop-null/output and move it into 'input' directory.

### Pre-processing 
Run the following command to make feather format data and pre-processed data into the 'processed' directory. 

```python prepare_data.py``` 

### Model development and prediction
#### model training
The below command is used to train and save the models. 
```
./train.sh
```
Trained models can be downloaded from the [shared google drive](https://drive.google.com/drive/folders/1E0Ua1zoJ8fGppSAnS8_fFviZDoyn_EOG).


#### model prediction
The below command is used to make predictions with the trained models
```
./predict.sh
```

### Ensembling
The below command is used to combines all model predictions into the final submission.
```
./ensemble.sh
```


