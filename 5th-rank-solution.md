# Reproducing 5th rank solution

The following is the procedure to reproduce the fifth-rank solution. A detailed description of the solution can be found in [this Kaggle post](https://www.kaggle.com/c/ashrae-energy-prediction/discussion/127086).

## Direcory structure
 - model                     : model binaries used in generating solution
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

*What are the specifications of the machine/hardware/AWS node that was used to replicate?*

### Hardware 
The original solution was developed on a server with the following hardware configuration.
 - Ubuntu 16.04.5 LTS
 - Intel Xeon Gold 6126 @ 2.60GHz x2(12Core/24Thread, Skylake)
 - DDR4-2666 DIMM ECC REG 32GB x 12 = 384GB

### Software
 - Python 3.6.8 
 - Python packages are detailed separately in the `requirements.txt`

## Reproducing the solution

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

*What are the functions of these files and exactly how long exactly does it take for each to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 

We need to execute the following python scripts to prepare and preprocess the input dataset.
```
$ python ./preproceeding_code/prepare_data.py
$ python ./ensemble_code/leak_data_drop_bad_rows.py
$ python ./preproceeding_code/prepare_data_simplified.py
```

### Model development

*What are the python files contained in this shell script, what are their functions, and how long exactly does it take for each to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* * 

To reproduce the solution from scratch we need to execute the following commands 

  1. Model training

  `$ sh ./train_code/train_model.sh`

  2. Model prediction 

  `$ sh predict_code/predict_model.sh`

### Model ensembling

*What are the functions of these files and how long exactly does it take for each to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* * 

Finally, the ensembling of models is done by executing the following python script.

  `$ python ./ensemble_code/weighted_average_ensemble.py`
