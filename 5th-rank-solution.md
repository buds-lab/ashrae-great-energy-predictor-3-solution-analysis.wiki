# Reproducing 5th rank solution

The following is the procedure to reproduce the fifth-rank solution.

## Direcory structure
 - model                     : model binaries used in generating solution
 - output                     : model predictions
 - train_code                  : code to rebuild models from scratch
 - predict_code                : code to generate predictions from model binaries
 - ensemble_code               : code to ensemble predictions
 - preproceeding_code          : code to preproceeding
 - prepare_data                : preproceeding data
 - external_data               : 
   - `leak.feather` - got from https://www.kaggle.com/yamsam/ashrae-leak-data-station 
   - `submission_simple_data_cleanup.csv` - got from https://www.kaggle.com/purist1024/ashrae-simple-data-cleanup-lb-1-08-no-leaks
   - `submission_half_and_half.csv` - got from https://www.kaggle.com/rohanrao/ashrae-half-and-half

## System configuration
### Hardware 
The following specs were used to create the original solution
 - Ubuntu 16.04.5 LTS
 - Intel Xeon Gold 6126 @ 2.60GHz x2(12Core/24Thread, Skylake)
 - DDR4-2666 DIMM ECC REG 32GB x12 = 384GB

But we have reproduced the solution on an HP Probook running Windows 10 with 32 GB RAM.

### Software
 - Python 3.6.8 
 - Python packages are detailed separately in `requirements.txt`

## Reproducing the solution

### Data setup
First, we need to set up the input data folder by executing the following commands that download the original competition datasets.

```
mkdir input
cd input
kaggle competitions download -c ashrae-energy-prediction
unzip ashrae-energy-prediction.zip
rm ashrae-energy-prediction.zip
cd ../
```

Note: We assume the [Kaggle API](https://github.com/Kaggle/kaggle-api) is installed. 


### Data pre-processing

We need to execute the following commands to prepare and preprocess the input dataset.
```
python ./preproceeding_code/prepare_data.py
python ./ensemble_code/leak_data_drop_bad_rows.py
python ./preproceeding_code/prepare_data_simplified.py
```

### Model development
To reproduce the solution from scratch we need to execute the following commands 
  1. Model training

    `sh ./train_code/train_model.sh`

  2. Model prediction 

    `sh predict_code/predict_model.sh`

  3. Ensembling

    `python ./ensemble_code/weighted_average_ensemble.py`
