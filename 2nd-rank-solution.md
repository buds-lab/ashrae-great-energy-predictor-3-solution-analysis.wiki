# Reproducing 2nd rank solution

The following is the procedure to reproduce the second-rank solution. A detailed description of the solution can be found in [this Kaggle post](https://www.kaggle.com/c/ashrae-energy-prediction/discussion/123481).

## Directory structure
 - code - all notebooks
 - input - input dataset and leaked dataset
 - sub - final submission files

## System configuration

*What are the specifications of the machine/hardware/AWS node that was used to replicate?*

This solution was developed in Python 3 using the following packages. 
Python packages:
 - `numpy==1.13.1`
 - `pandas==0.19.2`
 - `tensorflow==1.14.0`
 - `scikit-learn==0.22` 
 - `lightgbm==2.2.3`
 - `xgboost==0.90`
 - `catboost==0.20.1`  
 - `keras==2.2.5`

This solution also uses GPU (only for the `cb.ipynb`) and requires at least 12 GB of GPU memory.

## Reproducing the solution

This solution consists of XGBoost, LightGBM, CatBoost, Feed-Forward Neural Network (FFNN), each trained on a different subset of the training set.

### Data preparation - leaked data

We need to download the leaked data from https://www.kaggle.com/berserker408/ashare-leakdata, and put it into the `input/leakdata` folder. 

### Model development
We need to run the following notebooks sequentially to train the models and to make individual model predictions

*How long does it take for each of these notebooks to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 

 - `lgb.ipynb` - LightGBM model
 - `xgb.ipynb` - XGBoost model
 - `cb.ipynb` - CatBoost model. This notebooks uses GPU
 - `pubv1.ipynb` - a fork of this [public kernel](https://www.kaggle.com/aitude/ashrae-kfold-lightgbm-without-leak-1-08)
 - `pubv2.ipynb` - a fork of this [public kernel](https://www.kaggle.com/purist1024/ashrae-simple-data-cleanup-lb-1-08-no-leaks)
 - `pubv3.ipynb` - a fork of this [public kernel](https://www.kaggle.com/ragnar123/another-1-08-lb-no-leak)
 - `pubv4.ipynb` - python implementation of this [R-based public kernel](https://www.kaggle.com/kailex/ac-dc)

The following FFNN models were training for each site for meter type 0 only.

 - `ffnn-site-3.ipynb`
 - `ffnn-site-5.ipynb`
 - `ffnn-site-6.ipynb`
 - `ffnn-site-7.ipynb`
 - `ffnn-site-8.ipynb`
 - `ffnn-site-9.ipynb`
 - `ffnn-site-10.ipynb`
 - `ffnn-site-11.ipynb`
 - `ffnn-site-12.ipynb`
 - `ffnn-site-13.ipynb`
 - `ffnn-sites-all.ipynb`

### Ensembling

*How long does it take for each of these notebooks to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 

Finally, individual model predictions are bagged using the below notebook to get the final submission file.

 - `ensemble.ipynb`