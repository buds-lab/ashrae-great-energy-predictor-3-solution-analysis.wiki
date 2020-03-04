# Reproducing 2nd rank solution

The following is the procedure to reproduce the second-rank solution.


## Directory structure
 - code - all notebooks
 - input - input dataset and leaked dataset
 - sub - final submission files

## System configuration

Requirements:
12 GB GPU (recommended), Python 3

Python packages:
 - `numpy==1.13.1`
 - `pandas==0.19.2`
 - `tensorflow==1.14.0`
 - `scikit-learn==0.22` 
 - `lightgbm==2.2.3`
 - `xgboost==0.90`
 - `catboost==0.20.1`  
 - `keras==2.2.5`

## Reproducing the solution

### Data preparation - leaked data

We need to download the leaked data from https://www.kaggle.com/berserker408/ashare-leakdata, and put into the input/leakdata folder. 

### Model development
We need to run the following notebooks sequentially to built models and individual model predictions
 - `lgb.ipynb`
 - `xgb.ipynb`
 - `cb.ipynb`
 - `pubv1.ipynb`
 - `pubv2.ipynb`
 - `pubv3.ipynb`
 - `pubv4.ipynb`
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
 - `ensemble.ipynb`