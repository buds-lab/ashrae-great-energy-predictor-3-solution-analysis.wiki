# Reproducing 4th ranked solution

His final private leaderboard score is 1.235 whereas the public score was 0.936 with a
rank of 48.
The 4th ranked solution achieved a score of 0.940 (rank 23) in the public leaderboard and 1.237 in the private leaderboard. The technical detail of this solution has been summarized by the competitor in this Kaggle post. In this post, we describe the code structure and step-by-step instructions on how to reproduce this solution from scratch.




The following is the procedure to reproduce the fourth-rank solution.

## Directory structure
 - input : input dataset (the original competition dataset)
 - output : output files created by the notebooks in a separate directory
 - exception_label : notebooks for generating exception labels
 - model1 : model #1 notebooks
 - model2 : model #2 notebooks
 - model3 : model #3 notebooks
 - blend_of_model : notebooks for creating the final submission file

## System configuration

*What are the specifications of the machine/hardware/AWS node that was used to replicate?*

This solution was originally developed in the Kaggle kernel environment. We have made some changes to the solution to make it reproducible in a local machine using the [Kaggle Python docker image](https://github.com/Kaggle/docker-python) image. The detailed instructions for setting up Kaggle Python docker image can be found [[here|Kaggle's-docker-python-setup]].

## Reproducing the solution

This solution involves three steps:
1. Generating exception labels (outliers)
2. Model development
3. Blend of models.

### Generating exception labels

* How long does it take for each of these notebooks to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 

We need to execute the following notebooks sequentially to generate the final exception label file `train_exception.pkl` which is required by other notebooks. 

   1. `ashrae-data-minification.ipynb` - this notebook reads the original competition dataset files, minimizes the memory usage, and saves them as `.pkl` files.

   2. `ashrae-baseline-lgbm.ipynb` - a fork of [this public kernel](https://www.kaggle.com/kyakovlev/ashrae-baseline-lgbm) using lightgbm model

   3. `ashrae-baseline-lgbm-predict.ipynb` - predictions from the `ashrae-baseline-lgbm.ipynb` model

   4. `ashrae-eda-2.ipynb` - Exporatory Data Analysis (EDA) notebook that assigns exception labels to the training set by manually visualizing the data points

   5. `ashrae-test-exception-label.ipynb` - generates exception labels for the test dataset

   6. `ashrae-eda-exception-label1.ipynb` - updates the exception labels.
   7. `fork-of-ashrae-eda-exception-label2.ipynb` - updates the exception labels for different time slots
   8. `ashrae-eda-exception-label5.ipynb` - updates the exception labels for different time slots
   9. `fork-of-ashrae-eda-exception-label5.ipynb` - updates the exception labels for different time slots

Note that the `test-lgb-model` was a private dataset shared by the competitor.

### Model development
There are three models involved in this solution. They are implemented independently and their predictions are combined to make the final submission file.

#### Model #1

* How long does it take for each of these notebooks to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 

The first model is a 2-folds XGBoost model. We need to execute the following notebooks sequentially to general the prediction file.

  1. `as-data-minification.ipynb` -this notebook reads the original competition dataset files, minimizes the memory usage, and saves them as `.pkl` files.
  2. `fork-of-as-2kfold-model6-train-df.ipynb` - prepration of training dataset with features
  3. `fork-of-as-2kfold-model6-test-df.ipynb` - prepration of testing dataset with features 
  4. `fork-of-as-2kfold-model6-xgb-fr7d12-fold0.ipynb` - training an xgb model using the first fold of training set
  5. `fork-of-as-2kfold-model6-xgb-fr7d12-fold1.ipynb` - training an xgb model using the second fold of training set 
  6. `fork-of-as-2kfold-model6-xgb-fr7d12-pred.ipynb` - makes final predictions using the previous models

Note: Set the `tree_method` parameter to `gpu_hist` to use GPU. But we haven't tested this because some python libraries failed to work with GPU (e.g. catboost), out of the box.

#### Model #2

* How long does it take for each of these notebooks to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 
The second model is a 5-folds XGBoost model for meter 0. We need to execute the following notebooks sequentially to general the prediction file.

  1. `ashrae-feather-format-for-fast-loading` - prepare feather format datasets for faster loading
  2. `as-meter2-no-1099-xgb-meter0-fold0.ipynb` - training an xgb model using the first fold training set for meter 0
  3. `as-meter2-no-1099-xgb-meter0-fold1.ipynb` - training an xgb model using the second fold training set for meter 0
  4. `as-meter2-no-1099-xgb-meter0-fold2.ipynb` - training an xgb model using the third fold training set for meter 0
  5. `as-meter2-no-1099-xgb-meter0-fold3.ipynb` - training an xgb model using the fourth fold training set for meter 0
  6. `as-meter2-no-1099-xgb-meter0-fold4.ipynb` - training an xgb model using the fifth fold training set for meter 0
  7. `as-meter2-no-1099-xgb-meter0.ipynb` - makes final predictions for meter 0
  8. `as-meter2-no-1099-xgb-meter1.ipynb` - training an xgb model and makes predictions for meter 1
  9. `as-meter2-no-1099-xgb-meter2.ipynb` - training an xgb model and makes predictions for meter 2
  10. `as-meter2-no-1099-xgb-meter3.ipynb` - training an xgb model and makes predictions for meter 3
  11. `as-meter2-no-1099-xgb.ipynb` - combines all predictions into a single prediction file for model #2

#### Model #3

* How long does it take for each of these notebooks to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 
The third model is a public kernel. We need to execute the below notebook to general the prediction file.
  1. `ashrae-kfold-lightgbm-without-leak-1-08.ipynb` - this is a fork of [this public kernel](https://www.kaggle.com/aitude/ashrae-kfold-lightgbm-without-leak-1-08) that uses k-fold lightgbm model without using the leaked dataset

### Blend of models

* How long does it take for each of these notebooks to run on the machine specified above?* 
*Are there any manual interventions needed before, during or after running this script? For example, is there any reason that a person needs to monitor the progress of the running of this script?* 
*If you had any issues replicating this step, please outline those issues and how they were fixed. For example, did the script cause the instance to crash? Did the script throw an error or have any bugs in it? Did the script require any special interventions or hardware/software to run successfully?* 

The individual prediction files from the above three models are combined to generate the final submission file. We need to execute the following notebook to generate the final submission file.
  1. `as-leakage-replace-new.ipynb`
