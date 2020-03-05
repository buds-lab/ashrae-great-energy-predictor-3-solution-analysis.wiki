# Reproducing 4th rank solution

The following is the procedure to reproduce the fourth-rank solution.

## Directory structure
 - input : input dataset (the original competition dataset)
 - output : output files as created by each notebook in a separate directory
 - exception_label : notebooks for generating exception labels
 - model1 : model #1 notebooks
 - model2 : model #2 notebooks
 - model3 : model #3 notebooks
 - blend_of_model : notebooks for creating the final submission file

## System configuration
This solution was originally developed in the Kaggle kernel environment. We have revised it to execute the code in a local machine using the [Kaggle Python docker image](https://github.com/Kaggle/docker-python) image.

## Reproducing the solution

This solution involves three steps:
1. Generating exception labels
2. Model development
3. Blend of models.


### Generating exception labels
We need to execute the following notebooks sequentially to generate the final exception label file `train_exception.pkl`
   1. `ashrae-data-minification.ipynb`
   2. `ashrae-baseline-lgbm.ipynb`
   3. `ashrae-baseline-lgbm-predict.ipynb`
   4. `ashrae-eda-2.ipynb`
   5. `ashrae-test-exception-label.ipynb`
   6. `ashrae-eda-exception-label1.ipynb`
   7. `fork-of-ashrae-eda-exception-label2.ipynb`
   8. `ashrae-eda-exception-label5.ipynb`
   9. `fork-of-ashrae-eda-exception-label5.ipynb`

Note that the `test-lgb-model` was a private dataset shared by the competitor.

### Model development
There are three models involved in this solution. They are implemented independently and their predictions are combined to make the final submission file.

#### Model #1
The first model is a 2-folds XGBoost model. We need to execute the following notebooks sequentially to general the prediction file.

  1. `as-data-minification.ipynb`
  2. `fork-of-as-2kfold-model6-train-df.ipynb`
  3. `fork-of-as-2kfold-model6-test-df.ipynb`
  4. `fork-of-as-2kfold-model6-xgb-fr7d12-fold0.ipynb`
  5. `fork-of-as-2kfold-model6-xgb-fr7d12-fold1.ipynb`
  6. `fork-of-as-2kfold-model6-xgb-fr7d12-pred.ipynb`

Note: Set the `tree_method` parameter to `gpu_hist` to use GPU. But we haven't tested this because some python libraries failed to work with GPU (e.g. catboost), out of the box.

#### Model #2
The second model is a 5-folds XGBoost model. We need to execute the following notebooks sequentially to general the prediction file.

  1. `ashrae-feather-format-for-fast-loading`
  2. `as-meter2-no-1099-xgb-meter0-fold0.ipynb`
  3. `as-meter2-no-1099-xgb-meter0-fold1.ipynb`
  4. `as-meter2-no-1099-xgb-meter0-fold2.ipynb`
  5. `as-meter2-no-1099-xgb-meter0-fold3.ipynb`
  6. `as-meter2-no-1099-xgb-meter0-fold4.ipynb`
  7. `as-meter2-no-1099-xgb-meter0-fold4.ipynb`
  8. `as-meter2-no-1099-xgb-meter0.ipynb`
  9. `as-meter2-no-1099-xgb-meter1.ipynb`
  10. `as-meter2-no-1099-xgb-meter2.ipynb`
  11. `as-meter2-no-1099-xgb-meter3.ipynb`
  12. `as-meter2-no-1099-xgb.ipynb`

#### Model #2
The third model is a public kernel. We need to execute the below notebook to general the prediction file.
  1. `ashrae-kfold-lightgbm-without-leak-1-08.ipynb`

### Blend of models
The individual prediction files from the above three models are combined to generate the final submission file. We need to execute the following notebook to generate the final submission file.
  1. `as-leakage-replace-new.ipynb`
