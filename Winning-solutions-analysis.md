We will reproduce the output from the top 5 winning solutions and analyze their characteristics here. In particular, we will compare the ML workflow and their score distribution across different sites, building types, and meter types.

This is a live wiki which will be updated as we make progress. 

## Rank #1 solution - expected execution time is approximately two days
* 01/22 
  * Pure python code with well-structured modules. Separate batch scripts are given for executing the ML workflows.
  * Created the development environment (`docker kaggle/python`) as per their instructions.
  * There was a minor bug in the code (```./ashrae/utils.py: l293: train_weather.csv -> weather_train.csv and l296: test_weather.csv -> weather_test.csv```) that we have fixed it now.
  * There is a missing input file - `bad_meter_readings.csv`. We have reverted back to the team to resubmit their solution with all the required files. 
* **01/30 - after several attempts, still not able to fully run this solution due to memory error. Trying this on another server**
 

## Rank #2 solution - expected execution time is approximately four days
* 01/22 
  * Code is written in different IPython notebooks in bulk. These notebooks are memory hungry, e.g., the lgb.ipynb takes over 28GB of RAM during execution.
  * This solution requires GPUs, 12 GB minimum
  * Started the first notebook lgb.ipynb that preprocesses the data and builds lightgbm models.
* **01/30 - after several attempts, still not able to fully run this solution due to memory error. Trying this on another server**

## Rank #3 solution - expected execution time is approximately one days
* 01/30 - Chun will start working on this from this Sunday 

## Rank #4 solution
* 01/31 - Successfully reproduced the final submission file. Need to verify the private score

## Rank #5 solution
* 01/31 - Successfully reproduced the submission files of all models except one of the public kernels. Need to run the ensemble code and verify the private score.
