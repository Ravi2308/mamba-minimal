## mamba-minimal

Modified Mamba architecture
Models:
* model.py -> Baseline Mamba architecture
* model_new.py -> Modified Mamba architecture
* model_ablation.py -> Modified Mamba architecture for ablation 

![Modified Model Architecture](images/modified.png)

## Overall Query Accuracy (%)

| Run      | ID_128 | OOD_256 | OOD_512 | Stress_Gap_512 | Stress_OW_512 |
|:---------|-------:|--------:|--------:|---------------:|--------------:|
| Baseline | 26.15  | 15.40   | 10.84   | 9.65           | 9.86          |
| Proposed | 34.91  | **29.26** | **27.47** | **26.40** | **26.37** |
| Ablation | **35.47** | 28.40 | 21.60 | 20.30 | 20.83 |

## Experiment

See [experiment.ipynb](experiment.ipynb) for running the experiments.

## Hardware

The experiments are run on cpu. Google Colab is used for the resources. Please upload or clone this repo in drive and mount it. Also, change the paths based on the drive path.

## Library Requirements

No external library install is needed for the google colab.

## AI Use Declaration

AI models were used to assist in completing this assignment. However, all outputs were verified by the author, who takes full responsibility for any errors or inaccuracies.

