# BrainGNN for Task-Based fMRI Analysis (Neuromatch Academy Deep Learning, Jul 2023)

Group project developed during the **Neuromatch Academy Deep Learning Summer School (July 2023)** applying **BrainGNN** (Graph Neural Networks with ROI-aware graph convolutional and pooling layers) to preprocessed, parcellated task-based fMRI time-series data from the **Human Connectome Project (HCP)** gambling task.

## Contents

- `IFC_HCP_BrainGNNstandalone.ipynb` & `IFC_HCP_BrainGNNstandalone_validation.ipynb` — standalone Google Colab notebooks adapting `BrainGNN_Pytorch` (`torch-geometric`, `nilearn`, `networkx`) to HCP functional connectivity graphs with validation splits.
- `Edited_Version.ipynb` & `Copy_of_load_hcp_task_with_behaviour.ipynb` — data loading, behavioural alignment, and exploratory visualisation of HCP task fMRI parcellations.
- `BrainGNN_Pytorch-main/` — reference BrainGNN model modules used by the notebooks.
