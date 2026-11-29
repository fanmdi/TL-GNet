# Codes For: Graph-structured gravity models enhance transferable pedestrian flow prediction
## Abstract:
Understanding and modeling pedestrian flow patterns within cities is essential for promoting public health, social equity, and environmental sustainability. However, pedestrian mobility data are often sparse, imbalanced, or unreliable, particularly in low-resource contexts, forcing planners to transfer models developed in one city to others, often with poor outcomes. This challenge calls for models that are generalizable and robust to pedestrian mobility data limitations. In this study, we introduce a hybrid graph-based method for constructing behaviorally meaningful destination choice sets, coupled with a Transferable Graph Laplacian Gravity Network (TL-GNet), a learning-enhanced gravity model that integrates graph topology and spatial regularization to estimate pedestrian flows. Evaluated using household travel survey data from four cities—Melbourne and Brisbane (Australia), and Seattle and Chicago (USA)—our model consistently outperforms traditional and deep gravity models, particularly in predicting low-volume pedestrian flows. TL-GNet demonstrates strong spatial transferability, achieving significantly higher predictive accuracy across cities without retraining. The results highlight the potential of graph-informed models to support pedestrian planning in data-scarce urban environments and advance transferable approaches to modeling active and sustainable transport.
## Run the codes
Make sure the following Python packages are installed:

Available in `requirement.text` file.

### Run destination choice set generation
To run the `Destination_ChoiceSet_Generation.ipynb`, the following are required:

1. A shapefile of the study area

2. The flow data, which in this case is the Household Travel Survey

Both are provided in the file: "Choice Set Generation Data."

Note: The aggregation level of the shapefile and the flow data must be the same, and they must share a common Code ID.

The code includes three approaches for choice set generation:

1. Graph-based approach

2. Network distance-based approach

3. Hybrid approach
### Run TL-GNet
#### Data processing
All data for the four cities mentioned in the abstract are pre-processed and available in the "Processed Data" folder.

If you wish to start from raw data, you can use the script `data_processing.py` for preprocessing. However, it is important to ensure that other variables such as population, number of stations, number of links per node, intersection count, land use proportions (commercial, educational, industrial, transport, and water), POIs, and any additional features you wish to include—are added to the data frames beforehand.
#### Main model
The main model is implemented in `Laplacian_NN_MPS.py`, which:

- Includes feature engineering and graph topology calculations

- Constructs and saves the model as a pickle file

- Trains the model using 5-fold cross-validation

- 80% of data for training

- 20% for testing

You can load and evaluate the trained models using `Laplacian_run_model.ipynb`, which includes different hyperparameter configurations (e.g., epochs, λ values). You can modify these parameters based on your dataset. The `Transferability-TLGNet.ipynb` is used to load trained models and evaluate their transferability across different cities.

All the following files should be in the same directory when running the code:

`data_processing.py`

`Laplacian_NN_MPS_Sparsemax.py`

`Laplacian_run_model.ipynb`

`Transferability-TLGNet.ipynb`

Required data files

### Data availability
#### Household Travel Survey Data
Melbourne, Australia: https://discover.data.vic.gov.au/dataset/victorian-integrated-survey-of-travel-and-activity-vista

Brisbane, Australia: https://www.data.qld.gov.au/dataset/queensland-household-travel-survey-series/resource/f10735f3-3d76-47b7-ab17-1b95c4ecbc16

Seattle, USA: https://nhts.ornl.gov/

Chicago, USA: https://cmap.illinois.gov/news-updates/my-daily-travel-survey-underway-this-fall/

## Model Card
See [modelcard.md](modelcard.md) for full model documentation.

## License
This project is [License](LICENSE) under the MIT License.


