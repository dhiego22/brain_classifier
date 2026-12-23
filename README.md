# Brain Classifier
## Brain Classifier is a multiclass classification model built on a three-dimensional convolutional neural network (3D CNN) comprising three deep convolutional blocks. Spatial regularization is applied through 3D dropout after each block, while the training objective combines a standard classification loss with two additional regularization terms.

Link to the published manuscript -> https://www.sciencedirect.com/science/article/pii/S2666956026001248

## Features
- 3D CNN architecture
- Spatial regularization
- Regularization for training objective
- Multiple evaluation metrics 
- Saliency maps generation
- Brain region labeling
- Multiclass model

## Applications

Brain Classifier can be used for:
- Classify multiclass datasets
- Explain model decision-making

## Input Data

The framework expects any 3D brain datasets:

## Instructions
Step 1: Specify the parameters in the main.py file.

- data_directory: Directory path where the input data is stored.
- labels_file_name: Filename containing the corresponding class labels for each data sample. 'labels.csv' file is an example.
- epochs: Total number of epochs used during model training.
- batch_size: Number of samples processed per training batch.
- lr: Learning rate controlling the magnitude of model parameter updates (e.g., 0.001, 0.01, 0.1).
- num_classes: Number of distinct target classes in the classification task.
- class_names: List of class names corresponding to the target categories.
- gradcam_dir: Output directory for storing generated Grad-CAM saliency maps.

Step 2: Run 
 ```
 python main.py
 ```

 Step 3: Use the Jupyter Notebook 'atlas.ipynb' to perform segmentation and use the brain atlas to incorporate the brain regions in the saliency map.
