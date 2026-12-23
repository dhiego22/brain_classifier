from train import train
from test import test
from explain import explain

# PARAMETERS
data_directory = "data/"
labels_file_name = "metadata.csv"
epochs = 10
batch_size = 4
lr = 1e-3
num_classes = 3
class_names=['class_1', 'class_2', 'class_3']
gradcam_dir = 'gradcam'

print("Training...")
model, labels = train(
                    data_directory, 
                    labels_file_name, 
                    epochs, 
                    batch_size, 
                    lr, 
                    num_classes)

print("Evaluating...")
test_loader = test(
                    data_directory, 
                    labels_file_name, 
                    model, 
                    labels,
                    num_classes,
                    class_names)

print("Generating saliency maps...")
explain(data_directory, model, test_loader, class_names, gradcam_dir)
