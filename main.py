from train import train
from test import test
from explain import explain

# PARAMETERS
data_directory = "data/"
labels_file_name = "../labels.csv"
epochs = 10
batch_size = 4
lr = 1e-3
num_classes = 2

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
                    labels)

print("Generating saliency maps...")
explain(model, test_loader)
