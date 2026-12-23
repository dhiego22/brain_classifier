from evaluation import evaluate_classifier
import pandas as pd
from data_loaders import PairedMRIDataset
from torch.utils.data import DataLoader
import torch

def test(data_directory, labels_file_name, model, labels, num_classes, class_names):

    labels_file = pd.read_csv(labels_file_name)
    test_ids = labels_file[labels_file['Set'] == 'Test']['ID'].tolist()
    test_ids = [f'{x}' for x in test_ids]
    
    dataset = PairedMRIDataset(data_directory, labels, test_ids)
    test_loader = DataLoader(dataset, batch_size=1, shuffle=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    evaluate_classifier(
        model,
        test_loader,
        device,
        num_classes,
        class_names    
    )
    return test_loader

