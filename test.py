from evaluation import evaluate_classifier
import pandas as pd
from data_loaders import PairedMRIDataset
from torch.utils.data import DataLoader
import torch

def test(model, labels):

    labels_file_name = "../uno_grad/fold_clean.csv"
    data_directory = "/data/amciilab/dhiego/headache_dataset_2026/"

    labels_file = pd.read_csv(labels_file_name)
    test_ids = labels_file[labels_file['Split'].str.lower() == 'test']['ID'].tolist()
    test_ids = [f'{x}.nii.gz' for x in test_ids]
    
    dataset = PairedMRIDataset(data_directory, labels, test_ids)
    val_loader = DataLoader(dataset, batch_size=1, shuffle=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    evaluate_classifier(
        model,
        val_loader,
        device,
        num_classes=4,
        class_names=['HC', 'PPTH', 'APTH', 'MIG']
    
    )
    return val_loader
