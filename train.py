import pandas as pd
import collections
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import random

from data_loaders import PairedMRIDataset
from model import Simple3DCNN


def train(
    epochs = 2,
    batch_size = 4,
    lr = 1e-3,
    num_classes = 4
):

    labels_file_name = "../uno_grad/fold_clean.csv"
    data_directory = "/data/amciilab/dhiego/headache_dataset_2026/"

    labels_file = pd.read_csv(labels_file_name)
    dic = labels_file.set_index('ID')['Class'].to_dict()
    labels = collections.OrderedDict(sorted(dic.items()))
    labels = {f"{k}.nii.gz": v for k, v in labels.items()}
    for k, v in labels.items():
        if v == 'HC_MIXED' or v == 'HC':
            labels[k] = 0
        elif v == 'PPTH':
            labels[k] = 1  
        elif v == 'PTH':
            labels[k] = 2
        elif v == 'MCM':
            labels[k] = 3
    
   
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
      
    train_ids = labels_file[labels_file['Split'].str.lower() == 'train']['ID'].tolist()
    train_ids = [f'{x}.nii.gz' for x in train_ids]
    
    dataset = PairedMRIDataset(data_directory, labels, train_ids)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model = Simple3DCNN(num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss().to(device)
    
    lambda_cons = 0.5#0.10
    lambda_bg = 0.5#0.05
    
    for epoch in range(epochs):
    
        model.train()
        total_loss = 0.0
    
        for x, mask, y, _ in loader:
    
            x = x.to(device)
            mask = mask.to(device)
            y = y.to(device).long()
    
            optimizer.zero_grad()
    
            # normal prediction
            logits = model(x)
    
            cls_loss = criterion(logits, y)
    
            # consistency loss
            # brain-only image
            x_brain = x * mask
    
            logits_brain = model(x_brain)
    
            consistency_loss = F.mse_loss(
                torch.softmax(logits, dim=1),
                torch.softmax(logits_brain, dim=1)
            )
    
            # background loss
            # background-only image
            x_bg = x * (1 - mask)
    
            logits_bg = model(x_bg)
    
            probs_bg = torch.softmax(logits_bg, dim=1)
    
            uniform = torch.ones_like(probs_bg)
            uniform = uniform / probs_bg.shape[1]
    
            bg_loss = F.kl_div(
                probs_bg.log(),
                uniform,
                reduction='batchmean'
            )
    
            # total loss
            loss = (
                cls_loss
                + lambda_cons * consistency_loss
                + lambda_bg * bg_loss
            )
    
            loss.backward()
            optimizer.step()
    
            total_loss += loss.item()
    
        avg_loss = total_loss / len(loader)
       
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f}")

    return model, labels
