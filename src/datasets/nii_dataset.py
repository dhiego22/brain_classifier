class NiiDataset(Dataset):
    def __init__(self, data_dir, labels, files):
        self.data_dir = data_dir
        self.labels = labels
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file = self.files[idx]
        img = nib.load(os.path.join(self.data_dir, file)).get_fdata()
        img = np.expand_dims(img, axis=0)  # Add channel dimension
        label = self.labels[file]
        return torch.tensor(img, dtype=torch.float32), torch.tensor(label, dtype=torch.long), file  
