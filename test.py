from evaluation import evaluate_classifier

def test(
    test_ids = fold[fold['Split'].str.lower() == 'test']['ID'].tolist()
    test_ids = [f'{x}.nii.gz' for x in test_ids]
    
    dataset = PairedMRIDataset(directory, labels, test_ids)
    val_loader = DataLoader(dataset, batch_size=1, shuffle=True)
    
    model.eval()
    evaluate_multiclass_classifier(
        model,
        val_loader,
        device,
        num_classes=4,
        class_names=['HC', 'PPTH', 'APTH', 'MIG']
    
    )
)
