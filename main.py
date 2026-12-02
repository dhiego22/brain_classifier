from train import train
from test import test
from explain import explain

model, labels = train(  epochs = 1,
        batch_size = 1,
        lr = 1e-3,
        num_classes = 4)
val_loader = test(model, labels)
explain(model, val_loader)
