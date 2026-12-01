class Simple3DCNN(nn.Module):
    def __init__(self, num_classes=4, p_conv=0.05, p_fc=0.1):
        super().__init__()

        # Convs
        self.conv1 = nn.Conv3d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv3d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv3d(32, 64, 3, padding=1)


        self.pool = nn.MaxPool3d(2)

        # Dropouts
        self.drop3d_1 = nn.Dropout3d(p=p_conv)
        self.drop3d_2 = nn.Dropout3d(p=p_conv)
        self.drop3d_3 = nn.Dropout3d(p=p_conv)

        # Instead of flattening a huge tensor -> make feature size input-independent
        self.gap = nn.AdaptiveAvgPool3d(1) 
      
        # FC head
        self.fc1 = nn.Linear(64, 128)
        self.drop_fc = nn.Dropout(p=p_fc)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # Block 1
        x = self.pool(F.relu(self.conv1(x)))
        x = self.drop3d_1(x)

        # Block 2
        x = self.pool(F.relu(self.conv2(x)))
        x = self.drop3d_2(x)

        # Block 3
        x = self.pool(F.relu(self.conv3(x)))
        x = self.drop3d_3(x)

        # Global pooling + classifier
        x = self.gap(x).flatten(1)    
        x = F.relu(self.fc1(x))        
        x = self.drop_fc(x)
        x = self.fc2(x)               
        return x
