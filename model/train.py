import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, Dataloader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer


class Config:
    BATCH_SIZE = 64
    EPOCHS = 50
    LEARNING_RATE = 0.001
    RANDOM_SEED = 42
    MODEL_SAVE_PATH = "/output/bike_sharing_model.pth"
    PREPROCESSOR_SAVE_PATH = "preprocessor.joblib"
    
class BikeSharingDataset(Dataset):
    def __init__(self, features, targets):
        self.features = features
        self.targets = targets
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]
    
    
class BikeSharingModel(nn.Module):
    def __init__(self, input_size):
        super(BikeSharingModel, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
    
    
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        
        return x
    
def prepare_data():
    data = pd.read_csv('data/hour.csv')
    
    data = data.drop(['instant', 'dteday', 'casual', 'registered'], axis=1)

    X = data.drop('cnt', axis=1)
    y = data['cnt'].values
    
    categorical_features = ['season', 'yr', 'mnth', 'hr', 'holiday', 'weekday', 'workingday', 'weathersit']
    numerical_features = ['temp', 'atemp', 'hum', 'windspeed']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(), categorical_features)
        ])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y , random_state=Config.RANDOM_SEED, test_size=0.2)
    
    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)
    
    joblib.dump(preprocessor, Config.PREPROCESSOR_SAVE_PATH)
    
    return X_train, X_test, y_train, y_test


def train_model():
    torch.manual_seed(Config.RANDOM_SEED)
    
    X_train, X_test, y_train, y_test = prepare_data()
    
    X_train = torch.FloatTensor(X_train.toarray() if hasattr(X_train, 'toarray') else X_train)
    X_test = torch.FloatTensor(X_test.toarray() if hasattr(X_test, 'toarray') else X_test)
    y_train = torch.FloatTensor(y_train)
    y_test = torch.FloatTensor(y_test)
    
    train_dataset = BikeSharingDataset(X_train, y_train)
    test_dataset = BikeSharingDataset(X_test, y_test)
    
    train_loader = Dataloader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True)
    test_loader = Dataloader(test_dataset, batch_size=Config.BATCH_SIZE)
    
    model = BikeSharingModel(X_train.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
    
    for epoch in range(Config.EPOCHS):
        model.train()
        train_loss = 0.0
        
        for features , targets in train_loader:
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs.squeeze(), targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for features, targets in test_loader:
                outputs = model(features)
                loss = criterion(outputs.squeeze(), targets)
                test_loss += loss.item()
                
        print(f'EPOCH {epoch+1}/{Config.EPOCHS} - Train Loss {train_loss/len(train_loader):.4f} - Test Loss {test_loss/len(test_loader):.4f}')
        
    torch.save(model.state_dict(), Config.MODEL_SAVE_PATH)
    print(f'model saved to {Config.MODEL_SAVE_PATH}')
    
if __name__ == '__main__':
    train_model()
    
    
        
        
    



