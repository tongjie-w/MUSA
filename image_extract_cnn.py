import torch
import pandas as pd
from Net import  ImgCNNWithAttention
import pickle
import numpy as np
import glob
from torch.utils.data import Dataset, DataLoader
import argparse
import os
import cv2 

parser = argparse.ArgumentParser(description="Run tabular feature extraction")
parser.add_argument('--fold', type=int, required=True, help='K-fold index to use ( 0-5)')
args = parser.parse_args()
fold = args.fold
time_points = np.array([0, 180, 360, 540,720, 900 ,1080,1800, 2700,3600])
num_points = len(time_points)

data_folder = '/home/tongjie/Documents/multimodal/matched_gbm/tma_np' # Updated to point to the image files directory
map_df=pd.read_excel('/home/tongjie/Storage/data/raw_data/glioma/HE_TMA/TMA HE/Data for Javier, Grid.xlsx',sheet_name='Sheet2')
survival_df=pd.read_excel('/home/tongjie/Storage/data/raw_data/glioma/HE_TMA/TMA HE/Data for Javier, data.xlsx')
id_to_spot = pd.Series(map_df['patient ID'].values, index=map_df['Spot number']).to_dict()
spot_to_survival = pd.Series(survival_df['Overall survival'].values, index=survival_df['patient ID']).to_dict()
class ImageDataset(Dataset):
    def __init__(self, data_folder, id_to_spot, spot_to_survival,id_indices):
        self.data_paths = []
        self.id_to_spot = id_to_spot
        self.spot_to_survival = spot_to_survival
        
        # Load and preprocess data paths
        for f in os.listdir(data_folder):
            # if f.endswith(('.jpg', '.png')):
            if f.endswith(('.npz')):
                path = os.path.join(data_folder, f)
                file_id = os.path.splitext(os.path.basename(path))[0].split('_')[1]
                if int(file_id) in id_indices:
                    spot = self.id_to_spot[int(file_id)]
                    survival = self.spot_to_survival.get(spot, None)
                    if survival is not None and not np.isnan(survival):
                        self.data_paths.append(path)
        
        # Preprocess data
        self.preprocessed_data = []
        self.preprocessed_survivals = []
        self.preprocessed_events = []
        self.preprocessed_id=[]
        for path in self.data_paths:
            img = np.load(path)[36:3036, 36:3036]
            # img = cv2.imread(path)[36:3036, 36:3036]
            # img = img/255 # image is not rgb
            file_id = os.path.splitext(os.path.basename(path))[0].split('_')[1]
            spot = self.id_to_spot[int(file_id)]
            survival = self.spot_to_survival[spot]
            
            img_tensor = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)
            survival_tensor = torch.tensor(survival, dtype=torch.float32)
            event_tensor = torch.ones(survival_tensor.shape)
            
            self.preprocessed_data.append(img_tensor)
            self.preprocessed_survivals.append(survival_tensor)
            self.preprocessed_events.append(event_tensor)
            self.preprocessed_id.append(int(file_id))
        # Convert lists to tensors
        self.data_tensor = torch.stack(self.preprocessed_data)
        self.survival_tensor = torch.tensor(self.preprocessed_survivals)
        self.event_tensor = torch.tensor(self.preprocessed_events)

    def __len__(self):
        return len(self.data_tensor)

    def __getitem__(self, idx):
        return self.data_tensor[idx], self.survival_tensor[idx], self.event_tensor[idx],self.preprocessed_id[idx]

def LoadIndices(indice_file):
    with open(indice_file,'rb') as f:
        indices = pickle.load(f)
    train_id=indices['train']['Spot number'].values
    test_id=indices['test']['Spot number'].values
    return train_id,test_id
indice_file='/home/tongjie/Documents/multimodal/matched_gbm/kfold/index/{}_fold_indices.pkl'.format(fold)
data_folder = "/home/tongjie/Documents/multimodal/matched_gbm/tma"  # Update this with your actual data folder path
train_indices_list,test_indices_list = LoadIndices(indice_file)
train_dataset = ImageDataset(data_folder, id_to_spot, spot_to_survival,train_indices_list)
test_dataset = ImageDataset(data_folder, id_to_spot, spot_to_survival,test_indices_list)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=3)

def training(test_loader,model):
    outputs_list = []
    attention_list = []
    survival_list = []
    
    path_numbers_list = []
    model.eval()
    with torch.no_grad():
        for data, survival,event,id in test_loader:
            data, survival, event = data.to('cuda'),survival.to('cuda'),event.to('cuda')
            outputs, linear,attention_map= model(data)
            outputs_list.append(linear.cpu().numpy())  # Adjust as needed
            survival_list.append(survival.cpu().item())  # Adjust as needed
            path_numbers_list.append(id)  # No need to adjust if path_number is already a string or proper format
            attention_list.append(attention_map) 
    combined_results = [(path_num, surv, output) for path_num, surv, output in zip(path_numbers_list, survival_list, outputs_list)]
    return combined_results, attention_list
output_dict = {}
# model = ImgCNNWithAttention(input_dim=3,num_classes=num_points).to('cuda') #input is not RGB 
model = ImgCNNWithAttention(input_dim=6,num_classes=num_points).to('cuda') # feature encoding
paths='/home/tongjie/Documents/multimodal/matched_gbm/kfold/kfoldResult_image/{}/*.pt'.format(fold)
for i in glob.glob(paths):
    model.load_state_dict(torch.load(i))
    output_dict['train']=training(train_loader,model)
    output_dict['test']=training(test_loader,model)
    basename=i.split('kfoldResult_')[1]
    base_type=basename.split('/')[0]
    save_path='/home/tongjie/Documents/multimodal/matched_gbm/pretrained/{}/'.format(basename.split('/')[1])+basename.split('/')[0]+'_'+basename.split('/')[2]
    with open(save_path, 'wb') as file:
        pickle.dump(output_dict, file)