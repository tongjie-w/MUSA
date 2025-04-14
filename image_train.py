import os
import cv2  # Import cv2 for handling image files
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import torch.optim as optim
from sksurv.metrics import cumulative_dynamic_auc,concordance_index_censored,concordance_index_ipcw
from torch.utils.data import DataLoader
from Net import he_initialize,negative_log_likelihood_loss, ImgCNNWithAttention
from Preprocess import find_observation_time_range
import argparse
parser = argparse.ArgumentParser(description="Run tabular feature extraction")
parser.add_argument('--fold', type=int, required=True, help='K-fold index to use ( 0-5)')
args = parser.parse_args()
fold = args.fold
data_folder = '/home/tongjie/Documents/multimodal/matched_gbm/tma_map' # Updated to point to the image files directory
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
        
        # Convert lists to tensors
        self.data_tensor = torch.stack(self.preprocessed_data)
        self.survival_tensor = torch.tensor(self.preprocessed_survivals)
        self.event_tensor = torch.tensor(self.preprocessed_events)

    def __len__(self):
        return len(self.data_tensor)

    def __getitem__(self, idx):
        return self.data_tensor[idx], self.survival_tensor[idx], self.event_tensor[idx]
import pickle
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

num_epochs = 300
time_points = np.array([0, 180, 360, 540,720, 900 ,1080, 1800,2700,3600])
num_points = len(time_points)
def sort_batch_by_survival(data, survival, event):
    # 根据survival进行排序，返回排序后的数据、survival和event
    # 使用argsort获取排序后的索引，然后用这些索引对原始数据进行排序
    _, sorted_indices = survival.sort(descending=True)
    sorted_data = data[sorted_indices]
    sorted_survival = survival[sorted_indices]
    sorted_event = event[sorted_indices]
    return sorted_data, sorted_survival, sorted_event

def training(train_loader,train_structured_event,test_loader,model_path_folder):
    threshold = 0.7
    best_auc=0
    os.makedirs(model_path_folder,exist_ok=True)
    output_path = os.path.join(model_path_folder,'print.log')
    file = open(output_path, 'w+')
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for data, survival, event in train_loader:
            data,survival,event=data.to('cuda'),survival.to('cuda'),event.to('cuda')
            data, survival, event = sort_batch_by_survival(data, survival, event)
            outputs,_,_= model(data)
            loss,_,_ = negative_log_likelihood_loss(outputs, survival,event,time_points)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss/len(train_loader)}"  )
        model.eval()
        with torch.no_grad():
            val_loss = 0
            log_cumulative_hazard_vali=[]
            for data, survival, event in test_loader:
                data, survival, event = data.to('cuda'),survival.to('cuda'),event.to('cuda')
                data, survival, event = sort_batch_by_survival(data, survival, event)
                outputs,_,_= model(data)
                x = max(train_structured_event['Survival_in_days'])
                adjusted_survival = torch.where(survival > x, torch.tensor([x], device='cuda'), survival) #不允许validation的survival time能观测到 training dataset最大值之后还死了
                adjusted_event = torch.where(survival > x, torch.tensor([0], device='cuda'), event) #于是调整event到最大值时为0
                loss,log_cumulative_hazard,max_hazard = negative_log_likelihood_loss(outputs, adjusted_survival,adjusted_event,time_points)
                log_cumulative_hazard_tmp=log_cumulative_hazard.cpu().detach().numpy()
                
                val_loss += loss.item()
                if len(log_cumulative_hazard_vali)==0:
                    log_cumulative_hazard_vali=log_cumulative_hazard_tmp
                    c_index_hazard = log_cumulative_hazard_tmp[:,-1]
                    vali_survivals=adjusted_survival.cpu().numpy()
                    vali_event=adjusted_event.cpu().numpy()
                    max_H=max_hazard.cpu().numpy()
                else:
                    vali_event=np.concatenate((vali_event, adjusted_event.cpu().numpy()))
                    vali_survivals=np.concatenate((vali_survivals,adjusted_survival.cpu().numpy()))
                    c_index_hazard = np.concatenate((c_index_hazard,log_cumulative_hazard_tmp[:,-1]))
                    log_cumulative_hazard_vali=np.concatenate((log_cumulative_hazard_vali, log_cumulative_hazard_tmp))
                    max_H=np.concatenate((max_H, max_hazard.cpu().numpy()))
            print(f"Validation Loss: {val_loss/len(test_loader)}"  )
            val_structured_event = np.array([(e, t) for e, t in zip(vali_event, vali_survivals)],
                                        dtype=[('Status', bool), ('Survival_in_days', float)])
            intersection_range,indices = find_observation_time_range(time_points,val_structured_event)
            observe_hazard_points=log_cumulative_hazard_vali[:,:-1] 
            val_auc, mean_val_auc = cumulative_dynamic_auc(train_structured_event, val_structured_event, 
                                                        observe_hazard_points[:,indices], intersection_range)
            c_harrell = [concordance_index_censored(val_structured_event['Status'], val_structured_event['Survival_in_days'], c_index) for c_index in observe_hazard_points[:,indices].T]
            c_uno = [concordance_index_ipcw(train_structured_event, val_structured_event, c_index) for c_index in observe_hazard_points[:,indices].T]
            print(f"Validation Time-Dependent ROC AUC at  {val_auc} "  )
            print(f"Validation Time-Dependent ROC AUC at  {mean_val_auc} \t"  )
            print(f"  c_harrell is {c_harrell}; c_uno is {c_uno}  \t"  )

        if mean_val_auc >= threshold:
            model_path=os.path.join(model_path_folder,'{}.pt'.format(epoch))
            threshold += 0.002
            torch.save(model.state_dict(), model_path)
        elif best_auc < mean_val_auc :
            dictionary=model.state_dict()
            best_auc=mean_val_auc
    model_path=os.path.join(model_path_folder,'{}.pt'.format(best_auc))
    torch.save(dictionary, model_path)
    file.close()
    return
def retrieve_train_structure(trainloader):
    train_survivals = []
    for _, survival, _ in trainloader:
        survival_times = survival
        train_survivals.extend(survival_times.cpu().numpy())  
    train_events = [True] * len(train_survivals)
    train_structured_event = np.array(list(zip(train_events, train_survivals)), dtype=[('Status', bool), ('Survival_in_days', float)])
    return train_structured_event

    

n_splits = 6  # Number of folds
random_state=8
# kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
# fold_perf = {"train_loss": [], "val_loss": [], "val_auc": []}
# for i in range(5):

train_loader = DataLoader(train_dataset, batch_size=12, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
train_structured_event = retrieve_train_structure(train_loader)
# model = ImgCNNWithAttention(input_dim=3,num_classes=num_points).to('cuda') #input is not RGB 
model = ImgCNNWithAttention(input_dim=6,num_classes=num_points).to('cuda') # feature encoding
he_initialize(model)
optimizer = optim.Adagrad(model.parameters(), lr=0.01)
model_path='/home/tongjie/Documents/multimodal/matched_gbm/kfold/kfoldResult_image/{}'.format(str(fold))
training(train_loader,train_structured_event,test_loader,model_path)


