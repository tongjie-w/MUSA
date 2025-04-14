import os
import numpy as np
import torch
import torch.optim as optim
from sksurv.metrics import cumulative_dynamic_auc,concordance_index_censored,concordance_index_ipcw
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from Net import he_initialize,negative_log_likelihood_loss, DeepSeq
from Preprocess import find_observation_time_range
from torch.utils.data import DataLoader
import pandas as pd
import glob
from torch.utils.data import Dataset
import pickle
import argparse

num_epochs = 500
time_points = np.array([0, 180, 360, 540,720, 900 ,1080, 1800,2700,3600])
num_points = len(time_points)
parser = argparse.ArgumentParser(description="Run tabular feature extraction")
parser.add_argument('--fold', type=int, required=True, help='K-fold index to use ( 0-5)')
args = parser.parse_args()
fold = args.fold
surv=pd.read_csv('/media/tongjie/Storage/data/processed_data/glioma/meta/RNAMaps.csv',index_col=0)[['RNA seq','Overall survival']].dropna(how='any')
# surv = surv[~surv['RNA seq'].isin(columns_to_exclude)]


def match_matrix(indices_list):
    pt_folder = '/home/tongjie/Documents/hyenaDNA/alt_ori_pt/*'
    matrices = {}
    max_length = 0
    for filename in glob.glob(pt_folder):
        path_number = filename.replace('.pt', '').replace('/home/tongjie/Documents/hyenaDNA/alt_ori_pt/', '')
        if path_number in indices_list:
            matrix = torch.load(os.path.join(pt_folder, filename))
            matrices[path_number] = matrix
            max_length = max(max_length, matrix.shape[0])
    matched_matrices = []
    survivals = []
    attention_masks = []
    # path_list = []
    for path_number, matrix in matrices.items():
        if path_number in surv['RNA seq'].values:
            survival = surv[surv['RNA seq'] == path_number]['Overall survival'].iloc[0]
            survivals.append(survival)
            pad_length = max_length - matrix.shape[0]
            padded_matrix = torch.nn.functional.pad(matrix, (0, 0, 0, pad_length))
            attention_mask = torch.cat([torch.ones(matrix.shape[0]), torch.zeros(pad_length)])
            matched_matrices.append(padded_matrix)
            attention_masks.append(attention_mask)
            # path_list.append(path_number)
    return matched_matrices,attention_masks,survivals
class SurvivalDataset(Dataset):
    def __init__(self, array):
        self.matrices,self.masks,self.survivals = array
        # self.masks = masks
        # self.survivals = survivals
        self.events= np.ones_like(self.survivals)
        # self.path_numbers = path_number 

    def __len__(self):
        return len(self.matrices)

    def __getitem__(self, idx):
        matrix = self.matrices[idx]
        mask = self.masks[idx]
        survival = self.survivals[idx]
        events = self.events[idx]
        # path_number = self.path_numbers[idx]  
        return matrix, mask, survival, events
def LoadIndices(indice_file):
    with open(indice_file,'rb') as f:
        indices = pickle.load(f)
    train_id=indices['train']['rna'].values
    test_id=indices['test']['rna'].values
    return train_id,test_id
indice_file='/home/tongjie/Documents/multimodal/matched_gbm/kfold/index/{}_fold_indices.pkl'.format(fold)

train_indices_list,test_indices_list = LoadIndices(indice_file)

train_dataset = SurvivalDataset(match_matrix(train_indices_list))
test_dataset = SurvivalDataset(match_matrix(test_indices_list))
def training(train_loader,train_structured_event,test_loader,model_path_folder):
    threshold = 0.7
    best_auc=0
    os.makedirs(model_path_folder,exist_ok=True)
    output_path = os.path.join(model_path_folder,'print.log')
    file = open(output_path, 'w+')
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for data, masks, survival,event in train_loader:
            data,survival,event,masks=data.to('cuda'),survival.to('cuda'),event.to('cuda'),masks.to('cuda')
            outputs,_, attention_map= model(data,masks)
            loss,_,_ = negative_log_likelihood_loss(outputs, survival,event,time_points)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss/len(train_loader)}"   )
        model.eval()
        with torch.no_grad():
            val_loss = 0
            log_cumulative_hazard_vali=[]
            for data, masks, survival,event  in test_loader:
                data,survival,event,masks=data.to('cuda'),survival.to('cuda'),event.to('cuda'),masks.to('cuda')
                outputs,_, attention_map= model(data,masks)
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
            print(f"Validation Loss: {val_loss/len(test_loader)}"   )
            val_structured_event = np.array([(e, t) for e, t in zip(vali_event, vali_survivals)],
                                        dtype=[('Status', bool), ('Survival_in_days', float)])
            intersection_range,indices = find_observation_time_range(time_points,val_structured_event)
            observe_hazard_points=log_cumulative_hazard_vali[:,:-1] 
            val_auc, mean_val_auc = cumulative_dynamic_auc(train_structured_event, val_structured_event, 
                                                        observe_hazard_points[:,indices], intersection_range)
            c_harrell = [concordance_index_censored(val_structured_event['Status'], val_structured_event['Survival_in_days'], c_index) for c_index in observe_hazard_points[:,indices].T]
            c_uno = [concordance_index_ipcw(train_structured_event, val_structured_event, c_index) for c_index in observe_hazard_points[:,indices].T]
            print(f"Validation Time-Dependent ROC AUC at  {val_auc} "   )
            print(f"Validation Time-Dependent ROC AUC at  {mean_val_auc} \t"   )
            print(f"  c_harrell is {c_harrell}; c_uno is {c_uno}  \t"   )

        if mean_val_auc >= threshold:
            model_path=os.path.join(model_path_folder,'{}.pt'.format(epoch))
            threshold += 0.005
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
    for _, _,survival, _ in trainloader:
        survival_times = survival
        train_survivals.extend(survival_times.cpu().numpy())  
    train_events = [True] * len(train_survivals)
    train_structured_event = np.array(list(zip(train_events, train_survivals)), dtype=[('Status', bool), ('Survival_in_days', float)])
    return train_structured_event
train_loader = DataLoader(train_dataset, batch_size=30, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=14, shuffle=False)
train_structured_event = retrieve_train_structure(train_loader)
model=DeepSeq(hidden_sizes_phi=[256,128],hidden_sizes_rho=[128,64,32],num_intervals=num_points).to('cuda')
he_initialize(model)
optimizer = optim.Adagrad(model.parameters(), lr=0.05)
model_path='/home/tongjie/Documents/multimodal/matched_gbm/kfold/kfold_seq/{}'.format(str(fold))
training(train_loader,train_structured_event,test_loader,model_path)