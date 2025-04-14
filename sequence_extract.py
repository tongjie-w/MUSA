import os
import torch
import pandas as pd
import glob
import numpy as np
from torch.utils.data import Dataset
import pickle
from Net import he_initialize,negative_log_likelihood_loss, DeepSeq
from torch.utils.data import DataLoader
import argparse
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
    path_list = []
    for path_number, matrix in matrices.items():
        if path_number in surv['RNA seq'].values:
            survival = surv[surv['RNA seq'] == path_number]['Overall survival'].iloc[0]
            survivals.append(survival)
            pad_length = max_length - matrix.shape[0]
            padded_matrix = torch.nn.functional.pad(matrix, (0, 0, 0, pad_length))
            attention_mask = torch.cat([torch.ones(matrix.shape[0]), torch.zeros(pad_length)])
            matched_matrices.append(padded_matrix)
            attention_masks.append(attention_mask)
            path_list.append(path_number)
    return matched_matrices,attention_masks,survivals,path_list
class SurvivalDataset(Dataset):
    def __init__(self, array):
        self.matrices,self.masks,self.survivals,self.path_numbers = array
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
        path_number = self.path_numbers[idx]  
        return matrix, mask, survival, events,path_number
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
train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
time_points = np.array([0 ,180, 360, 540,720, 900 ,1080, 1800,2700,3600])
num_points = len(time_points)
def training(test_loader, model):
    outputs_list = []
    attention_list = []
    survival_list = []
    path_numbers_list = []
    model.eval()
    with torch.no_grad():
        for data, masks, survival, event,path_number in test_loader:
            data, survival, event, masks = data.to('cuda'), survival.to('cuda'), event.to('cuda'), masks.to('cuda')
            outputs, concat, attention_map = model(data, masks)
            for output, surv, path_num in zip(outputs, survival, path_number):
                outputs_list.append(concat.cpu().numpy())  # Adjust as needed
                survival_list.append(surv.cpu().item())  # Adjust as needed
                path_numbers_list.append(path_num)  # No need to adjust if path_number is already a string or proper format
            attention_list.append(attention_map)  # Adjust as needed
    combined_results = [(path_num, surv, output) for path_num, surv, output in zip(path_numbers_list, survival_list, outputs_list)]
    return combined_results, attention_list

model=DeepSeq(hidden_sizes_phi=[256,128],hidden_sizes_rho=[128,64,32],num_intervals=num_points).to('cuda')
output_dict = {}
paths='/home/tongjie/Documents/multimodal/matched_gbm/kfold/kfold_seq/{}/*.pt'.format(fold)
for i in glob.glob(paths):
    model.load_state_dict(torch.load(i))
    output_dict['train']=training(train_loader,model)
    output_dict['test']=training(test_loader,model)
    basename=i.split('kfold_')[1]
    base_type=basename.split('/')[0]
    save_path='/home/tongjie/Documents/multimodal/matched_gbm/pretrained/{}/'.format(basename.split('/')[1])+basename.split('/')[0]+'_'+basename.split('/')[2]
    with open(save_path, 'wb') as file:
        pickle.dump(output_dict, file)