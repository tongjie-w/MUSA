from Net import AttentionSurvivalNet
import torch
import pandas as pd
from Preprocess import feature_reduction
import pickle
from sklearn.preprocessing import StandardScaler,Normalizer
import torch
import argparse
import numpy as np
from torch.utils.data import Dataset, DataLoader

parser = argparse.ArgumentParser(description="Run tabular feature extraction")
parser.add_argument('--fold', type=int, required=True, help='K-fold index to use ( 0-5)')
args = parser.parse_args()
fold = args.fold

time_points = np.array([0, 180, 360, 540,720, 900 ,1080,1800, 2700,3600])
input_shape=20000
num_points = len(time_points)
class CustomDataset(Dataset):
    def __init__(self, rna_tensor, T_tensor, E_tensor, indices):
        self.rna_tensor = rna_tensor
        self.T_tensor = T_tensor
        self.E_tensor = E_tensor
        self.indices = indices

    def __len__(self):
        return len(self.rna_tensor)

    def __getitem__(self, idx):
        return self.rna_tensor[idx], self.T_tensor[idx], self.E_tensor[idx], self.indices[idx]
def DFExtraction(df):
    rna=Normalizer().fit_transform(df[df.columns[:-2]])
    T=df['survival'].values
    E=df['event'].values
    rna_tensor = torch.tensor(rna, dtype=torch.float32)
    T_tensor = torch.tensor(T, dtype=torch.float32)
    E_tensor = torch.tensor(E, dtype=torch.float32)

    return rna_tensor,T_tensor,E_tensor,df.index
def LoadIndices(df,indice_file):
    with open(indice_file,'rb') as f:
        indices = pickle.load(f)
    
    train_id=indices['train']['rna'].values
    test_id=indices['test']['rna'].values
    df_train=df.loc[train_id]
    df_test=df.loc[test_id]
    X_train, T_train, E_train, train_indices = DFExtraction(df_train)
    X_val, T_val, E_val, val_indices = DFExtraction(df_test)

    train_dataset = CustomDataset(X_train, T_train, E_train, train_indices)
    val_dataset = CustomDataset(X_val, T_val, E_val, val_indices)
    return train_dataset,val_dataset
df = pd.read_csv('/home/tongjie/Documents/multimodal/matched_data/tabular/rna_profilling.csv',index_col='Unnamed: 0')
df_feature = feature_reduction(df[df.columns[:-3]],20000)
df_feature = pd.concat([df_feature,df[df.columns[-3:-1]]], axis=1)
indice_file='/home/tongjie/Documents/multimodal/matched_gbm/kfold/index/{}_fold_indices.pkl'.format(fold)
train_dataset,val_dataset = LoadIndices(df_feature,indice_file)
train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
test_loader = DataLoader(val_dataset, batch_size=1)
def training(test_loader,model):
    outputs_list = []
    survival_list = []
    path_numbers_list = []
    model.eval()
    with torch.no_grad():
        for data, survival,event,id in test_loader:
            data, survival, event = data.to('cuda'),survival.to('cuda'),event.to('cuda')
            outputs, linear= model(data)
            outputs_list.append(linear.cpu().numpy())  # Adjust as needed
            survival_list.append(survival.cpu().item())  # Adjust as needed
            path_numbers_list.append(id)  # No need to adjust if path_number is already a string or proper format
            
    combined_results = [(path_num[0], surv, output) for path_num, surv, output in zip(path_numbers_list, survival_list, outputs_list)]
    return combined_results
output_dict = {}
# output_dict['train'] =  training(train_loader,model)
# output_dict['test'] =  training(val_loader,model)
model = AttentionSurvivalNet(input_shape,num_points).to('cuda')
paths='/home/tongjie/Documents/multimodal/matched_gbm/kfold/kfold_tabular/{}/*.pt'.format(fold)
for i in glob.glob(paths):
    model.load_state_dict(torch.load(i))
    output_dict['train']=training(train_loader,model)
    output_dict['test']=training(test_loader,model)
    basename=i.split('kfold_')[1]
    base_type=basename.split('/')[0]
    save_path='/home/tongjie/Documents/multimodal/matched_gbm/pretrained/{}/'.format(basename.split('/')[1])+basename.split('/')[0]+'_'+basename.split('/')[2]
    with open(save_path, 'wb') as file:
        pickle.dump(output_dict, file)