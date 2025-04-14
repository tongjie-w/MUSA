import torch
import pandas as pd
from sksurv.metrics import cumulative_dynamic_auc,concordance_index_censored,concordance_index_ipcw
from Net import he_initialize,negative_log_likelihood_loss
from Preprocess import find_observation_time_range,feature_reduction
import pickle
from sklearn.preprocessing import StandardScaler,Normalizer
from torch.utils.data import  TensorDataset
import os
import numpy as np
import torch.optim as optim
from torch.utils.data import  DataLoader
from Net import AttentionSurvivalNet
import argparse

parser = argparse.ArgumentParser(description="Run tabular feature extraction")
parser.add_argument('--fold', type=int, required=True, help='K-fold index to use ( 0-5)')
args = parser.parse_args()
fold = args.fold
def DFExtraction(df):
    rna=Normalizer().fit_transform(df[df.columns[:-2]])
    T=df['survival'].values
    E=df['event'].values
    rna_tensor = torch.tensor(rna, dtype=torch.float32)
    T_tensor = torch.tensor(T, dtype=torch.float32)
    E_tensor = torch.tensor(E, dtype=torch.float32)

    return rna_tensor,T_tensor,E_tensor
def LoadIndices(df,indice_file):
    with open(indice_file,'rb') as f:
        indices = pickle.load(f)
    
    train_id=indices['train']['rna'].values
    test_id=indices['test']['rna'].values
    df_train=df.loc[train_id]
    df_test=df.loc[test_id]
    X_train, T_train, E_train = DFExtraction(df_train)
    X_val, T_val, E_val = DFExtraction(df_test)

    train_dataset = TensorDataset(X_train, T_train, E_train)
    val_dataset = TensorDataset(X_val, T_val, E_val)
    return train_dataset,val_dataset
df = pd.read_csv('/home/tongjie/Documents/multimodal/matched_data/tabular/rna_clinic.csv',index_col='Unnamed: 0')
df_feature = feature_reduction(df[df.columns[:-3]],20000)
df_feature = pd.concat([df_feature,df[df.columns[-3:-1]]], axis=1)
indice_file='/home/tongjie/Documents/multimodal/matched_gbm/kfold/index/{}_fold_indices.pkl'.format(fold)
train_dataset,val_dataset = LoadIndices(df_feature,indice_file)

device='cuda'
input_shape=20000

num_epochs=200
time_points = np.array([0, 180, 360, 540,720, 900 ,1080,1800, 2700,3600])

num_points = len(time_points)

def training(train_loader,train_structured_event,test_loader,model_path_folder):
    threshold = 0.75
    best_auc=0
    os.makedirs(model_path_folder,exist_ok=True)
    output_path = os.path.join(model_path_folder,'print.log')
    file = open(output_path, 'w+')
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for data, survival, event in train_loader:
            data,survival,event=data.to('cuda'),survival.to('cuda'),event.to('cuda')
            outputs, _= model(data)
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
                outputs, _= model(data)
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
            threshold += 0.02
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

train_loader = DataLoader(train_dataset, batch_size=30, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)
train_structured_event = retrieve_train_structure(train_loader)

model = AttentionSurvivalNet(input_shape,num_points).to(device)
he_initialize(model)

optimizer = optim.Adagrad(model.parameters(), lr=0.005)
# model_path='/home/tongjie/Documents/tabular/kfoldResult{}/{}'.format(str(input_shape),str(fold))
model_path='/home/tongjie/Documents/multimodal/matched_gbm/kfold/kfold{}/{}'.format(str('_tabular'),str(fold))

training(train_loader,train_structured_event,val_loader,model_path)
