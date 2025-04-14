from Preprocess import CustomMultiModalDataset
import pickle
import numpy as np
import pandas as pd
import torch.optim as optim
import os
from torch.utils.data import DataLoader
import numpy as np
from Net import MultimodalNet,he_initialize,retrieve_train_structure,TrainTest
import argparse

parser = argparse.ArgumentParser(description="Multimodal feature fusion using pretrained features.")
parser.add_argument('--img', type=str, required=True, help='Path to the image modality feature file (.pt)')
parser.add_argument('--seq', type=str, required=True, help='Path to the sequence modality feature file (.pt)')
parser.add_argument('--tabular', type=str, required=True, help='Path to the tabular modality feature file (.pt)')

args = parser.parse_args()

# Access the arguments
img = args.img
seq = args.seq
tabular = args.tabular


#Load label mapping
tma_df = pd.read_csv('/home/tongjie/Documents/multimodal/mapRNATMA.csv', index_col='Unnamed: 0')
tma_map = pd.Series(tma_df['rna'].values, index=tma_df['Spot number']).to_dict()
# Function to load a pickle file

def preprocess_img_data(data):
    updated_data = []
    for item in data:
        try:
            path_number = tma_map[item[0].item()]
            updated_tuple = (str(path_number),) + item[1:]  # Assuming the updated sample_id should be a string
            updated_data.append(updated_tuple)
        except KeyError:
            continue
    return updated_data
def load_pickle_to_list(file_path):
    with open(file_path, 'rb') as f:
        data_list = pickle.load(f)
    training=data_list['train']
    testing=data_list['test']
    return training, testing
def load_list_to_dict(data_list):
    return {item[0]: (item[1], item[2]) for item in data_list}
def load_multimodal(img,seq,tabular):

    seq_data = load_list_to_dict(seq[0])
    tabular_data = load_list_to_dict(tabular)
    img_data = preprocess_img_data(img[0])
    img_data_dict = {item[0]: (item[1], item[2]) for item in img_data}
    common_sample_ids = set(img_data_dict.keys()) & set(seq_data.keys()) & set(tabular_data.keys())

    dataset = CustomMultiModalDataset(img_data_dict, seq_data, tabular_data)
    return dataset,common_sample_ids
training_list_img,testing_list_img=load_pickle_to_list(img)
training_list_seq,testing_list_seq=load_pickle_to_list(seq)
training_list_tabular,testing_list_tabular=load_pickle_to_list(tabular)
training_dataset, training_matched_id=load_multimodal(training_list_img,training_list_seq,training_list_tabular)
testing_dataset,testing_matched_id=load_multimodal(testing_list_img,testing_list_seq,testing_list_tabular)

num_epochs = 4000
time_points = np.array([0, 180, 360, 540,720, 900 ,1080, 1800,2700,3600])
num_points = len(time_points)
for i in ['img_data','seq_data','tabular_data']:
    input_keys=[i]
    train_loader = DataLoader(training_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(testing_dataset, batch_size=16, shuffle=False)
    train_structured_event = retrieve_train_structure(train_loader)
    model = MultimodalNet(num_classes=10,input_sizes=[training_dataset[0][i].shape[0] for i in input_keys]).to('cuda')
    he_initialize(model)
    optimizer = optim.Adagrad(model.parameters(), lr=0.008)
    training=TrainTest(optimiser=optimizer,model=model,input_keys=input_keys)
    # model_path='/home/tongjie/Documents/multimodal/kfoldResult_128/{}'.format(img.split('/')[-1].split('.pt.pkl')[0]+'+'+tabular.split('/')[-1].split('.pt.pkl')[0]+'+'+seq.split('/')[-1].split('.pt.pkl')[0])
    for i in range(num_epochs):
        training.training(train_loader,i,)
        training.evaluate_model(test_loader=val_loader,train_structured_event=train_structured_event)
    
            # img,seq,tabular,survival=batch['img_data'].to('cuda'), batch['seq_data'].to('cuda'), batch['tabular_data'].to('cuda'),batch['survival'].to('cuda')
