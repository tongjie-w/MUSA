import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
import pickle
def make_structure(arrays):
    data = [(bool(row[0]), float(row[1])) for row in arrays]
    dtype = [('Status', '?'), ('Survival_in_days', '<f8')]
    structured_array = np.array(data, dtype=dtype)
    return structured_array
def df2xy(df):
    Xt=df[df.columns[:-2]]
    y=make_structure(df[df.columns[[-1,-2]]].values)
    return Xt,y
def find_observation_time_range(time_points,structured_event):
    time_range_a=time_points[1:]
    structured_event=structured_event[structured_event['Status'] ==1]
    min_time = max(time_range_a[0],min(structured_event['Survival_in_days']))
    max_time = min(time_range_a[-1],max(structured_event['Survival_in_days']))
    time_range_b = [min_time,max_time]
    intersection_range = [x for x in time_range_a if time_range_b[0] <= x <= time_range_b[1]]
    indices = np.where((time_range_a >= time_range_b[0]) & (time_range_a <= time_range_b[1]))[0]
    return intersection_range,indices
def adapt_vali(y_train,y_vali):
    max_survival_y_train = np.max(y_train['Survival_in_days'])
    y_vali['Status'] = np.where(y_vali['Survival_in_days'] > max_survival_y_train, 0, y_vali['Status']) #于是调整event到最大值时为0
    y_vali['Survival_in_days']  = np.where(y_vali['Survival_in_days'] > max_survival_y_train, max_survival_y_train, y_vali['Survival_in_days']) #不允许validation的survival time能观测到 training dataset最大值之后还死了
    return y_vali
class StandardScaler:
    def __init__(self, mean=None, std=None, epsilon=1e-7):
        self.mean = mean
        self.std = std
        self.epsilon = epsilon
    def fit(self, values):
        dims = list(range(values.dim() - 1))
        self.mean = torch.mean(values, dim=dims)
        self.std = torch.std(values, dim=dims)
    def transform(self, values):
        return (values - self.mean) / (self.std + self.epsilon)
    def fit_transform(self, values):
        self.fit(values)
        return self.transform(values)
def feature_reduction(Xt,threshold):
    var_stat= Xt.var()/Xt.mean() #x_mean != 0
    cols_to_keep = var_stat.sort_values(ascending=False)[:threshold].index
    Xt = Xt[cols_to_keep]
    return Xt
class PreprocessedDataset(Dataset):
    def __init__(self, data_tensor, survival_tensor, event_tensor):
        self.data = data_tensor
        self.survival = survival_tensor
        self.event = event_tensor

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.survival[idx], self.event[idx]


class CustomMultiModalDataset(Dataset):
    def __init__(self, img_data_dict, seq_data, tabular_data):
        self.keys = [key for key in img_data_dict.keys() if key in seq_data and key in tabular_data]
        self.img_data_dict = img_data_dict
        self.seq_data = seq_data
        self.tabular_data = tabular_data
    def __len__(self):
        return len(self.keys)
    def __getitem__(self, idx):
        key = self.keys[idx]
        img_data = self.img_data_dict[key]
        seq = self.seq_data[key]
        tabular = self.tabular_data[key]
        
        return {
            'key': key,  # Optionally include the key for reference
            'survival':img_data[0],
            'img_data': img_data[1][0],
            'seq_data': seq[1][0],
            'tabular_data': tabular[1][0]
        }
def load_pickle(file_path):
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    return data
def load_pickle_to_dict(file_path):
    with open(file_path, 'rb') as f:
        data_list = pickle.load(f)
    return {item[0]: (item[1], item[2]) for item in data_list}

class LoadingModel:
    def __init__(self,file,model=None):
        self.preprocessed_data, self.preprocessed_survivals, self.preprocessed_events = torch.load(file)
        # self.model=torch.load

    def __len__(self):
        return len(self.preprocessed_survivals)
    def process_data(self,preprocessed_data,preprocessed_survivals,preprocessed_events,batch_size,shuffle_,train_indices=None):
        if train_indices is None:
            train_indices=len(preprocessed_survivals)
        train_data = preprocessed_data[train_indices]
        self.input_type_size=train_data.dim()
        if self.input_type_size== 3:
            train_data = train_data.unsqueeze(1) 
        train_survivals = preprocessed_survivals[train_indices]
        train_events = preprocessed_events[train_indices]
        train_dataset = PreprocessedDataset(train_data, train_survivals, train_events)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle_)
        return np.array(list(zip(train_events, train_survivals)),dtype=[('Status', bool), ('Survival_in_days', float)]),train_loader
    def k_fold_train_test(self,train_indices,test_indices):
        self.train_structured_event , self.train_loader= self.process_data(self.preprocessed_data, self.preprocessed_survivals, self.preprocessed_events,batch_size=16,shuffle_=True,train_indices=train_indices)
        self.test_structured_event , self.test_loader= self.process_data(self.preprocessed_data, self.preprocessed_survivals, self.preprocessed_events,batch_size=8,shuffle_=False,train_indices=test_indices)
        self.max_train_time= max(self.train_structured_event['Survival_in_days'])
    def train_test(self,test_file):
        self.test_preprocessed_data, self.test_preprocessed_survivals, self.test_preprocessed_events = torch.load(test_file)
        self.train_structured_event , self.train_loader= self.process_data(self.preprocessed_data, self.preprocessed_survivals, self.preprocessed_events,batch_size=16,shuffle_=True)
        self.test_structured_event , self.test_loader= self.process_data(self.test_preprocessed_data, self.test_preprocessed_survivals, self.test_preprocessed_events,batch_size=8,shuffle_=False)
        self.max_train_time= max(self.train_structured_event['Survival_in_days'])
   



