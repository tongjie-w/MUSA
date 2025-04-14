import numpy as np
import torch 
import os
from loss import negative_log_likelihood_loss
from Preprocess import find_observation_time_range
from sksurv.metrics import cumulative_dynamic_auc,concordance_index_censored,concordance_index_ipcw
class TrainTest:
    def __init__(self,optimiser,model,input_keys,time_points=[0, 180, 360, 540,720, 900 ,1080,1800,2700,3600]):
        self.time_points = np.array(time_points)
        self.num_points = len(time_points)
        self.intersection_range = None
        self.threshold = 0.6
        self.best_auc=0
        self.optimizer=optimiser
        self.model=model
        self.input_keys=input_keys
    def training(self,train_loader,epoch):
        self.model.train()
        total_loss = 0
        for batch in train_loader:
            survival=batch['survival'].to('cuda')
            inputs = [batch[key].to('cuda') for key in self.input_keys]
            event = torch.ones_like(survival, device='cuda') 
            outputs= self.model(*inputs)
            loss,_,_ = negative_log_likelihood_loss(outputs, survival,event,self.time_points)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        print(f"Epoch [{epoch+1}], Loss: {total_loss/len(train_loader)}"  )
    def adjust_validation(self,max_train_time,survival,event):
            x=max_train_time
            adjusted_survival = torch.where(survival > x, torch.tensor([x], device='cuda'), survival) #不允许validation的survival time能观测到 training dataset最大值之后还死了
            adjusted_event = torch.where(survival > x, torch.tensor([0], device='cuda'), event) #于是调整event到最大值时为0
            return adjusted_survival,adjusted_event
    def evaluate_model(self, test_loader, train_structured_event, model_path_folder=None):
        if model_path_folder:
            self._prepare_model_directory(model_path_folder)
        self.model.eval()
        val_loss, metrics = self._evaluate_on_test_loader(test_loader, train_structured_event)
        print(f"Validation Loss: {val_loss / len(test_loader)}")
        self._print_evaluation_metrics(metrics)
        # if model_path_folder:
        #     self.model_saving_point(model_path_folder)

    def _prepare_model_directory(self, model_path_folder):
        os.makedirs(model_path_folder, exist_ok=True)
        # Consider redirecting prints or logs to a file in `model_path_folder`

    def _evaluate_on_test_loader(self, test_loader, train_structured_event):
        val_loss = 0
        metrics_accumulator = MetricsAccumulator()

        with torch.no_grad():
            for batch in test_loader:
                survival=batch['survival'].to('cuda')
                inputs = [batch[key].to('cuda') for key in self.input_keys]
                event = torch.ones_like(survival, device='cuda') 
                outputs= self.model(*inputs)
                adjusted_survival, adjusted_event = self.adjust_validation(max(train_structured_event['Survival_in_days']), survival, event)
                loss, log_cumulative_hazard, max_hazard = negative_log_likelihood_loss(outputs, adjusted_survival, adjusted_event, self.time_points)
                val_loss += loss.item()
                metrics_accumulator.update(adjusted_survival, adjusted_event, log_cumulative_hazard, max_hazard)
        metrics = metrics_accumulator.compute_final_metrics(train_structured_event, self.time_points, self.intersection_range)
        return val_loss, metrics

    def _print_evaluation_metrics(self, metrics):
        print(f"Validation Time-Dependent ROC AUC at {metrics['val_auc']}")
        print(f"Validation Time-Dependent ROC AUC at {metrics['mean_val_auc']}\t")
        print(f"c_harrell is {metrics['c_harrell']}; c_uno is {metrics['c_uno']}\t")

class MetricsAccumulator:
    def __init__(self):
        self.log_cumulative_hazards = []
        self.vali_events = []
        self.vali_survivals = []
        self.max_H = []

    def update(self, adjusted_survival, adjusted_event, log_cumulative_hazard, max_hazard):
        if not self.log_cumulative_hazards:
            self.log_cumulative_hazards = log_cumulative_hazard.cpu().detach().numpy()
            self.vali_events = adjusted_event.cpu().numpy()
            self.vali_survivals = adjusted_survival.cpu().numpy()
            self.max_H = max_hazard.cpu().numpy()
        else:
            self.vali_events = np.concatenate((self.vali_events, adjusted_event.cpu().numpy()))
            self.vali_survivals = np.concatenate((self.vali_survivals, adjusted_survival.cpu().numpy()))
            self.log_cumulative_hazards = np.concatenate((self.log_cumulative_hazards, log_cumulative_hazard.cpu().detach().numpy()))
            self.max_H = np.concatenate((self.max_H, max_hazard.cpu().numpy()))

    def compute_final_metrics(self, train_structured_event, time_points, intersection_range):
        val_structured_event = np.array([(e, t) for e, t in zip(self.vali_events, self.vali_survivals)],
                                        dtype=[('Status', bool), ('Survival_in_days', float)])
        observe_hazard_points = self.log_cumulative_hazards[:, :-1]
        intersection_range, indices = find_observation_time_range(time_points, val_structured_event)
        val_auc, mean_val_auc = cumulative_dynamic_auc(train_structured_event, val_structured_event, observe_hazard_points[:, indices], intersection_range)
        c_harrell = [concordance_index_censored(val_structured_event['Status'], val_structured_event['Survival_in_days'], c_index) for c_index in observe_hazard_points[:, indices].T]
        c_uno = [concordance_index_ipcw(train_structured_event, val_structured_event, c_index) for c_index in observe_hazard_points[:, indices].T]
        return {
            'val_auc': val_auc,
            'mean_val_auc': mean_val_auc,
            'c_harrell': c_harrell,
            'c_uno': c_uno,
        }

class EarlyStopping:
    def __init__(self, patience=7, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def step(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif self.best_loss - val_loss > self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True