import torch
import torch.nn as nn
import torch.nn.functional as F

##IMAGE
class ImgCNNWithAttention(nn.Module):
    def __init__(self,input_dim, num_classes):
        super(ImgCNNWithAttention, self).__init__()
        self.block1 = nn.Sequential(
        nn.Conv2d(input_dim, 16, kernel_size=5, stride=1),
        nn.MaxPool2d(kernel_size=5, stride=5, padding=0),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=5, stride=1),
        nn.MaxPool2d(kernel_size=3, stride=3, padding=0),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=5, stride=1),
        nn.MaxPool2d(kernel_size=3, stride=3, padding=0),
        nn.BatchNorm2d(64),
        nn.ReLU()
        )
        self.attention = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.Sigmoid()
        )
        self.block2=nn.Sequential(
        nn.Conv2d(64, 128, kernel_size=5, stride=1),
        nn.MaxPool2d(kernel_size=3, stride=3, padding=0),
        nn.BatchNorm2d(128))
        self.block3=nn.Sequential(
        nn.Linear(128 * 20 * 20, 32),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(32, num_classes)
         )
    def forward(self, x):
        x  = self.block1(x)
        attention = self.attention(x)
        x = x * attention
        x = self.block2(x)
        x1 = x.view(x.size(0), -1)  
        x = self.block3(x1)
        return x,x1,attention
    

##SEQ
class AddNormBlock1(nn.Module):
    def __init__(self, input_size, output_size, dropout_rate):
        super(AddNormBlock1, self).__init__()
        self.linear = nn.Linear(input_size, output_size)
        self.norm = nn.BatchNorm1d(output_size)
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x):
        x=self.linear(x)
        y = F.relu(x)
        y = self.norm(y)
        y = self.dropout(y)
        # Add & Norm: Add input x to output y and apply layer normalization
        return y
        # return self.norm(x + y)
    
class AddNormBlock(nn.Module):
    def __init__(self, input_size, output_size, dropout_rate):
        super(AddNormBlock, self).__init__()
        self.linear = nn.Linear(input_size, output_size)
        self.norm = nn.LayerNorm(output_size)
        self.dropout = nn.Dropout(dropout_rate)
    def forward(self, x):
        x=self.linear(x)
        y = F.relu(x)
        y = self.norm(y)
        # y = self.dropout(y)
        # Add & Norm: Add input x to output y and apply layer normalization
        return y
        # return self.norm(x + y)    
class DeepSeq(nn.Module):
    def __init__(self, hidden_sizes_phi=None, hidden_sizes_rho=None,num_intervals=None, dropout_rate=0.3):
        super(DeepSeq, self).__init__()
        if hidden_sizes_phi is None:
            hidden_sizes_phi = [768, 512, 256, 128, 64]
        if hidden_sizes_rho is None:
            hidden_sizes_rho = [64, 32, 16]
        if num_intervals is None:
            num_intervals = 1
        # Phi function: Transform each element of the set
        self.blocks1 = self.create_blocks(hidden_sizes_phi, dropout_rate=0.5)
        self.blocks2 = self.create_blocks(hidden_sizes_rho, dropout_rate=0.2)
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_sizes_phi[-1], hidden_sizes_phi[-1]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_sizes_phi[-1], 1),
        )
        self.blocks1_ = nn.ModuleList([AddNormBlock(hidden_sizes_phi[i], hidden_sizes_phi[i+1], dropout_rate) for i in range(len(hidden_sizes_phi)-1)])
        self.blocks2_ = nn.ModuleList([AddNormBlock1(hidden_sizes_rho[i], hidden_sizes_rho[i+1], dropout_rate=0.1) for i in range(len(hidden_sizes_rho)-1)])
        self.final_layer = nn.Linear(hidden_sizes_rho[-1], num_intervals)
    def forward_blocks(self, blocks, x):
        for block in blocks:
            x = block(x)
        return x

    def create_blocks(self, hidden_sizes, dropout_rate):
        layers = []
        for idx, hidden_size in enumerate(hidden_sizes):
            if idx == 0:
                input_size = hidden_sizes[0]
            else:
                input_size = hidden_sizes[idx - 1]

            layers.extend([
                nn.Linear(input_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])

        return nn.Sequential(*layers)

    def attention_block(self, x, mask=None):
        attention_weights = self.attention(x).squeeze(-1)
        if mask is not None:
            attention_weights = attention_weights.masked_fill(mask == 0, -1e9)
        attention_weights = torch.softmax(attention_weights, dim=1)

        # Apply attention weights without changing set size
        x_weighted = x * attention_weights.unsqueeze(-1)
        return x_weighted,[x,attention_weights]

    def forward(self, x, mask=None):
        original_shape = x.shape
        x = x.view(-1, x.size(-1))
        # Phi function
        # x = self.blocks1(x)
        x = self.forward_blocks(self.blocks1_, x)
        x = x.view(original_shape[0], original_shape[1], -1)
        # Attention and aggregation
        x ,attention_weights= self.attention_block(x, mask)
        x1 = x.sum(dim=1)  # Summing over the set elements
        # Rho function
        x = self.blocks2(x1)
        # x = self.forward_blocks(self.blocks2_, x)
        # Final output
        x = self.final_layer(x)
        return x,x1,attention_weights
    
##TABULAR
class AttentionSurvivalNet(nn.Module):
    def __init__(self,input_dim,output_dim):
        super(AttentionSurvivalNet,self).__init__()
        self.block1 = nn.Sequential(
            nn.Linear(input_dim, 2000),
            nn.BatchNorm1d(2000),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(2000, 800),
            nn.BatchNorm1d(800),
            nn.ReLU(),
            nn.Dropout(0.3))
        self.block2=nn.Sequential(
            nn.Linear(800, 100),
            nn.BatchNorm1d(100),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(100, output_dim))
        self.attention= nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(input_dim, 1),
        )
        # self.attention=AttentionLayer(input_dim)
    def forward(self, x):
        x1 = self.block1(x)
        x = self.block2(x1)
        return x,x1

##MULTIMODAL
class MultimodalNet(nn.Module):
    def __init__(self, num_classes, input_sizes):
        super(MultimodalNet, self).__init__()
        self.block1 = nn.Sequential(
            nn.Linear(input_sizes[0], 200),  # size_x1
            nn.BatchNorm1d(200),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        if len(input_sizes) > 1:
            self.block2 = nn.Sequential(
                nn.Linear(input_sizes[1], 200),  # size_x2
                nn.BatchNorm1d(200),
                nn.ReLU(),
                nn.Dropout(0.1)
            )
        else:
            self.block2 = None
        self.block3_input_size = 200 + (200 if self.block2 else 0) + (input_sizes[2] if len(input_sizes) > 2 else 0)
        
        self.block3 = nn.Sequential(
            nn.Linear(self.block3_input_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        self.out = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, num_classes)
        )

    def forward(self, x1, x2=None, x3=None):
        x1 = self.block1(x1)
        
        inputs = [x1]  # Start with x1 as the mandatory input
        
        if self.block2 and x2 is not None:
            x2 = self.block2(x2)
            inputs.append(x2)
        
        if x3 is not None:
            inputs.append(x3)
        
        x = torch.cat(inputs, dim=1)  # Concatenate only the provided inputs
        x = self.block3(x)
        x = self.out(x)
        return x