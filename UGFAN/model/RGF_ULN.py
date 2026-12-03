import math
import torch.nn.functional as F
import torch
from torch import nn
from torch.nn import Parameter

from model.GraphEncoder import GCNTransformerEncoder

class Class_svm(nn.Module):
    def __init__(self, ):
        super(Class_svm, self).__init__()
        self.conv1 = nn.Conv2d(2, 4, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(4)
        self.conv2 = nn.Conv2d(4,8, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(8)
        self.conv3 = nn.Conv2d(8,16, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(16)
        self.conv4 = nn.Conv2d(16,8, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(8)
        self.conv5 = nn.Conv2d(8, 4, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm2d(4)
        self.conv6 = nn.Conv2d(4, 1, kernel_size=3, stride=1, padding=1)
        self.bn6 = nn.BatchNorm2d(1)
    def forward(self, node1,node2):
        node1=torch.matmul(node1.T,node1)
        node2=torch.matmul(node2.T,node2)
        x1=node1.unsqueeze(0).unsqueeze(0)
        x2=node2.unsqueeze(0).unsqueeze(0)
        x=torch.cat([x1,x2],1)
        output = self.conv1(x)
        output = F.relu(self.bn1(output))
        output = self.conv2(output)
        output = F.relu(self.bn2(output))
        output = self.conv3(output)
        output=F.relu(self.bn3(output))
        output = self.conv4(output)
        output = F.relu(self.bn4(output))
        output = self.conv5(output)
        output = F.relu(self.bn5(output))
        output = self.conv6(output)
        output=self.bn6(output)
        return (torch.sigmoid(output))

def normalize_adj(adj):
        """Symmetrically normalize adjacency matrix."""
        # adj = torch.FloatTensor(adj) # Convert to PyTorch tensor
        rowsum = adj.sum(dim=1)  # D
        d_inv_sqrt = torch.pow(rowsum, -0.5).flatten()  # D^-0.5
        d_inv_sqrt[d_inv_sqrt == float('inf')] = 0.
        d_mat_inv_sqrt = torch.diag(d_inv_sqrt)  # D^-0.5
        return adj.mm(d_mat_inv_sqrt).transpose(0, 1).mm(d_mat_inv_sqrt)  # D^-0.5AD^0.5
def norm_img(img):
    '''
    '''
    max_value = torch.max(img, dim=0, keepdim=True).values  # (channel, 1)
    min_value = torch.min(img, dim=0, keepdim=True).values  # (channel, 1)
    diff_value = max_value - min_value
    nm_img = (img - min_value) / diff_value
    return nm_img
class RGFnet(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout,Updata):
        super(RGFnet, self).__init__()
        self.linjie_encoder=GCNTransformerEncoder(nfeat,nclass)
        self.linjie_encoder1=GCNTransformerEncoder(nfeat,nclass)
        self.svm1=Class_svm()
        self.svm2=Class_svm()
        self.fc_q = nn.Linear(16, 16)
        self.fc_k = nn.Linear(16, 16)
        self.up=Updata
    def get_NewAdj(self,c):
        x=c.shape[0]
        value, index = torch.sort(c,1)
        adj=torch.mean(value,0,True).squeeze(0)
        mean=torch.mean(adj)
        min_1=(adj[0]+mean)/2
        max_1=(adj[x-1]+mean)/2
        new_adj1 = torch.where(c > max_1, max_1, c)
        new_adj1 = torch.where(new_adj1 < min_1, min_1, new_adj1)
        return new_adj1
    def get_NewNode(self,Node):
        x = Node.shape[0]
        node_mean = torch.mean(Node, 0, True)
        sum=torch.sum(Node,1).T.squeeze(0)
        value,index=torch.sort(sum)
        min=int(x/6)
        max=int(x*5/6)
        index_min=index[0:min]
        index_max=index[max:(x-1)]
        Node[index_min]=node_mean
        Node[index_max]=node_mean
        return  Node
    def forward(self,x1,adj1,x2,adj2):
        # linjie_encoder_res3 = torch.sigmoid(self.linjie_encoder(x1, adj1))
        # linjie_encoder_res4 = torch.sigmoid(self.linjie_encoder(x2, adj2))
        linjie_encoder_res3, linjie_encoder_res4 =(self.linjie_encoder(x1, adj1,x2,adj2,self.up))
        linjie_encoder_res3=torch.sigmoid(linjie_encoder_res3)
        linjie_encoder_res4=torch.sigmoid(linjie_encoder_res4)


        return linjie_encoder_res3,linjie_encoder_res4
