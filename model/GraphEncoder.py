import torch
import torch.nn as nn

from model.GCN import GraphConvolution

from model.Sim import SimMatPooling


class GCNTransformerEncoder(nn.Module):
    def __init__(self,feat,feat2):
        super(GCNTransformerEncoder, self).__init__()
        self.fc=SimMatPooling()
        self.fc1=SimMatPooling()
        self.GCN_first = GraphConvolution(feat, feat2)
        self.GCN_second = GraphConvolution(feat2, feat2)
        self.GCN_third = GraphConvolution(feat2, feat2)
        self.GCN_Four = GraphConvolution(feat2, 3)


        self.avg1 = torch.nn.AdaptiveAvgPool1d(1)
        self.avg2 = torch.nn.AdaptiveAvgPool1d(1)
        self.self_GCN_norm = nn.LayerNorm(feat2)
        self.self_attention_norm = nn.LayerNorm(feat2)
        self.self_attention_sec = nn.LayerNorm(feat2)
        self.self_attention_third = nn.LayerNorm(feat2)
        self.ww = nn.Parameter(torch.randn(16, 16), requires_grad=True)
    def forward(self, x1, adj1,x2,adj2,Updata):

        first_gcn_result = torch.sigmoid(self.GCN_first(x1, adj1))
        second_gcn_result = torch.sigmoid(self.GCN_second(first_gcn_result, adj1))
        third_gcn_result = torch.sigmoid(self.GCN_third(second_gcn_result, adj1))
        if Updata:
          adj11=(normalize_adj(torch.matmul(second_gcn_result,first_gcn_result.T))+adj1)/2
          adj11= get_NewAdj(adj11)
          third_gcn_result = torch.sigmoid(self.GCN_third(second_gcn_result, adj11))
        se1 = torch.mean(first_gcn_result, 0, True) * second_gcn_result + first_gcn_result
        se2 = torch.mean(third_gcn_result, 0, True) * se1 + se1
        #2
        first_gcn_result2 = torch.sigmoid(self.GCN_first(x2, adj2))
        second_gcn_result2 = torch.sigmoid(self.GCN_second(first_gcn_result2, adj2))
        third_gcn_result2 = torch.sigmoid(self.GCN_third(second_gcn_result2, adj2))
        if Updata:
            adj22 = (normalize_adj(torch.matmul(second_gcn_result2, first_gcn_result2.T)) + adj2)/2
            adj22=get_NewAdj(adj22)
            third_gcn_result2 = torch.sigmoid(self.GCN_third(second_gcn_result2, adj22))
        se12 = torch.mean(first_gcn_result2, 0, True) * second_gcn_result2 + first_gcn_result2
        se22 = torch.mean(third_gcn_result2, 0, True) * se12 + se12
        gcn_result1 = self.avg1(se2) * third_gcn_result + se22 * self.avg1(se22) + se22
        gcn_result2 = self.avg1(se22) * third_gcn_result2 + se2 * self.avg1(se2) + se2
        return gcn_result1,gcn_result2
def get_NewAdj(c):
        x=c.shape[0]
        num=int(x*0.2)
        num1=int(x*0.8)
        # value, index = torch.sort(c,1)
        adj=torch.mean(c,0,True).squeeze(0)
        # print(adj.shape)
        adj,index=torch.sort(adj)
        # print(adj.shape)
        min_1=(adj[num])/2*2
        max_1=(adj[num1])/2*2
        new_adj1 = torch.where(c > max_1, max_1, c)
        new_adj1 = torch.where(new_adj1 < min_1, min_1, new_adj1)#torch.tensor(0.0,device='cuda:0')
        return new_adj1
def normalize_adj(adj):
        """Symmetrically normalize adjacency matrix."""
        # adj = torch.FloatTensor(adj) # Convert to PyTorch tensor
        rowsum = adj.sum(dim=1)  # D
        d_inv_sqrt = torch.pow(rowsum, -0.5).flatten()  # D^-0.5
        d_inv_sqrt[d_inv_sqrt == float('inf')] = 0.
        d_mat_inv_sqrt = torch.diag(d_inv_sqrt)  # D^-0.5
        return adj.mm(d_mat_inv_sqrt).transpose(0, 1).mm(d_mat_inv_sqrt)  # D^-0.5AD^0.5
class GCNTransformerEncoder1(nn.Module):
    def __init__(self, feat, feat2):
        super(GCNTransformerEncoder1, self).__init__()
        self.GCN_first = GraphConvolution(feat, feat2)
        self.GCN_second = GraphConvolution(feat2, feat2)
        self.GCN_third = GraphConvolution(feat2, feat2)
        self.avg1 = torch.nn.AdaptiveAvgPool1d(1)
        self.avg2 = torch.nn.AdaptiveAvgPool1d(1)
        self.self_GCN_norm = nn.LayerNorm(feat2)
        self.self_attention_norm = nn.LayerNorm(feat2)
        self.self_attention_sec = nn.LayerNorm(feat2)
        self.self_attention_third = nn.LayerNorm(feat2)

    def forward(self, x, adj):
        first_gcn_result = torch.sigmoid(self.GCN_first(x, adj))
        second_gcn_result = torch.sigmoid(self.GCN_second(first_gcn_result, adj))
        third_gcn_result = torch.sigmoid(self.GCN_third(second_gcn_result, adj))
        se1 = torch.mean(first_gcn_result, 0, True) * second_gcn_result + first_gcn_result
        se2 = torch.mean(third_gcn_result, 0, True) * se1 + se1
        gcn_result = self.avg1(se2) * third_gcn_result + se2
        return gcn_result
