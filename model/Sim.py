import torch
import torch.nn as nn
import torch.nn.functional as F


class SimMatPooling(nn.Module):
    def __init__(self):
        super(SimMatPooling, self).__init__()
        self.fc_1 = torch.nn.Linear(3, 6)
        self.fc_2 = torch.nn.Linear(6, 6)
        self.droup=nn.Dropout(0.5)
    def forward(self, sim_mat):
        out =F.leaky_relu(self.fc_1(sim_mat))
        # out=self.droup(out)
        out =F.leaky_relu(self.fc_2(out))
        # out = self.droup(out)
        return out
class SimMatPooling1(nn.Module):
    def __init__(self):
        super(SimMatPooling1, self).__init__()
        self.fc_1 = torch.nn.Linear(16, 16)
        self.fc_2 = torch.nn.Linear(16, 10)
        self.fc_3 = torch.nn.Linear(10, 7)
        self.fc_4 = torch.nn.Linear(7, 3)
        self.fc_5 = torch.nn.Linear(3, 1)
        self.droup=nn.Dropout(0.5)
    def forward(self, sim_mat):

        out =F.leaky_relu(self.fc_1(sim_mat))
        out=self.droup(out)
        out =F.leaky_relu(self.fc_2(out))
        out = self.droup(out)
        out =F.leaky_relu(self.fc_3(out))
        out = self.droup(out)
        out =F.leaky_relu(self.fc_4(out))
        out = self.droup(out)
        out = F.leaky_relu(self.fc_5(out))
        out = self.droup(out)
        return F.leaky_relu(torch.mean(out))
class jiedian_Learrning(nn.Module):
    def __init__(self):
        super(jiedian_Learrning, self).__init__()
        self.fc_1 = torch.nn.Linear(1, 4)
        self.fc_2 = torch.nn.Linear(4, 8)
        self.fc_3 = torch.nn.Linear(8,4)
        self.fc_4 = torch.nn.Linear(4, 2)
        self.fc_5 = torch.nn.Linear(2, 1)
        self.droup=nn.Dropout(0.5)
    def forward(self, sim_mat):

        out =F.leaky_relu(self.fc_1(sim_mat))
        out=self.droup(out)
        out =F.leaky_relu(self.fc_2(out))
        out = self.droup(out)
        out =F.leaky_relu(self.fc_3(out))
        out = self.droup(out)
        out =F.leaky_relu(self.fc_4(out))
        out = self.droup(out)
        out = F.leaky_relu(self.fc_5(out))
        out = self.droup(out)
        return F.leaky_relu(out)+sim_mat
