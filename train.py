import argparse
import json
import math
import time
import matplotlib.pyplot as plt
import cv2
import imageio
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from skimage.segmentation import slic
from sklearn.metrics.pairwise import cosine_similarity
from torch import nn
from torch.autograd import Variable
from sklearn.metrics.pairwise import pairwise_distances
from aux_func.Dataload import dataload
from aux_func.Result import getResult, getImg
from aux_func.acc_ass import assess_accuracy
from aux_func.clustering import otsu
from aux_func.graph_func import construct_affinity_matrix, find_sim_node, Findjie
from model.RGF_ULN import RGFnet
import yaml

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_checkpoint_for_evaluation(model, checkpoint):
    saved_state_dict = torch.load(checkpoint, map_location=device)
    model.load_state_dict(saved_state_dict)
    model.to(device)
    model.eval()
def wbce_loss(p, label ,alpha,w,h):

   loss = torch.sum(- alpha * torch.log(p) * label\
                    - torch.log(1 - p) * (1 - label)) / ((w * h))
   return loss


def Update(diff_set3,objects,node_set_t1,node_set_t2):
    obj_nums = np.max(objects) + 1
    diff_set5=[]
    for idx in range(1, obj_nums):
        vec1=np.mean(node_set_t1[idx-1],0)
        vec2=np.mean(node_set_t2[idx-1],0)
        sim=vec1.dot(vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        r = np.zeros(shape=objects.shape, dtype=np.uint8)
        r[objects == idx] = 1
        r_dilate_one_pixel = cv2.dilate(r, np.ones((3, 3), dtype=np.uint8))
        r_boundary = r_dilate_one_pixel - r
        cur_adj = np.unique(np.setdiff1d(r_boundary * objects, [0]))
        edu1,value=findEdu(diff_set3,node_set_t1,cur_adj,idx-1)
        edu2,value=findEdu(diff_set3,node_set_t2,cur_adj,idx-1)
        num=0
        for i in range(len(edu1)):
            edu1_1=edu1[i]
            edu2_1=edu2[i]
            if edu1_1>edu2_1:
                temp=edu1_1
                edu1_1=edu2_1
                edu2_1=temp
            num=value[i]+num
            # num=(2*edu1_1/edu1_1+edu2_1)*(value[i])+num
        diff_set5.append((num*0.1)/len(edu1)+diff_set3[idx-1]*0.1/len(edu1))
    return  diff_set5

def findEdu(diff_set3,node_set_t1,cur_adj,index):
    node=np.mean(node_set_t1[index],0)
    edu=[]
    value=[]
    for i in range(len(cur_adj)):
        node_new = np.mean(node_set_t1[cur_adj[i] - 1], 0)
        edu1 = np.sqrt(np.sum(np.square(node - node_new)))
        edu.append(edu1)
        value.append(diff_set3[cur_adj[i] - 1])
    return  edu,value




def train_model(args):
    print('当前使用设备:', device)
    with open('./config.yaml', 'r', encoding='utf-8') as f:
        conf = yaml.load(f.read(), Loader=yaml.FullLoader)
    conf=conf[args.dataset]
    DATASET=args.dataset
    Updata=args.Updata

    n_seg_list = [800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200, 2500]
    com_list = [5, 10, 15, 20, 25, 50]
    all_results = []  

    for n_seg in n_seg_list:
        for com in com_list:
            print('===== n_segments = %d, compactness = %d =====' % (n_seg, com))
            conf['SEGMENT'] = [n_seg, com]
            img_t1, img_t2, ground_truth_changed , objects=dataload(args,conf)
            ground_truth_unchanged = 255 - ground_truth_changed
            # objects = np.load('./object_idx.npy')
            obj_nums = np.max(objects) + 1
            height, width, channel_t1 = img_t1.shape
            node_set_t1 = []
            node_set_t2 = []
            k=args.k
            for idx in range(1,obj_nums):
                obj_idx = objects == idx
                node_t1=img_t1[obj_idx]
                node_t2=img_t2[obj_idx]
                node_t1=find_sim_node(node_t1,k)
                node_t2=find_sim_node(node_t2,k)
                # node_t1=new_graph(node_t1)
                # node_t2=new_graph(node_t2)
                node_set_t1.append(node_t1)
                node_set_t2.append(node_t2)
            print("4分点完成")
            node_set_t1=Findjie(objects,node_set_t1,args.f)
            node_set_t2=Findjie(objects,node_set_t2,args.f)
            am_set_t1 = construct_affinity_matrix(img_t1, node_set_t1, args.band_width_t1)
            am_set_t2 = construct_affinity_matrix(img_t2, node_set_t2, args.band_width_t2)
            # am_set_t2 = construct_all(img_t2, node_set_t1,node_set_t2)
            a = [0 for _ in range(len(node_set_t1))]

            GCAE_model = RGFnet(nfeat=3, nhid=10, nclass=args.feat, dropout=0.5,Updata=Updata)
            optimizer = optim.AdamW(GCAE_model.parameters(), lr=1e-4, weight_decay=1e-6)
            GCAE_model.to(device)
            GCAE_model.train()
            epo=[]
            loss_list=[]
            f_time = open('./loss.txt', 'w')
            # Edge information reconstruction
            loss_bi=[]
            for _epoch in range(args.epoch[DATASET]):
                to=0

                loss_bi = []
                for _iter in range(obj_nums-1):
                    node_t1 = node_set_t1[_iter]  # np.expand_dims(node_set_t1[_iter], axis=0)
                    adj_t1, norm_adj_t1 = am_set_t1[_iter]  # np.expand_dims(am_set_t1[_iter], axis=0)
                    node_t1 = torch.from_numpy(node_t1).to(device).float()
                    adj_t1 = torch.from_numpy(adj_t1).to(device).float()
                    norm_adj_t1 = torch.from_numpy(norm_adj_t1).to(device).float()
                    node_t2 = node_set_t2[_iter]  # np.expand_dims(node_set_t2[_iter], axis=0)
                    adj_t2, norm_adj_t2 = am_set_t2[_iter]  # np.expand_dims(am_set_t2[_iter], axis=0)
                    node_t2 = torch.from_numpy(node_t2).to(device).float()
                    adj_t2 = torch.from_numpy(adj_t2).to(device).float()
                    norm_adj_t2 = torch.from_numpy(norm_adj_t2).to(device).float()
                    linjie_encoder_res3,linjie_encoder_res4= GCAE_model(node_t1, norm_adj_t1,node_t2, norm_adj_t2)
                    a[_iter]=torch.mean(torch.abs(linjie_encoder_res3-linjie_encoder_res4)).item()
                    new_adj1 = (torch.matmul(linjie_encoder_res3, linjie_encoder_res3.T))
                    new_adj2 = (torch.matmul(linjie_encoder_res4, linjie_encoder_res4.T))
                    cnstr_loss_t5 = F.mse_loss(input=new_adj1, target=adj_t1) / adj_t2.size()[0]/torch.sum(torch.abs(new_adj1+adj_t1))
                    cnstr_loss_t6 = F.mse_loss(input=new_adj2, target=adj_t2) / adj_t2.size()[0]/torch.sum(torch.abs(new_adj2+adj_t2))
                    cnstr_loss_t8 = F.mse_loss(input=new_adj1, target=new_adj2)/(torch.sum(new_adj1+new_adj2))

                    cnstr_loss_t7=F.l1_loss(torch.abs(adj_t1-new_adj1),torch.abs(new_adj2 -adj_t2))/(torch.sum(adj_t1+adj_t2+new_adj1+new_adj2))
                    ttl_loss = (cnstr_loss_t6 + cnstr_loss_t5)+args.alpha*(cnstr_loss_t7)+args.beta*cnstr_loss_t8
                    loss_bi.append(ttl_loss.item())
                    ttl_loss.backward()
                    optimizer.step()
                    to=to+ttl_loss.item()
                    if (_iter + 1) % 10 == 0:
                        print(f'Epoch is {_epoch + 1}, iter is {_iter}, mse loss is {ttl_loss.item()}')
                epo.append(_epoch)
                loss_list.append(to/obj_nums)
                f_time.write(str(to/obj_nums)+"\n")
            torch.save(GCAE_model.state_dict(), './model_weight/' + str(time.time()) + '.pth')
            plt.figure(dpi=200, facecolor='w')
            plt.plot(epo, loss_list, 'r-', alpha=1, linewidth=1)
            plt.title("loss", fontsize=12)
            plt.savefig('./2.png')
            plt.close()
            f_time.close()

            GCAE_model.eval()
            diff_set3 = []
            diff_set5=[]
            diff_re=[]
            node_t1_new=[]
            node_t2_new=[]
            num_img1=[]
            for _iter in range(obj_nums-1):
                node_t1 = node_set_t1[_iter]  
                node_t2 = node_set_t2[_iter] 
                adj_t1, norm_adj_t1 = am_set_t1[_iter]  
                adj_t2, norm_adj_t2 = am_set_t2[_iter]  
                node_t1 = torch.from_numpy(node_t1).to(device).float()
                node_t2 = torch.from_numpy(node_t2).to(device).float()
                norm_adj_t1 = torch.from_numpy(norm_adj_t1).to(device).float()
                norm_adj_t2 = torch.from_numpy(norm_adj_t2).to(device).float()
                # x1_encoder_res, x2_encoder_res, aten1, aten2, x1_new, x2_new= GCAE_model(node_t1, norm_adj_t1,node_t2, norm_adj_t2)
                linjie_encoder_res3, linjie_encoder_res4= GCAE_model(node_t1, norm_adj_t1,node_t2, norm_adj_t2)
                num_img1.append(torch.mean(linjie_encoder_res3).data.cpu().numpy())
                node_t1_new.append(torch.mean(linjie_encoder_res3,0).data.cpu().numpy())
                node_t2_new.append(torch.mean(linjie_encoder_res4,0).data.cpu().numpy())
                x=int(linjie_encoder_res3.shape[0]/5)
                diff3 = torch.mean(torch.abs(linjie_encoder_res3-linjie_encoder_res4))  
                diff_set3.append(diff3.data.cpu().numpy())

            diff_re.append(diff_set3)
          
            img=getImg(objects,obj_nums,num_img1,height,width,img_t1)
            cv2.imwrite("./1.png",img)
            for i in range(len(diff_re)):

                diff_map,bcm=getResult(objects,obj_nums,diff_re[i],height,width)
                conf_mat, oa, f1, kappa_co = assess_accuracy(ground_truth_changed, ground_truth_unchanged, bcm)
                imageio.imsave('./result/'+str(Updata)+str(oa)+'_'+str(args.epoch[DATASET])+'_'+str(time.time())+'----' + str(DATASET)+'_alpha='+str(args.alpha)+'_beta='+str(args.beta)+'_k='+str(args.k)+'_i='+str(i) + '.png', bcm)
                diff_map = 255 * (diff_map - np.min(diff_map)) / (np.max(diff_map) - np.min(diff_map))
                imageio.imsave('./result/'+str(Updata)+str(oa)+'_'+str(args.epoch[DATASET])+'_'+str(time.time())+'----'+ str(DATASET) +'_alpha='+str(args.alpha)+'_beta='+str(args.beta)+'_k='+str(args.k) +'_i='+str(i)+ '_DI.png', diff_map.astype(np.uint8))
                print(conf_mat)
                print(oa)
                print(f1)
                print(kappa_co)
                all_results.append({'n_segments': n_seg, 'compactness': com,
                                    'oa': float(oa), 'kappa': float(kappa_co)})
                with open('result/seg_results.json', 'w') as f_json:
                    json.dump(all_results, f_json, indent=2)
            del GCAE_model
            torch.cuda.empty_cache()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Detecting land-cover changes on SG dataset")
    parser.add_argument('--band_width_t1', type=float, default=0.3,                            
                        help='The bandwidth of the Gaussian kernel when calculating the adjacency matrix')
    parser.add_argument('--band_width_t2', type=float, default=0.4,              
                        help='The bandwidth of the Gausan kernel when calculating the adjacency matrix')
    parser.add_argument('--epoch', type=dict, default={'YE':15,'YELL':10,'FR':30, 'UK': 23, 'SG': 10, 'UK2': 30, 'TE': 10, 'Lss': 15}, help='Training epoch of SRGCAE')  #900 1200 0.1 0.2 12
    parser.add_argument('--seg', type=dict, default={'YE':[1100,10],'YELL':[1200,10],'FR': [800,15], 'UK': [2500,50], 'SG': [1500,5], 'UK2': [1300,25], 'TE': [2500,15], 'Lss': [2000,15]}, help='Training epoch of SRGCAE')  #900 1200 0.1 0.2 12
    parser.add_argument('--k', type=int, default=9, help='Training epoch of RGF_ULN')                
    parser.add_argument('--f', type=int, default=0, help='Training epoch of RGF_ULN')
    parser.add_argument('--alpha', type=int, default=1, help='Training epoch of RGF_ULN')
    parser.add_argument('--beta', type=int, default=1, help='Training epoch of RGF_ULN')
    parser.add_argument('--Updata', type=int, default=True, help='Training epoch of RGF_ULN')
    parser.add_argument('--feat', type=int, default=16, help='Training epoch of RGF_ULN')
    parser.add_argument('--guiyi', type=dict, default={'YE':'1','YELL': '1','FR': 'stad', 'UK': '1', 'SG': 'stad', 'UK2': '1', 'TE': '1', 'Lss': '1'}, help='Training epoch of SRGCAE')
    parser.add_argument('--load_Data', type=dict, default={'FR': ['1','2','png'], 'UK': ['2','1','png'], 'SG': ['1','2','png'],'UK2':['2','1','png'],'TE':['1','2','tif'],'Lss':['2','1','png']}, help='Training epoch of SRGCAE')
    parser.add_argument('--dataset', type=str, default='FR', help='Training epoch of RGF_ULN')
    args = parser.parse_args()             
    train_model(args)