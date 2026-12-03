import cv2
import numpy as np
from numpy import argsort, sort
from sklearn.metrics.pairwise import pairwise_distances, cosine_distances, cosine_similarity


def gaussian_kernel_distance(vector, band_width):
    euc_dis = pairwise_distances(vector)
    a = 1 - (np.sqrt(np.sum(euc_dis)) - np.mean(euc_dis)) / (np.sqrt(np.sum(euc_dis)) + np.mean(euc_dis))

    gaus_dis = np.exp(- euc_dis * euc_dis / (a))
    # gaus_dis = np.exp(- euc_dis * euc_dis / (band_width*band_width))
    # size=len(vector)
    # S = np.zeros((size, size))
    # for i in range(size):
    #     temp1 = np.linalg.norm(vector[i])
    #     for j in range(i,size):
    #         temp=np.linalg.norm(vector[i]-vector[j])
    #         temp2=np.linalg.norm(vector[j])
    #         S[i][j]=temp/(temp1+temp2)
    #         S[j][i]=temp/(temp1+temp2)
    # gaus_dis=np.exp(-S/(2*0.2*0.2))
    return gaus_dis


def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    # adj = np.coo_matrix(adj) np.coo_max
    rowsum = np.array(adj.sum(1))  # D
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()  # D^-0.5
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = np.diag(d_inv_sqrt)  # D^-0.5
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)  # D^-0.5AD^0.5


def construct_affinity_matrix(data, objects, band_width):
    # am_set = []
    # obj_nums = np.max(objects)
    # for i in range(1, obj_nums + 1):
    #     sub_object = data[objects == i]
    #     adj_mat = gaussian_kernel_distance(sub_object, band_width=band_width)
    #     norm_adj_mat= normalize_adj(adj_mat)
    #     am_set.append([adj_mat, norm_adj_mat])
    # return
    am_set = []
    obj_nums = len(objects)
    for i in range(0, obj_nums):
        sub_object = objects[i]
        adj_mat = gaussian_kernel_distance(sub_object, band_width=band_width)
        norm_adj_mat= normalize_adj(adj_mat)
        am_set.append([adj_mat, norm_adj_mat])
    return am_set
def find_sim_node(node,k):
    size = node.shape[0]
    # x=int(np.sqrt(size))
    # diff = pairwise_distances(node)
    # # diff= cosine_distances(node,node)
    # node_1 = []
    # for i in range(size):
    #     a = diff[i, :]
    #     sortedDistIndex = argsort(a)
    #     sortedDistIndex1 = sortedDistIndex[0:x]
    #     list = np.array(sortedDistIndex1)
    #     node_re = node[list]
    #     node_re=np.mean(node_re,0)
    #     node_1.append(node_re)
    # node = np.array(node_1)

    diff = pairwise_distances(node)
    node_2=[]
    for i in range(size):
        a = diff[i, :]
        sortedDistIndex = argsort(a)
        sortedDistIndex1 = sortedDistIndex[::k]
        list = np.array(sortedDistIndex1)
        node_re = node[list]
        node_2.append(node_re)
    node = np.array(node_2)
    node_re = np.mean(node, axis=0)  # 0
    return node_re
def find_sim_nodebeifen(node,k):
    size = node.shape[0]
    diff = pairwise_distances(node)
    node_1=[]
    for i in range(size):
        a=diff[i,:]
        sortedDistIndex = argsort(a)
        sortedDistIndex1=sortedDistIndex[::k]
        list = np.array(sortedDistIndex1)
        node_re=node[list]
        node_1.append(node_re)
    node=np.array(node_1)
    node_re=np.mean(node,axis=0)#0
    return  node_re
def Findjie(objects,node_set_t1,f):
    obj_nums = np.max(objects) + 1
    list=[]
    for idx in range(1, obj_nums):
        r = np.zeros(shape=objects.shape, dtype=np.uint8)
        r[objects == idx] = 1
        r_dilate_one_pixel = cv2.dilate(r, np.ones((3, 3), dtype=np.uint8))
        r_boundary = r_dilate_one_pixel - r
        cur_adj = np.unique(np.setdiff1d(r_boundary * objects, [0]))
        node=node_set_t1[idx-1]
        # node_me=np.mean(node,0)
        # node_me = np.expand_dims(node_me, axis=0)
        t=int(node.shape[0]/len(cur_adj))+f
        if t!=0:
            for i in range(len(cur_adj)):
                 # node_new= np.mean(node_set_t1[cur_adj[i] - 1], 0)
                 # node_new=np.expand_dims(node_new,axis=0)
                 # for j in range(t):
                 #   node=np.concatenate((node,node_new),axis=0)
                 adj_node= node_set_t1[cur_adj[i] - 1]
                 # node_com = np.mean(adj_node, 0)
                 # node_com = np.expand_dims(node_com, axis=0)
                 # ww=cosine_similarity(node_me,node_com)
                 # ww=np.squeeze(ww,1)
                 # node_sort = np.mean(adj_node, 1)
                 # #jiarudaxi
                 # sortedDistIndex = argsort(node_sort)
                 num=int(adj_node.shape[0]/t)
                 # node_new = np.expand_dims(adj_node, axis=0)
                 for j in range(t):
                     node1=adj_node[num*j:(j+1)*num]
                     if node1.shape[0]==0:
                         continue
                     node1=np.mean(node1,0)
                     node1 = np.expand_dims(node1, axis=0)
                     node = np.concatenate((node, node1), axis=0)
        list.append(node)
    return  list

def Update_node(node_t1_new,objects,node_set_t1):
    obj_nums = np.max(objects) + 1
    diff_set5=[]
    for idx in range(1, obj_nums):
        cur_node=np.mean(node_set_t1[idx-1],0)
        r = np.zeros(shape=objects.shape, dtype=np.uint8)
        r[objects == idx] = 1
        r_dilate_one_pixel = cv2.dilate(r, np.ones((3, 3), dtype=np.uint8))
        r_boundary = r_dilate_one_pixel - r
        cur_adj = np.unique(np.setdiff1d(r_boundary * objects, [0]))
        sum=0
        for i in range(len(cur_adj)):
            adj_node=node_set_t1[cur_adj[i]-1]
            edu1 = np.sqrt(np.sum(np.square(adj_node - cur_node)))
            w=np.exp(-edu1*edu1/0.04)
            new = [x * w for x in node_t1_new[idx-1]]
            new1 = [x * w for x in node_t1_new[cur_adj[i]-1]]
            sum=sum+np.mean(new)+np.mean(new1)
        diff_set5.append(sum/(2*len(cur_adj)))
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

def find_adj(objects,node_t1_new,node_t2_new):
    node_t1_new=np.array(node_t1_new)
    node_t2_new=np.array(node_t2_new)
    obj_nums = np.max(objects) + 1
    diff_set=[]
    for idx in range(1, obj_nums):
        r = np.zeros(shape=objects.shape, dtype=np.uint8)
        r[objects == idx] = 1
        r_dilate_one_pixel = cv2.dilate(r, np.ones((3, 3), dtype=np.uint8))
        r_boundary = r_dilate_one_pixel - r
        cur_adj = np.unique(np.setdiff1d(r_boundary * objects, [0]))
        value_1=[]
        value_2=[]
        for i in range(len(cur_adj)):
               value_1.append(node_t1_new[cur_adj[i]-1])
               value_2.append(node_t2_new[cur_adj[i]-1])
        value_1=np.array(value_1)
        value_2=np.array(value_2)
        value=np.mean(abs(value_1-value_2),0)
        max1=np.max(value)
        std=np.std(value)
        value=np.sum(value)-max1
        value_o=np.mean(abs(node_t1_new[idx-1]-node_t2_new[idx-1]))
        diff_set.append(value_o+value*std)

    return diff_set
def find_sim_node1(node, k):
    size = node.shape[0]
    diff = pairwise_distances(node)
    node_1 = []
    for i in range(size):
        a = diff[i, :]
        sortedDistIndex = argsort(a)
        sortedDistIndex1 = sortedDistIndex[::k]
        list = np.array(sortedDistIndex1)
        node_re = node[list]
        node_1.append(node_re)
    node = np.array(node_1)
    node_re = np.mean(node, axis=0)  # 0
    return node_re
def up_diff(diff_set5,objects):
    obj_nums = np.max(objects) + 1
    diff_set = []
    for idx in range(1, obj_nums):
        sum=0
        r = np.zeros(shape=objects.shape, dtype=np.uint8)
        r[objects == idx] = 1
        r_dilate_one_pixel = cv2.dilate(r, np.ones((3, 3), dtype=np.uint8))
        r_boundary = r_dilate_one_pixel - r
        cur_adj = np.unique(np.setdiff1d(r_boundary * objects, [0]))
        for i in range(len(cur_adj)):
            sum=sum+diff_set5[cur_adj[i]-1]
        diff_set.append((sum/len(cur_adj)*0.1+diff_set5[idx-1]))
    return diff_set
def new_graph(node_t1):
    num=int(node_t1.shape[0]/10)
    node=np.mean(node_t1,1)
    sortedDistIndex = argsort(node)
    sortedDistIndex1 = sortedDistIndex[::num]
    node_re = node_t1[sortedDistIndex1]
    return node_re