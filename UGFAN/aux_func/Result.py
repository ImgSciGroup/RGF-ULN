import numpy as np

from aux_func.clustering import otsu


def getResult(objects,obj_nums,diff_set,height, width):
    diff_map = np.zeros((height, width))
    for i in range(1, obj_nums):
        diff_map[objects == i] = diff_set[i-1]

    diff_map = np.reshape(diff_map, (height * width, 1))

    threshold = otsu(diff_map)
    diff_map = np.reshape(diff_map, (height, width))

    bcm = np.zeros((height, width)).astype(np.uint8)
    bcm[diff_map > threshold] = 255
    bcm[diff_map <= threshold] = 0
    return diff_map,bcm
def getImg(objects,obj_nums,num_img,height, width,img_t):
    diff_map = np.zeros((height, width,1))
    for i in range(1, obj_nums):
        diff_map[objects == i] = num_img[i-1]
    # diff_map=diff_map*img_t
    diff_map = 255 * (diff_map - np.min(diff_map)) / (np.max(diff_map) - np.min(diff_map))
    return diff_map