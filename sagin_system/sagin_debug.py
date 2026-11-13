import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import trange 
import random 
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches
import pickle
import numpy as np
import os

import model.HAP as hap
import model.UAV as uav
import network_models.cloud_model as cloud_model
import network_models.user_model as user_model
from satellite  import satellite_model as satellite_model
from network_models.Parameters import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__ == "__main__":
     cloud_map = cloud_model.torch_get_full_cloud()
     print(cloud_map.shape)
     cloud_map = torch.cat((cloud_map, cloud_map, cloud_map),3)

     print(cloud_map.shape)