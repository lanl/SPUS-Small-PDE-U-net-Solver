from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torch.utils.data import TensorDataset
from tqdm import tqdm
from torchvision.transforms import v2
import random
from torch.cuda.amp import autocast, GradScaler
from dataloader import get_train_val_test_from_dir, NetCDFTrajectoryDataset
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Subset
from model import Unet2D
#Set the random seed for reproducibility
def set_random_seed(seed=42):
    random.seed(seed)               
    np.random.seed(seed)            
    torch.manual_seed(seed)        
    torch.cuda.manual_seed(seed)    
    torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False    

# Set the seed
set_random_seed(42)

def main():
    n_epoch = 200
    batch_size = 10
    # Check if GPU is available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device used: {device}")
    lrate = 1e-4
    Decoder_model = Unet2D(final_insize=5, final_out_dim=5,hidden_channels=32, n_blocks= 2)
    Decoder_model.to(device)

    data_directory = "/path_to_data/PDEgym/CompressibleEuler/pretrain/fulldata/"
    train_set, val_set, test_set = get_train_val_test_from_dir(
        data_dir=data_directory,
        ds_type=NetCDFTrajectoryDataset,
        )
    _, val_set_RP, _ = get_train_val_test_from_dir(
        data_dir=data_directory,
        ds_type=NetCDFTrajectoryDataset,
        file_names = ["CE-RP"])

    _, val_set_CRP, _ = get_train_val_test_from_dir(
        data_dir=data_directory,
        ds_type=NetCDFTrajectoryDataset,
        file_names = ["CE-CRP"])

    _, val_set_KH, _ = get_train_val_test_from_dir(
        data_dir=data_directory,
        ds_type=NetCDFTrajectoryDataset,
        file_names = ["CE-KH"])
    _, val_set_Gauss, _ = get_train_val_test_from_dir(
        data_dir=data_directory,
        ds_type=NetCDFTrajectoryDataset,
        file_names = ["CE-Gauss"])

    num_trajectory=100
    y_list = []
    x_list= []
    for i in range(num_trajectory*20):
        x, y = val_set_RP[i]
        x_list.append(x)
        y_list.append(y)

        x, y = val_set_CRP[i]
        x_list.append(x)
        y_list.append(y)

        x, y = val_set_KH[i]
        x_list.append(x)
        y_list.append(y)

        x, y = val_set_Gauss[i]
        x_list.append(x)
        y_list.append(y)

        data_tensor_val = torch.stack(x_list)
        label_tensor_val = torch.stack(y_list)

    print(data_tensor_val.shape)  
    print(label_tensor_val.shape)


    dataset_val=TensorDataset(data_tensor_val, label_tensor_val)
    val_loader = DataLoader(dataset_val, batch_size=batch_size, shuffle=False, num_workers=0)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)

    optim = torch.optim.AdamW(Decoder_model.parameters(), lr=lrate)

    best_loss = float('inf')
    for ep in range(n_epoch):
        print(f'epoch {ep}')
        Decoder_model.train()
        optim.param_groups[0]['lr'] = lrate*(1-(ep+0)/(n_epoch+0))
        pbar = tqdm(train_loader)

        for x_c,x in pbar:
            optim.zero_grad()
            x_c=x_c.to(device)
            x=x.to(device)
            #ensure 5 dimentions for unet
            x_c=x_c.unsqueeze(1)
            pred=Decoder_model(x_c)
            loss = F.mse_loss(pred, x)
            loss.backward()
            pbar.set_description(f"loss: {loss:.6f}")
            optim.step()

        Decoder_model.eval()
        with torch.no_grad():
            total_loss = 0.0
            num_batches = 0
            for x_c,x in val_loader:
                x_c=x_c.to(device)
                x=x.to(device)
                x_c=x_c.unsqueeze(1)
                pred=Decoder_model(x_c)
                loss1 = F.mse_loss(pred, x)
                total_loss += loss1.item()
                num_batches += 1
            avg_loss = total_loss / num_batches
        if avg_loss < best_loss:
            best_loss = avg_loss
            checkpoint = {
               'epoch': ep,
               'Decoder_model_state_dict': Decoder_model.state_dict(),
               'optimizer_state_dict': optim.state_dict(),
               'best_loss': best_loss
               }
            torch.save(checkpoint, f'best_Unet_FM_36M_with_evaluation_SPUS.pth')
            print(f"Checkpoint saved at epoch {ep} with new best loss: {best_loss:.6f}")




if __name__ == "__main__":
    main()

