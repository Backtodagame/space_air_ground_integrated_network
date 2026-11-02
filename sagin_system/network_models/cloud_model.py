from network_models.Parameters import *
import torch
import torch.nn.functional as F



def torch_get_full_cloud(clwc_range=[0.5,7.5],device ="cuda"):
    """
    Build cloud map
    
    Agrs:
        None
    
    Returns:
        cloud map with size (area, area*4))
    """
    cloud_map = torch.empty(
        size=(n_cells, n_cells*4), dtype=torch.float32, device=device
        ).uniform_(0.5,7.5)
    cloud_map = F.interpolate(
        cloud_map.unsqueeze(0).unsqueeze(0),
        size = (map_maximum_xy_axis, map_maximum_xy_axis*4),
        mode="bicubic")
    
    cloud_map = torch.clamp(cloud_map, min=clwc_range[0], max=clwc_range[1])
    return cloud_map



def get_cloudmap_t(t, cloud_map,device="cuda"):
    """
    Get cloud map at time step t in the coordinate origin (1600, 1600)

    Args:
        t (int) : time step 
        concentrated_cloud_map (area): the cloud map which is stack by a number of its copy

    Returns:
        region_t ((area, area)): cloud map at time step t 
        cell_clwc_t ((n_cells, n_cells)): clwc value calculated in cells  
    """
    shift = int(10 * t)
    region_t = cloud_map[0,0,:,shift:shift+map_maximum_xy_axis]
    region_t_4D = region_t.unsqueeze(0).unsqueeze(0)

    cell_clwcl_t = F.avg_pool2d(
        region_t_4D,
        kernel_size=map_cell_size,
        stride=map_cell_size)
    
    cell_clwcl_t = cell_clwcl_t.squeeze() / 7.5

    return region_t, cell_clwcl_t


if __name__ == "__main__":
     cloud_map = torch_get_full_cloud()
     print(cloud_map.mean())