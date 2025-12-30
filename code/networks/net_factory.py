from networks.unet import UNet, UNet_2d
from networks.VNet import VNet
from networks.vmamba import*
from networks.convnextv2 import*
import torch.nn as nn

def net_factory(net_type="mamba_unet", in_chns=1, class_num=2, mode = "train", tsne=0):
    if net_type == "unet" and mode == "train":
        net = UNet(in_chns=in_chns, class_num=class_num).cuda()
    if net_type == "mamba_unet" and mode == "train":
        net = UNet(in_chns=in_chns, class_num=class_num).cuda()
    if net_type == "VNet" and mode == "train" and tsne==0:
        net = VNet(n_channels=in_chns, n_classes=class_num, normalization='batchnorm', has_dropout=True).cuda()
    if net_type == "VNet" and mode == "test" and tsne==0:
        net = VNet(n_channels=in_chns, n_classes=class_num, normalization='batchnorm', has_dropout=False).cuda()
    return net

def BCP_net(in_chns=1, class_num=4, ema=False):
    # net = VMUNet(in_chns=in_chns, class_num=class_num, use_contrastive_head=True).cuda()
    net = UNet_2d(in_chns=in_chns, class_num=class_num).cuda()
    if ema:
        for param in net.parameters():
            param.detach_()
    return net

def AUX_net(in_chns=1, class_num=4, ema=False):
    net = VMUNet(in_chns=in_chns, class_num=class_num).cuda()
    if ema:
        for param in net.parameters():
            param.detach_()
    return net