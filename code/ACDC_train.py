import argparse
from asyncore import write
from decimal import ConversionSyntax
import logging
from multiprocessing import reduction
import os
import random
import shutil
import sys
import time
import pdb
import cv2
import matplotlib.pyplot as plt
import imageio

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from torch.nn.modules.loss import CrossEntropyLoss
from torchvision import transforms
from tqdm import tqdm
from skimage.measure import label
from networks.config import get_config
from networks.vision_transformer import SwinUnet as ViT_seg

from dataloaders.dataset1 import (BaseDataSets, RandomGenerator, TwoStreamBatchSampler, ThreeStreamBatchSampler)
from networks.net_factory import BCP_net, AUX_net, net_factory
from utils import losses, ramps, feature_memory, contrastive_losses, val_2d

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='/home/amax/zybin/database/ACDC', help='Name of Experiment')
parser.add_argument('--exp', type=str, default='BCP', help='experiment_name')
parser.add_argument('--model', type=str, default='unet', help='model_name')
parser.add_argument('--pre_iterations', type=int, default=10000, help='maximum epoch number to train')
parser.add_argument('--max_iterations', type=int, default=30000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=32, help='batch_size per gpu')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=0.01, help='segmentation network learning rate')#原始是0.01
parser.add_argument('--patch_size', type=list,  default=[224, 224], help='patch size of network input')
parser.add_argument('--seed', type=int,  default=1337, help='random seed')
parser.add_argument('--num_classes', type=int,  default=4, help='output channel of network')
# label and unlabel
parser.add_argument('--labeled_bs', type=int, default=16, help='labeled_batch_size per gpu')
parser.add_argument('--labelnum', type=int, default=7, help='labeled data')
parser.add_argument('--u_weight', type=float, default=0.5, help='weight of unlabeled pixels')
# costs
parser.add_argument('--gpu', type=str,  default='0', help='GPU to use')
parser.add_argument('--consistency', type=float, default=0.1, help='consistency')
parser.add_argument('--consistency_rampup', type=float, default=200.0, help='consistency_rampup')
parser.add_argument('--magnitude', type=float,  default='6.0', help='magnitude')
parser.add_argument('--s_param', type=int,  default=6, help='multinum of random masks')

# PCL parameters
parser.add_argument('--pcl_weight', type=float, default=1.0, help='weight for PCL loss')
parser.add_argument('--pcl_alpha', type=float, default=2.0, help='alpha parameter for PCL')

##################################################
parser.add_argument(
    '--cfg', type=str, default="/home/amax/zybin/mamba/BCP-main/code/pre_trained_weights/swin_tiny_patch4_window7_224_lite.yaml", help='path to config file', )
parser.add_argument(
    "--opts",
    help="Modify config options by adding 'KEY VALUE' pairs. ",
    default=None,
    nargs='+',
)
parser.add_argument('--zip', action='store_true', help='use zipped dataset instead of folder dataset')
parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                    help='no: no cache, '
                         'full: cache all data, '
                         'part: sharding the dataset into nonoverlapping pieces and only cache one piece')
parser.add_argument('--resume', help='resume from checkpoint')
parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
parser.add_argument('--use-checkpoint', action='store_true',
                    help="whether to use gradient checkpointing to save memory")
parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                    help='mixed precision opt level, if O0, no amp is used')
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true', help='Test throughput only')
parser.add_argument("--num_workers", default=8, type=int)
parser.add_argument("--eval_interval", default=1, type=int)

args = parser.parse_args()
config = get_config(args)


args = parser.parse_args()

dice_loss = losses.DiceLoss(n_classes=4)

def load_net(net, path):
    state = torch.load(str(path))
    net.load_state_dict(state['net'])

def load_net_opt(net, optimizer, path):
    state = torch.load(str(path))
    net.load_state_dict(state['net'])
    optimizer.load_state_dict(state['opt'])

def save_net_opt(net, optimizer, path):
    state = {
        'net':net.state_dict(),
        'opt':optimizer.state_dict(),
    }
    torch.save(state, str(path))

def get_ACDC_LargestCC(segmentation):
    class_list = []
    for i in range(1, 4):
        temp_prob = segmentation == i * torch.ones_like(segmentation)
        temp_prob = temp_prob.detach().cpu().numpy()
        labels = label(temp_prob)
        # -- with 'try'
        assert(labels.max() != 0)  # assume at least 1 CC
        largestCC = labels == np.argmax(np.bincount(labels.flat)[1:])+1
        class_list.append(largestCC * i)
    acdc_largestCC = class_list[0] + class_list[1] + class_list[2]
    return torch.from_numpy(acdc_largestCC).cuda()

def get_ACDC_2DLargestCC(segmentation):
    batch_list = []
    N = segmentation.shape[0]
    for i in range(0, N):
        class_list = []
        for c in range(1, 4):
            temp_seg = segmentation[i] #== c *  torch.ones_like(segmentation[i])
            temp_prob = torch.zeros_like(temp_seg)
            temp_prob[temp_seg == c] = 1
            temp_prob = temp_prob.detach().cpu().numpy()
            labels = label(temp_prob)          
            if labels.max() != 0:
                largestCC = labels == np.argmax(np.bincount(labels.flat)[1:])+1
                class_list.append(largestCC * c)
            else:
                class_list.append(temp_prob)
        
        n_batch = class_list[0] + class_list[1] + class_list[2]
        batch_list.append(n_batch)

    return torch.Tensor(batch_list).cuda()
    

def get_ACDC_masks(output, nms=0):
    probs = F.softmax(output, dim=1)
    _, probs = torch.max(probs, dim=1)
    if nms == 1:
        probs = get_ACDC_2DLargestCC(probs)      
    return probs

def get_current_consistency_weight(epoch):
    # Consistency ramp-up from https://arxiv.org/abs/1610.02242
    return 5* args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)

def update_model_ema(model, ema_model, alpha):
    model_state = model.state_dict()
    model_ema_state = ema_model.state_dict()
    new_dict = {}
    for key in model_state:
        new_dict[key] = alpha * model_ema_state[key] + (1 - alpha) * model_state[key]
    ema_model.load_state_dict(new_dict)

def generate_mask(img):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y).cuda()
    mask = torch.ones(img_x, img_y).cuda()
    patch_x, patch_y = int(img_x*2/3), int(img_y*2/3)
    w = np.random.randint(0, img_x - patch_x)
    h = np.random.randint(0, img_y - patch_y)
    mask[w:w+patch_x, h:h+patch_y] = 0
    loss_mask[:, w:w+patch_x, h:h+patch_y] = 0
    return mask.long(), loss_mask.long()

def random_mask(img, shrink_param=3):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y).cuda()
    x_split, y_split = int(img_x / shrink_param), int(img_y / shrink_param)
    patch_x, patch_y = int(img_x*2/(3*shrink_param)), int(img_y*2/(3*shrink_param))
    mask = torch.ones(img_x, img_y).cuda()
    for x_s in range(shrink_param):
        for y_s in range(shrink_param):
            w = np.random.randint(x_s*x_split, (x_s+1)*x_split-patch_x)
            h = np.random.randint(y_s*y_split, (y_s+1)*y_split-patch_y)
            mask[w:w+patch_x, h:h+patch_y] = 0
            loss_mask[:, w:w+patch_x, h:h+patch_y] = 0
    return mask.long(), loss_mask.long()

def contact_mask(img):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y).cuda()
    mask = torch.ones(img_x, img_y).cuda()
    patch_y = int(img_y *4/9)
    h = np.random.randint(0, img_y-patch_y)
    mask[h:h+patch_y, :] = 0
    loss_mask[:, h:h+patch_y, :] = 0
    return mask.long(), loss_mask.long()

def mix_loss(output, img_l, patch_l, mask, l_weight=1.0, u_weight=0.5, unlab=False):
    CE = nn.CrossEntropyLoss(reduction='none')
    img_l, patch_l = img_l.type(torch.int64), patch_l.type(torch.int64)
    output_soft = F.softmax(output, dim=1)
    image_weight, patch_weight = l_weight, u_weight
    if unlab:
        image_weight, patch_weight = u_weight, l_weight
    patch_mask = 1 - mask
    loss_dice = dice_loss(output_soft, img_l.unsqueeze(1), mask.unsqueeze(1)) * image_weight
    # import ipdb;ipdb.set_trace()
    loss_dice += dice_loss(output_soft, patch_l.unsqueeze(1), patch_mask.unsqueeze(1)) * patch_weight
    loss_ce = image_weight * (CE(output, img_l) * mask).sum() / (mask.sum() + 1e-16) 
    loss_ce += patch_weight * (CE(output, patch_l) * patch_mask).sum() / (patch_mask.sum() + 1e-16)#loss = loss_ce
    return loss_dice, loss_ce

def mix_loss_sup(output, img_l, patch_l, mask, l_weight=1.0, u_weight=0.5, unlab=False):
    """
    只计算有标签区域的监督损失（Dice + CE），忽略无标签区域。
    img_l: mask==1 区域的标签
    patch_l: mask==0 区域的标签
    mask: 1 表示 img_l 区域，0 表示 patch_l 区域
    unlab: True 表示 img_l 是伪标签、patch_l 是有标签
    """
    CE = nn.CrossEntropyLoss(reduction='none')
    img_l, patch_l = img_l.type(torch.int64), patch_l.type(torch.int64)
    output_soft = F.softmax(output, dim=1)

    # 判断有标签的那一块区域
    if unlab:
        # 无标签分支：有标签在 patch_l 区域
        gt_mask = (1 - mask).float()
        gt_label = patch_l
    else:
        # 有标签分支：有标签在 img_l 区域
        gt_mask = mask.float()
        gt_label = img_l

    # Dice loss（只在有标签区域计算）
    loss_dice = dice_loss(output_soft, gt_label.unsqueeze(1), gt_mask.unsqueeze(1)) * l_weight

    # CE loss（只在有标签区域计算）
    loss_ce = (CE(output, gt_label) * gt_mask).sum() / (gt_mask.sum() + 1e-16)
    loss_ce = loss_ce * l_weight

    return loss_dice, loss_ce

def patients_to_slices(dataset, patiens_num):
    ref_dict = None
    if "ACDC" in dataset:
        ref_dict = {"1": 32, "3": 68, "7": 136,
                    "14": 256, "21": 396, "28": 512, "35": 664, "70": 1312}
    elif "Prostate":
        ref_dict = {"2": 27, "4": 53, "8": 120,
                    "12": 179, "16": 256, "21": 312, "42": 623}
    else:
        print("Error")
    return ref_dict[str(patiens_num)]

def pre_train(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    max_iterations = args.pre_iterations
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    pre_trained_model = os.path.join(pre_snapshot_path,'{}_best_model.pth'.format(args.model))
    labeled_sub_bs, unlabeled_sub_bs = int(args.labeled_bs/2), int((args.batch_size-args.labeled_bs) / 2)
     

    model = BCP_net(in_chns=1, class_num=num_classes)
    # print(model)

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    db_train = BaseDataSets(base_dir=args.root_path,
                            split="train",
                            num=None,
                            transform=transforms.Compose([RandomGenerator(args.patch_size)]))
    db_val = BaseDataSets(base_dir=args.root_path, split="val")
    total_slices = len(db_train)
    labeled_slice = patients_to_slices(args.root_path,args.labelnum)
    print("Total slices is: {}, labeled slices is:{}".format(total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch_size, args.batch_size-args.labeled_bs)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)

    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)

    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("Start pre_training")
    logging.info("{} iterations per epoch".format(len(trainloader)))

    model.train()

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = 0.0
    best_hd = 100
    iterator = tqdm(range(max_epoch), ncols=70)
    for _ in iterator:
        for _, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

            img_a, img_b = volume_batch[:labeled_sub_bs], volume_batch[labeled_sub_bs:args.labeled_bs]
            lab_a, lab_b = label_batch[:labeled_sub_bs], label_batch[labeled_sub_bs:args.labeled_bs]
            img_mask, loss_mask = generate_mask(img_a)
            gt_mixl = lab_a * img_mask + lab_b * (1 - img_mask)

            # model 训练
            net_input = img_a * img_mask + img_b * (1 - img_mask)
            out_mixl = model(net_input)        
            loss_dice, loss_ce = mix_loss(out_mixl, lab_a, lab_b, loss_mask, u_weight=1.0, unlab=True)
            loss = (loss_dice + loss_ce) / 2     

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            iter_num += 1

            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/mix_dice', loss_dice, iter_num)
            writer.add_scalar('info/mix_ce', loss_ce, iter_num)  

            logging.info('iteration %d: loss: %f, mix_dice: %f, mix_ce: %f')
                
            if iter_num % 20 == 0:
                image = net_input[1, 0:1, :, :]
                writer.add_image('pre_train/Mixed_Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(out_mixl, dim=1), dim=1, keepdim=True)
                writer.add_image('pre_train/Mixed_Prediction', outputs[1, ...] * 50, iter_num)
                labs = gt_mixl[1, ...].unsqueeze(0) * 50
                writer.add_image('pre_train/Mixed_GroundTruth', labs, iter_num)

            if iter_num > 0 and iter_num % 200 == 0:
                model.eval()
                metric_list = 0.0
                for _, sampled_batch in enumerate(valloader):
                    metric_i = val_2d.test_single_volume(sampled_batch["image"], sampled_batch["label"], model, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                for class_i in range(num_classes-1):
                    writer.add_scalar('info/val_{}_dice'.format(class_i+1), metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/val_{}_hd95'.format(class_i+1), metric_list[class_i, 1], iter_num)

                performance = np.mean(metric_list, axis=0)[0]

                
                writer.add_scalar('info/val_mean_dice', performance, iter_num)

                if performance > best_performance:
                    best_performance = performance
                    save_mode_path = os.path.join(snapshot_path, 'iter_{}_dice_{}.pth'.format(iter_num, round(best_performance, 4)))
                    save_best_path = os.path.join(snapshot_path,'{}_best_model.pth'.format(args.model))
                    save_net_opt(model, optimizer, save_mode_path)
                    save_net_opt(model, optimizer, save_best_path)
                    logging.info('Saved best main model with dice: %.4f' % best_performance)
                logging.info('iteration %d : mean_dice : %f' % (iter_num, performance))
                
                model.train()

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()


def calculate_pcl_weights(pred1, pred2, alpha=2.0):
    """
    Calculate pixel-wise consistency weights based on PCL method
    Args:
        pred1: predictions from model 1 (softmax probabilities)
        pred2: predictions from model 2 (softmax probabilities)
        alpha: hyper-parameter for consistency weight calculation
    Returns:
        pcl_weights: pixel-wise consistency weights
    """
    # Convert to foreground probabilities (assuming class 1 is foreground)
    # For multi-class, we use the max probability as uncertainty measure
    prob1 = torch.max(pred1, dim=1)[0]  # [B, H, W]
    prob2 = torch.max(pred2, dim=1)[0]  # [B, H, W]
    
    # Calculate pixel-wise inconsistency Δi = |ŷh1_i - ŷh2_i|
    delta_i = torch.abs(prob1 - prob2)
    
    # Calculate average predictions ŷh_i = avg(ŷh1_i, ŷh2_i)
    avg_pred = (prob1 + prob2) / 2.0
    
    # Calculate L2 distance from 0.5 (uncertainty measure)
    mu = 0.5
    uncertainty_term = torch.pow(avg_pred - mu, 2)
    
    # Calculate pixel-wise consistency weight
    # ωpc_i = (1 - Δα_i) * ||ŷh_i - μ||²_2
    pcl_weights = (1 - torch.pow(delta_i, alpha)) * uncertainty_term
    
    return pcl_weights

def pcl_loss(student_pred, pseudo_labels, pcl_weights, mask):
    """
    Calculate PCL loss with dynamic pixel-wise weighting
    Args:
        student_pred: student model predictions (logits)
        pseudo_labels: pseudo labels for unlabeled regions
        pcl_weights: pixel-wise consistency weights
        mask: mask indicating unlabeled regions (0 for unlabeled, 1 for labeled)
    """
    # Apply mask to focus on unlabeled regions
    unlabeled_mask = (1 - mask).float()
    
    # Convert predictions to probabilities
    student_prob = F.softmax(student_pred, dim=1)
    
    # Binary cross-entropy loss for each class
    bce_loss = 0.0
    num_classes = student_prob.shape[1]
    
    for c in range(num_classes):
        # Get binary labels for class c
        binary_labels = (pseudo_labels == c).float()
        
        # Calculate BCE loss for this class
        class_bce = -(binary_labels * torch.log(student_prob[:, c] + 1e-8) + 
                     (1 - binary_labels) * torch.log(1 - student_prob[:, c] + 1e-8))
        
        # Apply PCL weights and unlabeled mask
        weighted_bce = class_bce * pcl_weights * unlabeled_mask
        
        # Sum over spatial dimensions and average over batch
        bce_loss += weighted_bce.sum() / (unlabeled_mask.sum() + 1e-8)
    
    return bce_loss / num_classes

def self_train(args ,pre_snapshot_path, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    max_iterations = args.max_iterations
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    pre_trained_model = os.path.join(pre_snapshot_path,'{}_best_model.pth'.format(args.model))
    labeled_sub_bs, unlabeled_sub_bs = int(args.labeled_bs/2), int((args.batch_size-args.labeled_bs) / 2)
     
    model = BCP_net(in_chns=1, class_num=num_classes).cuda()
    aux_model = ViT_seg(config, img_size=args.patch_size, num_classes=num_classes)
    aux_model.load_from(config)  # 加载预训练
    aux_model = aux_model.cuda()
    ema_model = BCP_net(in_chns=1, class_num=num_classes, ema=True).cuda()

    def calculate_params_simple(model):
        """
        简单计算参数量（不需要额外库）
        """
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        return total_params, trainable_params

    # 在模型初始化后使用
    student_total, student_trainable = calculate_params_simple(model)
    aux_total, aux_trainable = calculate_params_simple(aux_model)
    teacher_total, teacher_trainable = calculate_params_simple(ema_model)

    logging.info(f"Student Model Parameters: {student_total/1e6:.2f}M")
    logging.info(f"Auxiliary Model Parameters: {aux_total/1e6:.2f}M") 
    logging.info(f"Teacher Model Parameters: {teacher_total/1e6:.2f}M")
    logging.info(f"Inference only uses student model: {student_total/1e6:.2f}M parameters")

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    db_train = BaseDataSets(base_dir=args.root_path,
                            split="train",
                            num=None,
                            transform=transforms.Compose([RandomGenerator(args.patch_size)]))
    db_val = BaseDataSets(base_dir=args.root_path, split="val")
    total_slices = len(db_train)
    labeled_slice = patients_to_slices(args.root_path,args.labelnum)
    print("Total slices is: {}, labeled slices is:{}".format(total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch_size, args.batch_size-args.labeled_bs)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)

    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)

    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    aux_optimizer = optim.SGD(aux_model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    # optimizer = torch.optim.AdamW(model.parameters(), lr=args.base_lr, weight_decay=1e-4) #mamba网络建议使用AdamW，对权重衰减更稳健
    load_net(ema_model, pre_trained_model)
    load_net_opt(model, optimizer, pre_trained_model)
    # load_net(aux_model, pre_trained_model)  # 辅助模型也从预训练模型初始化,更换模型后不能使用
    logging.info("Loaded from {}".format(pre_trained_model))

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("Start self_training")
    logging.info("{} iterations per epoch".format(len(trainloader)))

    model.train()
    aux_model.train()
    ema_model.train()

    ce_loss = CrossEntropyLoss()

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = 0.0
    best_hd = 100
    iterator = tqdm(range(max_epoch), ncols=70)
    for _ in iterator:
        for _, sampled_batch in enumerate(trainloader):
            volume_batch_w, volume_batch_s, label_batch = sampled_batch['image'], sampled_batch['image_s'], sampled_batch['label']
            volume_batch_w, volume_batch_s, label_batch = volume_batch_w.cuda(), volume_batch_s.cuda(), label_batch.cuda()

            img_sa, img_sb = volume_batch_s[:labeled_sub_bs], volume_batch_s[labeled_sub_bs:args.labeled_bs]
            uimg_sa, uimg_sb = volume_batch_s[args.labeled_bs:args.labeled_bs + unlabeled_sub_bs], volume_batch_s[args.labeled_bs + unlabeled_sub_bs:]
            img_wa, img_wb = volume_batch_w[:labeled_sub_bs], volume_batch_w[labeled_sub_bs:args.labeled_bs]
            uimg_wa, uimg_wb = volume_batch_w[args.labeled_bs:args.labeled_bs + unlabeled_sub_bs], volume_batch_w[args.labeled_bs + unlabeled_sub_bs:]
            ulab_a, ulab_b = label_batch[args.labeled_bs:args.labeled_bs + unlabeled_sub_bs], label_batch[args.labeled_bs + unlabeled_sub_bs:]
            lab_a, lab_b = label_batch[:labeled_sub_bs], label_batch[labeled_sub_bs:args.labeled_bs]

            ###BCP(对强增强数据)
            with torch.no_grad():
                pre_a = ema_model(uimg_wa)
                pre_b = ema_model(uimg_wb)#教师模型对弱增强无标签数据生成伪标签
                softmax_pre_a = torch.softmax(pre_a, dim=1)
                softmax_pre_b = torch.softmax(pre_b, dim=1)
                plab_a = get_ACDC_masks(pre_a, nms=1)
                plab_b = get_ACDC_masks(pre_b, nms=1)

                aux_pre_a = aux_model(uimg_wa)
                aux_pre_b = aux_model(uimg_wb)
                softmax_aux_pre_a = torch.softmax(aux_pre_a, dim=1)
                softmax_aux_pre_b = torch.softmax(aux_pre_b, dim=1)
                aux_plab_a = get_ACDC_masks(aux_pre_a, nms=1)
                aux_plab_b = get_ACDC_masks(aux_pre_b, nms=1)

                pcl_weights_unl = calculate_pcl_weights(softmax_aux_pre_a, softmax_pre_a, alpha=args.pcl_alpha)
                pcl_weights_l = calculate_pcl_weights(softmax_aux_pre_b, softmax_pre_b, alpha=args.pcl_alpha)


                img_mask, loss_mask = generate_mask(img_wa)
                unl_label = ulab_a * img_mask + lab_a * (1 - img_mask)
                l_label = lab_b * img_mask + ulab_b * (1 - img_mask)

            consistency_weight = get_current_consistency_weight(iter_num//150)

            ###学生模型
            net_input_unl = uimg_sa * img_mask + img_sa * (1 - img_mask)
            net_input_l = img_sb * img_mask + uimg_sb * (1 - img_mask)
            out_unl = model(net_input_unl)
            out_l = model(net_input_l)
            unl_dice, unl_ce = mix_loss(out_unl, plab_a, lab_a, loss_mask, u_weight=args.u_weight, unlab=True)
            l_dice, l_ce = mix_loss(out_l, lab_b, plab_b, loss_mask, u_weight=args.u_weight)

            ###辅助模型
            aux_input_unl = uimg_wa * img_mask + img_wb * (1 - img_mask)
            aux_input_l = img_wb * img_mask + uimg_wb * (1 - img_mask)
            aux_out_unl = aux_model(aux_input_unl)
            aux_out_l = aux_model(aux_input_l)
            aux_unl_dice, aux_unl_ce = mix_loss_sup(aux_out_unl, aux_plab_a, lab_a, loss_mask, u_weight=args.u_weight, unlab=True)
            aux_l_dice, aux_l_ce = mix_loss_sup(aux_out_l, lab_b, aux_plab_b, loss_mask, u_weight=args.u_weight)

            ##生成权重
            U_a = (softmax_pre_a[1] - softmax_aux_pre_a[1])**2 #L2距离
            U_b = (softmax_pre_b[1] - softmax_aux_pre_b[1])**2 

            loss_weight_a = torch.exp(-1.0 * U_a)
            loss_weight_b = torch.exp(-1.0 * U_b)

            #cutmix之后的输出取 无标签部分做一致性
            softmax_sub_ua_aux = torch.softmax(aux_out_unl * img_mask, dim=1)
            softmax_sub_ub_aux = torch.softmax(aux_out_l * (1 - img_mask), dim=1)
            softmax_sub_ua = torch.softmax(out_unl * img_mask, dim=1)
            softmax_sub_ub = torch.softmax(out_l * (1 - img_mask), dim=1)
            consistency_sub_ua = ((softmax_sub_ua[1] - softmax_sub_ua_aux[1]) ** 2)
            consistency_sub_ub = ((softmax_sub_ub[1] - softmax_sub_ub_aux[1]) ** 2)

            consistency_loss_a_sum = (consistency_sub_ua * loss_weight_a).sum(-1).sum(-1).sum(-1)
            consistency_loss_a_deno = loss_weight_a.sum(-1).sum(-1).sum(-1) + 1e-16
            consistency_loss_a = (consistency_loss_a_sum / consistency_loss_a_deno).mean()

            consistency_loss_b_sum = (consistency_sub_ub * loss_weight_b).sum(-1).sum(-1).sum(-1)
            consistency_loss_b_deno = loss_weight_b.sum(-1).sum(-1).sum(-1) + 1e-16
            consistency_loss_b = (consistency_loss_b_sum / consistency_loss_b_deno).mean()

            consistency_loss = (consistency_loss_a + consistency_loss_b)/2

            ### PCL Loss Calculation
            pcl_loss_unl = pcl_loss(out_unl, plab_a, pcl_weights_unl, 1 - loss_mask)
            
            # For labeled branch: unlabeled regions are masked by (1-img_mask) (value=0 in loss_mask, so use img_mask)
            pcl_loss_l = pcl_loss(out_l, plab_b, pcl_weights_l, loss_mask)  # Note: using img_mask here
            total_pcl_loss = (pcl_loss_unl + pcl_loss_l) / 2

            loss_ce = unl_ce + l_ce 
            loss_dice = unl_dice + l_dice

            loss = (loss_dice + loss_ce) / 2 + consistency_weight * consistency_loss

            ###辅助模型有监督损失
            aux_loss_ce = aux_unl_ce + aux_l_ce
            aux_loss_dice = aux_unl_dice + aux_l_dice
            aux_loss = (aux_loss_ce + aux_loss_dice) / 2 + consistency_weight * consistency_loss + args.pcl_weight * total_pcl_loss

            optimizer.zero_grad()
            aux_optimizer.zero_grad()
            loss.backward(retain_graph=True)
            optimizer.step()
            
            aux_loss.backward()
            aux_optimizer.step()

            iter_num += 1
            update_model_ema(model, ema_model, 0.99)

            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/aux_total_loss', aux_loss, iter_num)
            writer.add_scalar('info/mix_dice', loss_dice, iter_num)
            writer.add_scalar('info/mix_ce', loss_ce, iter_num)
            writer.add_scalar('info/consistency_weight', consistency_weight, iter_num)     

            logging.info('iteration %d: loss: %f, aux_loss: %f, mix_dice: %f, mix_ce: %f'%(iter_num, loss, aux_loss, loss_dice, loss_ce))
                
            if iter_num % 20 == 0:
                image = net_input_unl[1, 0:1, :, :]
                writer.add_image('train/Un_Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(out_unl, dim=1), dim=1, keepdim=True)
                writer.add_image('train/Un_Prediction', outputs[1, ...] * 50, iter_num)
                labs = unl_label[1, ...].unsqueeze(0) * 50
                writer.add_image('train/Un_GroundTruth', labs, iter_num)

                image_l = net_input_l[1, 0:1, :, :]
                writer.add_image('train/L_Image', image_l, iter_num)
                outputs_l = torch.argmax(torch.softmax(out_l, dim=1), dim=1, keepdim=True)
                writer.add_image('train/L_Prediction', outputs_l[1, ...] * 50, iter_num)
                labs_l = l_label[1, ...].unsqueeze(0) * 50
                writer.add_image('train/L_GroundTruth', labs_l, iter_num)

            if iter_num > 0 and iter_num % 200 == 0:
                model.eval()
                metric_list = 0.0
                for _, sampled_batch in enumerate(valloader):
                    metric_i = val_2d.test_single_volume(sampled_batch["image"], sampled_batch["label"], model, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                for class_i in range(num_classes-1):
                    writer.add_scalar('info/val_{}_dice'.format(class_i+1), metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/val_{}_hd95'.format(class_i+1), metric_list[class_i, 1], iter_num)

                performance = np.mean(metric_list, axis=0)[0]
                writer.add_scalar('info/val_mean_dice', performance, iter_num)

                if performance > best_performance:
                    best_performance = performance
                    save_mode_path = os.path.join(snapshot_path, 'iter_{}_dice_{}.pth'.format(iter_num, round(best_performance, 4)))
                    save_best_path = os.path.join(snapshot_path,'{}_best_model.pth'.format(args.model))
                    torch.save(model.state_dict(), save_mode_path)
                    torch.save(model.state_dict(), save_best_path)

                logging.info('iteration %d : mean_dice : %f' % (iter_num, performance))
                model.train()

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()


if __name__ == "__main__":
    if args.deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)

    # -- path to save models
    pre_snapshot_path = "./model/BCP/ACDC_{}_{}_labeled/pre_train_224".format(args.exp, args.labelnum)
    self_snapshot_path = "./model/BCP/ACDC_{}_{}_labeled/self_train_d".format(args.exp, args.labelnum)
    for snapshot_path in [pre_snapshot_path, self_snapshot_path]:
        if not os.path.exists(snapshot_path):
            os.makedirs(snapshot_path)
    shutil.copy('/home/amax/zybin/mamba/BCP-main/code/ACDC_BCP_train.py', self_snapshot_path)

    # #Pre_train
    # logging.basicConfig(filename=pre_snapshot_path+"/log.txt", level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    # logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    # logging.info(str(args))
    # pre_train(args, pre_snapshot_path)

    #Self_train
    print(pre_snapshot_path)
    logging.basicConfig(filename=self_snapshot_path+"/log.txt", level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    self_train(args, pre_snapshot_path, self_snapshot_path)

    


