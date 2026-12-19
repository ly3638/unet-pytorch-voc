# -*- coding: utf-8 -*-
"""DeepGlobe A3 | VGG16 + LAMF-Adaptive + WDFA. 放在 unet-pytorch-main1 根目录。
默认运行 check，临时随机初始化，读取训练集做一次前向/反向，不保存。
  python train_a3_wdfa.py check
  python train_a3_wdfa.py train
  python train_a3_wdfa.py eval                     # 默认 last，固定轮数比较
  python train_a3_wdfa.py eval --which loss        # 验证 CE + Dice 最小
  python train_a3_wdfa.py eval --which iou         # 验证 Road IoU 最高，仅作诊断
  python train_a3_wdfa.py eval --variant a1 --weights logs/你的A1目录/last_epoch_weights.pth
默认 A3 仅用 CE + Dice，不使用 WSCL。图像是唯一的推理输入。
可选独立对照：--variant strip 仅三分支与学习门控，不使用几何先验；
--variant supervised 另加骨架位置上的近似宽度监督，有单独的输出目录；
--variant a1 仅 LAMF，也可评估相同网络结构的 A2 权重。
所有 eval 仅在 val.txt 上执行，严格加载参数。不要在测试集上选权重。
"""
import argparse
import csv
import inspect
import json
import math
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from PIL import Image
from skimage.morphology import skeletonize
from tqdm import tqdm

from nets.unet_lamf import Unet as LAMFUnet
from nets.unet_training import CE_Loss, Dice_loss, get_lr_scheduler, set_optimizer_lr
from utils.dataloader_road import UnetDataset, unet_dataset_collate
from utils.utils import seed_everything, worker_init_fn

SIZE, BATCH, SEED = [512, 512], 2, 11
INIT_LR, MIN_LR = 8e-4, 8e-6
BASE_LR = min(max(BATCH / 16 * INIT_LR, 1e-5), 1e-4)
FLOOR_LR = min(max(BATCH / 16 * MIN_LR, 1e-7), 1e-6)
SPAN = 9
FOLDERS = dict(wdfa='deepglobe_A3_lamf_wdfa', strip='control_lamf_strip',
               supervised='control_lamf_wdfa_supervised', a1='control_lamf_only')
WEIGHTS = dict(last='last_epoch_weights.pth', loss='best_epoch_weights.pth',
               iou='best_road_iou_weights.pth')


def width_prior(prob):
    """从 [B,1,H,W] 道路概率得到宽度代理和三支门控先验。
    对完全置信、轴对齐且孤立的理想直路，较短截面的概率和约等于宽度，
    上限 SPAN 像素。斜路、交叉口、遮挡和预测置信度都会影响这个近似量。
    """
    r = SPAN // 2
    h = F.avg_pool2d(prob, (1, SPAN), 1, (0, r), count_include_pad=False)
    v = F.avg_pool2d(prob, (SPAN, 1), 1, (r, 0), count_include_pad=False)
    width = torch.minimum(h, v)  # 归一化短截面，范围 [0,1]
    # 较宽且连续的区域偏向局部支。窄路偏向覆盖更长的轴向支。
    prior = torch.cat((width * torch.maximum(h, v), (1-width)*h, (1-width)*v), dim=1)
    return width, prior


class WDFA(nn.Module):
    """高分辨率残差融合：64→16→三支→64。门控对每个空间位置分别归一化。"""
    def __init__(self, c=64, mid=16, use_width=True):
        super().__init__()
        self.use_width = use_width
        self.reduce = nn.Sequential(nn.Conv2d(c, mid, 1, bias=False),
                                    nn.GroupNorm(4, mid), nn.ReLU())
        self.local = nn.Conv2d(mid, mid, 3, padding=1, bias=False)
        self.horizontal = nn.Conv2d(mid, mid, (1, 7), padding=(0, 3), groups=mid, bias=False)
        self.vertical = nn.Conv2d(mid, mid, (7, 1), padding=(3, 0), groups=mid, bias=False)
        self.gate = nn.Conv2d(mid, 3, 1)
        self.expand = nn.Sequential(nn.Conv2d(mid, c, 1, bias=False), nn.GroupNorm(8, c))
        self.gain = nn.Parameter(torch.tensor(0.1))
        # 使 strip 与 wdfa 两个结构在 strict=True 下不会误读对方的权重。
        if use_width:
            self.register_buffer('width_prior_scale', torch.tensor(1.0))

    def forward(self, x, prob=None):
        z = self.reduce(x)
        scores = self.gate(z)
        width = None
        if self.use_width:
            width, prior = width_prior(prob)
            scores = scores + self.width_prior_scale * prior
        gate = scores.softmax(dim=1)
        y = (gate[:, 0:1] * self.local(z) + gate[:, 1:2] * self.horizontal(z)
             + gate[:, 2:3] * self.vertical(z))
        return x + self.gain * self.expand(y), width, gate


class A3Unet(LAMFUnet):
    def __init__(self, pretrained=False, use_width=True):
        super().__init__(num_classes=2, backbone='vgg', pretrained=pretrained, mode='adaptive')
        # 初始化附加参数不消耗随后数据洗牌所用的 CPU 随机数序列。
        with torch.random.fork_rng(devices=[]):
            self.wdfa = WDFA(self.final.in_channels, use_width=use_width)

    def forward(self, image, details=False):
        f1, f2, f3, f4, f5 = self.vgg(image)
        u4 = self.up_concat4(f4, f5)
        u3 = self.up_concat3(f3, u4)
        u2 = self.up_concat2(f2, u3)
        u1 = self.up_concat1(f1, u2)
        # 与最终分割复用同一预测头。这里从不传入真值，也不做 argmax。
        prob = self.final(u1).softmax(1)[:, 1:2] if self.wdfa.use_width else None
        refined, width, gate = self.wdfa(u1, prob)
        logits = self.final(refined)
        return (logits, width, gate) if details else logits


def build_model(device, variant, pretrained):
    if variant == 'a1':
        net = LAMFUnet(num_classes=2, backbone='vgg', pretrained=pretrained, mode='adaptive')
    else:
        net = A3Unet(pretrained=pretrained, use_width=(variant != 'strip'))
    n = sum(p.numel() for p in net.parameters())
    extra = sum(p.numel() for p in net.wdfa.parameters()) if hasattr(net, 'wdfa') else 0
    print('LAMF-Adaptive | %s | 参数量 %.6f M | 新增 %d | ImageNet 初始化 %s' %
          (variant, n/1e6, extra, pretrained))
    return net.to(device)


def read_split(data, split):
    path = data / 'VOC2007' / 'ImageSets' / 'Segmentation' / (split + '.txt')
    if not path.is_file():
        raise FileNotFoundError('找不到 %s，请用 --data 指定 VOC2007 的上一级目录' % path)
    ids = [s.split()[0] for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('名单为空或有重复，检查 %s' % path)
    return ids


def skeleton_width(mask):
    """仅供评估及可选的监督对照使用。骨架点的离散宽度代理为 2r-1，单位像素。"""
    road = np.ascontiguousarray(mask == 1)
    if not road.any():
        return np.zeros(road.shape, np.float32)
    skel = skeletonize(road)
    pad = np.pad(road.astype(np.uint8), 1)
    radius = cv2.distanceTransform(pad, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    return np.where(skel, np.maximum(2*radius-1, 1), 0).astype(np.float32)


def supervised_collate(samples):
    # 在增强之后的标签上计算。默认 A3 不经过此函数。
    images, pngs, labels = unet_dataset_collate(samples)
    widths = np.stack([skeleton_width(m) for m in pngs.numpy()])
    return images, pngs, labels, torch.from_numpy(widths)


def make_loader(ids, training, args):
    ds = UnetDataset(ids, SIZE, 2, training, str(args.data))
    use_aux = training and args.variant == 'supervised'
    return DataLoader(ds, batch_size=BATCH, shuffle=training, drop_last=training,
                      collate_fn=supervised_collate if use_aux else unet_dataset_collate,
                      num_workers=args.workers, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=partial(worker_init_fn, rank=0, seed=SEED))


def base_loss(logits, pngs, labels):
    ce = CE_Loss(logits, pngs, logits.new_ones(2), num_classes=2)
    return ce, Dice_loss(logits, labels)


def loss_for_batch(net, batch, device, args, debug=False):
    images, pngs, labels = [v.to(device, non_blocking=True) for v in batch[:3]]
    width, gate = None, None
    if args.variant != 'a1' and (debug or args.variant == 'supervised'):
        logits, width, gate = net(images, details=True)
    else:
        logits = net(images)
    if logits.shape != (len(images), 2, *SIZE):
        raise ValueError('输出尺寸错误 %s' % (logits.shape,))
    ce, dice = base_loss(logits, pngs, labels)
    total = ce + dice
    aux = logits.new_zeros(())
    if args.variant == 'supervised':
        target = batch[3].to(device, non_blocking=True)
        center = (target > 0).float()
        error = F.smooth_l1_loss(width[:, 0], (target/SPAN).clamp(max=1), reduction='none')
        aux = (error * center).sum() / center.sum().clamp_min(1)
        total = total + args.width_weight * aux
    if not torch.isfinite(total):
        raise FloatingPointError('损失异常。请检查图像、标签和网络输出。')
    return total, ce, dice, aux, width, gate


def geometry_check():
    # 两条正交的 3px 直路与一条 7px 直路，验证宽度排序、方向交换和空图。
    prob = torch.zeros(4, 1, 33, 33)
    prob[0, 0, 15:18, :] = 1
    prob[1, 0, :, 15:18] = 1
    prob[2, 0, 13:20, :] = 1
    width, prior = width_prior(prob)
    got = width[:, 0, 16, 16]*SPAN
    p = prior[:, :, 16, 16]
    if not torch.allclose(got, torch.tensor([3., 3., 7., 0.]), atol=1e-5):
        raise ValueError('合成直路宽度检查失败。')
    if p.argmax(1)[:3].tolist() != [1, 2, 0] or p[3].abs().sum() != 0:
        raise ValueError('合成直路先验方向检查失败。')
    for sample, expected in zip(prob[:, 0].numpy(), (3, 3, 7, 0)):
        if skeleton_width(sample)[16, 16] != expected:
            raise ValueError('合成道路标签宽度检查失败。')
    print('合成直路检查通过 | 水平 3px、垂直 3px、宽路 7px、空图')


def check(net, loader, device, args):
    geometry_check()
    net.train()
    for i, batch in enumerate(loader):
        if (batch[1] == 1).any():
            break
        if i >= 15:
            raise ValueError('连续16批无道路，确认道路像素为1，背景为0。')
    else:
        raise ValueError('未找到含道路的完整批次。')
    if not torch.equal(batch[2][..., 1] > 0.5, batch[1] == 1):
        raise ValueError('标签道路通道不匹配。')
    total, ce, dice, aux, width, gate = loss_for_batch(net, batch, device, args, debug=True)
    if gate is not None:
        if gate.shape != (BATCH, 3, *SIZE) or not torch.allclose(
                gate.sum(1), torch.ones_like(gate[:, 0]), atol=1e-5):
            raise ValueError('三分支门控未正确归一化。')
        print('门控', tuple(gate.shape), '| 局部/水平/垂直平均权重',
              [round(t, 4) for t in gate.detach().mean((0, 2, 3)).tolist()])
    if width is not None:
        if width.shape != (BATCH, 1, *SIZE) or not ((width >= 0) & (width <= 1)).all():
            raise ValueError('宽度代理范围或尺寸错误。')
        # 检查纯分割损失是否经过宽度分支回传，与额外宽度监督无关。
        grad = torch.autograd.grad(ce + dice, width, retain_graph=True)[0]
        if not torch.isfinite(grad).all() or grad.abs().sum().item() == 0:
            raise ValueError('分割损失没有有效传回宽度分支。')
        print('宽度代理', tuple(width.shape), '| CE+Dice 对宽度线索的梯度非零')
    total.backward()
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise ValueError('梯度缺失或不为有限值 ' + name)
        if name.startswith('wdfa.') and p.grad.abs().sum().item() == 0:
            raise ValueError('分支梯度为零 ' + name)
    print('输入', tuple(batch[0].shape), '| 输出', (BATCH, 2, *SIZE))
    print('CE %.6f | Dice %.6f | 宽度辅助项 %.6f | total %.6f' %
          (ce.item(), dice.item(), aux.item(), total.item()))
    print('检查通过 | %s | 前向与反向传播正常，未更新或保存权重。' % args.variant)
def ratio(n, d):
    return n / d if d else 0.0


def summary(hist):
    tn, fp, fn, tp = map(int, hist.ravel())
    road = ratio(tp, tp + fp + fn)
    return dict(road_iou=road, miou=(road + ratio(tn, tn + fp + fn)) / 2,
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                f1=ratio(2 * tp, 2 * tp + fp + fn))


@torch.no_grad()
def validate(net, loader, device):
    # 选权重的 val_loss 固定为 CE+Dice。逐批累积道路混淆矩阵。
    net.eval()
    loss_sum, count = 0.0, 0
    hist = np.zeros((2, 2), dtype=np.int64)
    for images, pngs, labels in tqdm(loader, desc='val', leave=False):
        logits = net(images.to(device))
        ce, dice = base_loss(logits, pngs.to(device), labels.to(device))
        loss_sum += (ce + dice).item() * len(images)
        count += len(images)
        gt, pred = pngs.numpy(), logits.argmax(1).cpu().numpy()
        ok = (gt == 0) | (gt == 1)
        hist += np.bincount(2 * gt[ok] + pred[ok], minlength=4).reshape(2, 2)
    if count != len(loader.dataset) or not math.isfinite(loss_sum):
        raise RuntimeError('验证集计数或损失异常。')
    return loss_sum / count, summary(hist)


def save_state(net, path):
    tmp = path.with_suffix('.part')
    torch.save(net.state_dict(), tmp)
    tmp.replace(path)


def train(net, train_loader, val_loader, device, args):
    out = args.run
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(data=str(args.data.resolve()), seed=SEED, input_shape=SIZE, batch=BATCH,
               train_count=len(train_loader.dataset), val_count=len(val_loader.dataset),
               init_lr=INIT_LR, base_lr=BASE_LR, min_lr_fit=FLOOR_LR, optimizer='adam',
               lr_schedule='cos', pretrained=True, backbone='vgg16', decoder='lamf_adaptive',
               variant=args.variant, freeze=False, span=SPAN, wscl=False,
               width_weight=args.width_weight, workers=args.workers, epochs=args.epochs,
               params=sum(p.numel() for p in net.parameters()), torch=str(torch.__version__),
               selection='last for fixed epoch; min val CE+Dice and max val Road IoU tracked separately')
    (out/'config.json').write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')
    optimizer = torch.optim.Adam(net.parameters(), lr=BASE_LR, betas=(0.9, 0.999), weight_decay=0)
    schedule = get_lr_scheduler('cos', BASE_LR, FLOOR_LR, args.epochs)
    best_loss, best_iou = float('inf'), -1.
    with (out/'history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        metrics = ['road_iou', 'miou', 'precision', 'recall', 'f1']
        writer.writerow(['epoch','lr','train_ce','train_dice','train_width','train_total',
                         'val_ce_dice'] + metrics + ['saved_best', 'saved_best_iou'])
        for epoch in range(args.epochs):
            net.train()
            set_optimizer_lr(optimizer, schedule, epoch)
            lr = optimizer.param_groups[0]['lr']
            values = np.zeros(4)
            bar = tqdm(train_loader, desc='%s %d/%d' % (args.variant, epoch+1, args.epochs))
            for step, batch in enumerate(bar, 1):
                optimizer.zero_grad(set_to_none=True)
                total, ce, dice, aux, width, gate = loss_for_batch(net, batch, device, args)
                total.backward()
                optimizer.step()
                values += [ce.item(), dice.item(), aux.item(), total.item()]
                if step == 1 or step % 20 == 0:
                    bar.set_postfix(lr=lr, total=values[3]/step)
                del total, ce, dice, aux, width, gate
            val_loss, m = validate(net, val_loader, device)
            save_loss, save_iou = val_loss <= best_loss, m['road_iou'] > best_iou
            if save_loss:
                best_loss = val_loss
                save_state(net, out/WEIGHTS['loss'])
            if save_iou:
                best_iou = m['road_iou']
                save_state(net, out/WEIGHTS['iou'])
            save_state(net, out/WEIGHTS['last'])
            if (epoch+1) % 5 == 0:
                save_state(net, out/('ep%03d.pth' % (epoch+1)))
            writer.writerow([epoch+1, lr, *(values/len(train_loader)), val_loss,
                             *(m[k] for k in metrics), int(save_loss), int(save_iou)])
            f.flush()
            print('Epoch %d | val CE+Dice %.5f | Road IoU %.2f%% | P %.2f%% | R %.2f%% %s %s' %
                  (epoch+1, val_loss, 100*m['road_iou'], 100*m['precision'], 100*m['recall'],
                   '[best loss]' if save_loss else '', '[best IoU]' if save_iou else ''), flush=True)
    print('训练完成。权重与 history.csv 位于', out)


def load_checkpoint(net, ckpt, variant):
    if not ckpt.is_file():
        raise FileNotFoundError('未找到 %s，请核对 --weights 或 --run。' % ckpt)
    meta = ckpt.parent/'config.json'
    if meta.is_file():
        saved = json.loads(meta.read_text(encoding='utf-8')).get('variant')
        if saved and saved != variant:
            raise ValueError('权重来自 %s，请改用 --variant %s' % (saved, saved))
    options = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        options['weights_only'] = True
    state = torch.load(ckpt, **options)
    if state and all(k.startswith('module.') for k in state):
        state = {k[7:]: v for k, v in state.items()}
    net.load_state_dict(state, strict=True)


@torch.no_grad()
def evaluate(net, val_ids, device, args):
    # 使用与 A2 相同的原图尺寸、softmax、插值和 argmax 预测流程。
    from utils.callbacks import EvalCallback
    ckpt = args.weights or args.run / WEIGHTS[args.which]
    load_checkpoint(net, ckpt, args.variant)
    net.eval()
    predictor = EvalCallback(net, SIZE, 2, val_ids, str(args.data), '.', device.type == 'cuda',
                             eval_flag=False)
    root = args.data / 'VOC2007'
    hist = np.zeros((2, 2), dtype=np.int64)
    hit_p = hit_g = n_p = n_g = 0
    bins = np.zeros((3, 2), dtype=np.int64)
    for img_id in tqdm(val_ids, desc='eval'):
        with Image.open(root/'JPEGImages'/(img_id+'.jpg')) as im:
            pred = np.asarray(predictor.get_miou_png(im))
        with Image.open(root/'SegmentationClass'/(img_id+'.png')) as mask:
            gt = np.asarray(mask)
        if gt.shape != pred.shape or gt.ndim != 2:
            raise ValueError('标签须为单通道且与预测同尺寸，检查 ' + img_id)
        valid = (gt == 0) | (gt == 1)
        hist += np.bincount(2*gt[valid].astype(np.int64)+pred[valid], minlength=4).reshape(2, 2)
        roads, guess = gt == 1, (pred == 1) & valid
        widths = skeleton_width(gt)
        s_gt, s_pred = widths > 0, skeletonize(guess)
        hit_p += int((s_pred & roads).sum())
        hit_g += int((s_gt & guess).sum())
        n_p += int(s_pred.sum())
        n_g += int(s_gt.sum())
        for i, region in enumerate((s_gt & (widths <= 4), (widths > 4) & (widths <= 10), widths > 10)):
            bins[i] += [int((region & guess).sum()), int(region.sum())]
    if n_g == 0:
        raise ValueError('整个验证集没有类别 1 的骨架，检查标签编码。')
    p, r = ratio(hit_p, n_p), ratio(hit_g, n_g)
    metrics = summary(hist)
    metrics.update(skeleton_recall=r, clDice_micro=ratio(2*p*r, p+r))
    print('权重', ckpt, '| val.txt 共', len(val_ids), '张')
    print('混淆矩阵（行是真值，列为预测，均按背景、道路排序）\n', hist)
    print(' | '.join('%s %.2f%%' % (k, 100*v) for k, v in metrics.items()))
    print('按真实标签骨架的估计宽度分组（2r-1，像素），仅统计骨架召回率')
    groups = {}
    for label, (hit, count) in zip(('<=4', '(4,10]', '>10'), bins.tolist()):
        sr = hit/count if count else None
        groups[label] = dict(hit=hit, count=count, recall=sr)
        print('%s px | %s | %d/%d' % (label, ('%.2f%%' % (100*sr)) if sr is not None else 'NA', hit, count))
    if args.report:
        result = dict(checkpoint=str(ckpt), variant=args.variant, data=str(args.data),
                      val_count=len(val_ids), confusion=hist.tolist(), metrics=metrics,
                      skeleton_recall_by_est_width=groups)
        with args.report.open('x', encoding='utf-8') as fp:
            json.dump(result, fp, ensure_ascii=False, indent=2)
        print('已保存评估结果（指标为 0 到 1 的小数）', args.report)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', nargs='?', choices=['check','train','eval'], default='check')
    parser.add_argument('--variant', choices=tuple(FOLDERS), default='wdfa')
    parser.add_argument('--data', type=Path, default=Path('/home/featurize/data/DeepGlobe_VOC_3078'))
    parser.add_argument('--run', type=Path, help='训练新建目录或评估已有目录')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--width-weight', type=float, help='仅 supervised 对照可设置，默认 0.05')
    parser.add_argument('--report', type=Path, help='可选，eval 结果另存为新 JSON 文件')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--weights', type=Path, help='eval 时指定自身可信的 .pth 路径')
    source.add_argument('--which', choices=tuple(WEIGHTS), help='eval 时选择权重，默认 last')
    args = parser.parse_args()
    args.run = args.run or Path('logs') / FOLDERS[args.variant]
    if args.action != 'eval' and (args.weights or args.which or args.report):
        parser.error('--weights、--which、--report 仅限 eval。训练从 ImageNet 预训练主干开始。')
    if args.report and (args.report.exists() or not args.report.parent.is_dir()):
        parser.error('--report 请选择已有目录中的新文件名。')
    args.which = args.which or 'last'
    if args.variant != 'supervised' and args.width_weight is not None:
        parser.error('默认 A3 只用 CE+Dice。额外宽度监督须单独运行 --variant supervised。')
    if args.width_weight is None:
        args.width_weight = 0.05 if args.variant == 'supervised' else 0.0
    if args.workers is None:
        args.workers = 4 if args.action == 'train' and torch.cuda.is_available() else 0
    if args.epochs < 1 or args.workers < 0 or not math.isfinite(args.width_weight) or args.width_weight < 0:
        parser.error('检查 epochs、workers、width-weight 参数。')
    if args.action == 'train' and args.run.exists():
        parser.error('保护已有实验，请用 --run logs/新目录名。脚本不会覆盖或自动续训。')
    seed_everything(SEED)
    cv2.setNumThreads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('模式', args.action, '| 设备', device, '| 数据', args.data, '| 目录', args.run)
    val_ids = read_split(args.data, 'val')
    if args.action == 'eval':
        evaluate(build_model(device, args.variant, False), val_ids, device, args)
        return
    train_ids = read_split(args.data, 'train')
    if len(train_ids) < BATCH or set(train_ids).intersection(val_ids):
        raise ValueError('检查训练集数量及训练/验证名单中的重复切片 ID。')
    print('train=%d | val=%d | batch=%d | seed=%d | epochs=%d' %
          (len(train_ids), len(val_ids), BATCH, SEED, args.epochs))
    print('Init_lr=%g | 缩放基准 LR=%g | 下限=%g | WSCL 关闭 | CE+Dice | 额外宽度系数=%g' %
          (INIT_LR, BASE_LR, FLOOR_LR, args.width_weight))
    if args.action == 'check':
        print('临时随机初始化，仅 train 加载 ImageNet 主干。')
    net = build_model(device, args.variant, args.action == 'train')
    train_loader = make_loader(train_ids, True, args)
    if args.action == 'check':
        check(net, train_loader, device, args)
    else:
        train(net, train_loader, make_loader(val_ids, False, args), device, args)


if __name__ == '__main__':
    main()
