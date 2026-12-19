# -*- coding: utf-8 -*-
"""DeepGlobe A2 = VGG16 U-Net / LAMF-Adaptive + WSCL。放在项目根目录。

python train_a2_wscl.py check        # 默认，实际训练数据一次前向和反向，不更新权重
python train_a2_wscl.py train        # 独立训练，使用 ImageNet 初始化
python train_a2_wscl.py eval         # 在全部 val.txt 上评估新实验的 best_epoch_weights.pth
python train_a2_wscl.py eval --weights logs/自己的A1目录/best_epoch_weights.pth
控制实验可指定 --alpha 0（等权骨架）或 --lam 0（不加 WSCL），另设 --run。
不修改 nets 和 utils 中的文件。依赖已通过 test_wscl.py 的 nets/wscl.py。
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
from PIL import Image
from skimage.morphology import skeletonize
from torch.utils.data import DataLoader
from tqdm import tqdm

from nets.unet_lamf import Unet
from nets.unet_training import CE_Loss, Dice_loss, get_lr_scheduler, set_optimizer_lr
from nets.wscl import make_skeleton_weight, WSCL_loss
from utils.dataloader_road import UnetDataset, unet_dataset_collate
from utils.utils import seed_everything, worker_init_fn

SIZE, BATCH, SEED = [512, 512], 2, 11
INIT_LR, MIN_LR = 8e-4, 8e-6
BASE_LR = min(max(BATCH / 16 * INIT_LR, 1e-5), 1e-4)
FLOOR_LR = min(max(BATCH / 16 * MIN_LR, 1e-7), 1e-6)
RUN = 'logs/deepglobe_A2_lamf_wscl'


def read_split(data, split):
    path = data / 'VOC2007' / 'ImageSets' / 'Segmentation' / (split + '.txt')
    if not path.is_file():
        raise FileNotFoundError('找不到 %s，--data 需指向 VOC2007 的上一级目录' % path)
    ids = [s.split()[0] for s in path.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('名单为空或有重复，检查 %s' % path)
    return ids


def collate_train(samples, alpha):
    # 原始 loader 已经同步完成图像与标签的增强。在这里从增强后的 0/1/2 标签取骨架。
    images, pngs, labels = unet_dataset_collate(samples)
    maps = np.stack([make_skeleton_weight(mask, alpha=alpha) for mask in pngs.numpy()])
    return images, pngs, labels, torch.from_numpy(maps).float()


def make_loader(ids, data, training, args):
    ds = UnetDataset(ids, SIZE, 2, training, str(data))
    combine = partial(collate_train, alpha=args.alpha) if training else unet_dataset_collate
    return DataLoader(ds, batch_size=BATCH, shuffle=training, drop_last=training,
                      collate_fn=combine, num_workers=args.workers,
                      pin_memory=torch.cuda.is_available(),
                      worker_init_fn=partial(worker_init_fn, rank=0, seed=SEED))


def build_model(device, pretrained):
    net = Unet(num_classes=2, backbone='vgg', pretrained=pretrained, mode='adaptive')
    print('LAMF-Adaptive | 参数量 %.4f M | ImageNet 初始化 %s' %
          (sum(p.numel() for p in net.parameters()) / 1e6, pretrained))
    return net.to(device)


def base_loss(logits, pngs, labels):
    ce = CE_Loss(logits, pngs, logits.new_ones(2), num_classes=2)
    return ce, Dice_loss(logits, labels)


def forward_loss(net, batch, device, lam):
    images, pngs, labels, weights = [x.to(device, non_blocking=True) for x in batch]
    logits = net(images)
    if logits.shape != (len(images), 2, *SIZE) or weights.shape != pngs.shape:
        raise ValueError('请检查模型输出及骨架尺寸 %s / %s' % (logits.shape, weights.shape))
    ce, dice = base_loss(logits, pngs, labels)
    wscl = WSCL_loss(logits, weights)
    total = ce + dice + lam * wscl
    if not torch.isfinite(total):
        raise FloatingPointError('损失异常，请检查数据标签、模型输出和学习率。')
    return total, ce, dice, wscl, logits


def check(net, loader, device, args):
    # 不调用 optimizer.step，不保存权重。个别裁剪没有道路时，继续寻找有道路的批次。
    net.train()
    for index, batch in enumerate(loader):
        if batch[3].gt(0).any():
            break
        if index >= 15:
            raise ValueError('连续 16 批无骨架，请检查道路标签是否为 1，是否误用 255。')
    else:
        raise ValueError('没有读到含道路骨架的完整批次。')
    images, pngs, labels, weights = batch
    active = weights > 0
    if (active & (pngs != 1)).any() or not torch.isfinite(weights).all():
        raise ValueError('权重图含非道路位置或非有限数值。')
    if (weights < 0).any() or weights.max() > 1 + args.alpha + 1e-5:
        raise ValueError('骨架权重范围异常。')
    if not torch.equal(labels[..., 1] > 0.5, pngs == 1):
        raise ValueError('one-hot 道路通道与整数标签不一致。')
    total, ce, dice, wscl, logits = forward_loss(net, batch, device, args.lam)
    # 单独检查 WSCL 的梯度，避免 CE 和 Dice 掩盖辅助项断梯度的问题。
    grad = torch.autograd.grad(wscl, logits, retain_graph=True)[0]
    if not torch.isfinite(grad).all() or not grad.abs().sum().item():
        raise ValueError('WSCL 对 logits 的梯度异常。')
    total.backward()
    grads = [p.grad for p in net.parameters() if p.requires_grad]
    if any(g is None for g in grads) or not torch.stack([torch.isfinite(g).all() for g in grads]).all():
        raise ValueError('网络梯度缺失或存在 NaN/Inf。')
    print('输入 %s | 输出 %s | 骨架 %s' % (tuple(images.shape), tuple(logits.shape), tuple(weights.shape)))
    print('道路像素 %d | 骨架像素 %d | 骨架位于道路内' % ((pngs == 1).sum(), active.sum()))
    print('CE %.6f | Dice %.6f | WSCL %.6f | total %.6f' %
          (ce.item(), dice.item(), wscl.item(), total.item()))
    print('A2 检查通过：WSCL 梯度非零，联合反向传播正常。未更新或保存权重。')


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
    # 选权重的 val_loss 固定为 CE+Dice，训练额外项单列。逐批累积道路混淆矩阵。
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


def train(net, train_loader, val_loader, device, args):
    # 拒绝覆盖旧实验。网络参数保存为普通 state_dict，可直接用于原 LAMF 预测代码。
    out = args.run
    out.mkdir(parents=True, exist_ok=False)
    cfg = dict(data=str(args.data.resolve()), seed=SEED, input_shape=SIZE, batch=BATCH,
               init_lr=INIT_LR, base_lr=BASE_LR, min_lr_fit=FLOOR_LR, optimizer='adam',
               lr_schedule='cos', pretrained=True, model='vgg16_lamf_adaptive', freeze=False,
               epochs=args.epochs, alpha=args.alpha, lambda_wscl=args.lam, workers=args.workers,
               selection='min val CE+Dice, full val.txt', torch=str(torch.__version__))
    (out / 'config.json').write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')
    opt = torch.optim.Adam(net.parameters(), lr=BASE_LR, betas=(0.9, 0.999), weight_decay=0)
    schedule = get_lr_scheduler('cos', BASE_LR, FLOOR_LR, args.epochs)
    best = float('inf')
    with (out / 'history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch','lr','train_ce','train_dice','train_wscl','train_total',
                         'val_ce_dice','road_iou','miou','precision','recall','f1','saved_best'])
        for epoch in range(args.epochs):
            net.train()
            set_optimizer_lr(opt, schedule, epoch)
            lr = opt.param_groups[0]['lr']
            values = np.zeros(4)
            bar = tqdm(train_loader, desc='A2 %d/%d' % (epoch + 1, args.epochs))
            for step, batch in enumerate(bar, 1):
                opt.zero_grad(set_to_none=True)
                total, ce, dice, aux, logits = forward_loss(net, batch, device, args.lam)
                total.backward()
                opt.step()
                values += [ce.item(), dice.item(), aux.item(), total.item()]
                if step == 1 or step % 20 == 0:
                    bar.set_postfix(lr=lr, total=values[3]/step, wscl=values[2]/step)
                del total, ce, dice, aux, logits
            val_loss, metrics = validate(net, val_loader, device)
            better = val_loss <= best
            if better:
                best = val_loss
                torch.save(net.state_dict(), out / 'best_epoch_weights.pth')
            torch.save(net.state_dict(), out / 'last_epoch_weights.pth')
            if (epoch + 1) % 5 == 0:
                torch.save(net.state_dict(), out / ('ep%03d.pth' % (epoch + 1)))
            writer.writerow([epoch+1, lr, *(values / len(train_loader)), val_loss,
                             *(metrics[k] for k in ['road_iou','miou','precision','recall','f1']), int(better)])
            f.flush()
            print('Epoch %d | val CE+Dice %.5f | Road IoU %.2f%% | P %.2f%% | R %.2f%% %s' %
                  (epoch+1, val_loss, 100*metrics['road_iou'], 100*metrics['precision'],
                   100*metrics['recall'], '保存 best' if better else ''))
    print('训练完成。权重与 history.csv 位于', out)


@torch.no_grad()
def evaluate(net, val_ids, device, args):
    # 沿用原项目的原分辨率预测流程。只读指定的 LAMF 权重，不更新也不覆盖它。
    from utils.callbacks import EvalCallback
    ckpt = args.weights or args.run / 'best_epoch_weights.pth'
    load_args = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        load_args['weights_only'] = True
    net.load_state_dict(torch.load(ckpt, **load_args), strict=True)
    net.eval()
    predictor = EvalCallback(net, SIZE, 2, val_ids, str(args.data), '.', device.type == 'cuda',
                             eval_flag=False)
    root = args.data / 'VOC2007'
    hist = np.zeros((2, 2), dtype=np.int64)
    hit_p = hit_g = n_p = n_g = 0
    for img_id in tqdm(val_ids, desc='eval'):
        with Image.open(root / 'JPEGImages' / (img_id + '.jpg')) as im:
            pred = np.asarray(predictor.get_miou_png(im))
        with Image.open(root / 'SegmentationClass' / (img_id + '.png')) as mask:
            gt = np.asarray(mask)
        if gt.shape != pred.shape or gt.ndim != 2:
            raise ValueError('标签须为单通道且与预测同尺寸，检查 ' + img_id)
        valid = (gt == 0) | (gt == 1)
        hist += np.bincount(2*gt[valid].astype(np.int64)+pred[valid], minlength=4).reshape(2, 2)
        roads, guess = gt == 1, (pred == 1) & valid
        s_gt, s_pred = skeletonize(roads), skeletonize(guess)
        hit_p += int((s_pred & roads).sum())
        hit_g += int((s_gt & guess).sum())
        n_p += int(s_pred.sum())
        n_g += int(s_gt.sum())
    if n_g == 0:
        raise ValueError('整个验证集没有类别 1 的骨架，检查标签编码。')
    # 全验证集分别累积骨架命中数与总数，再取两项的调和平均。
    p, r = ratio(hit_p, n_p), ratio(hit_g, n_g)
    metrics = summary(hist)
    metrics.update(skeleton_recall=r, clDice_micro=ratio(2*p*r, p+r))
    print('权重', ckpt, '| val.txt 共', len(val_ids), '张')
    print('混淆矩阵（行是真值，列为预测，顺序均为背景、道路）\n', hist)
    print(' | '.join('%s %.2f%%' % (k, 100*v) for k, v in metrics.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', nargs='?', choices=['check','train','eval'], default='check')
    parser.add_argument('--data', type=Path, default=Path('/home/featurize/data/DeepGlobe_VOC_3078'))
    parser.add_argument('--run', type=Path, default=Path(RUN), help='训练时指定新目录，拒绝覆盖')
    parser.add_argument('--weights', type=Path, help='仅 eval，填写你自己保存的 LAMF 权重路径')
    parser.add_argument('--alpha', type=float, default=2.0, help='骨架宽度系数')
    parser.add_argument('--lam', type=float, default=0.1, help='WSCL 损失系数，首轮试验值')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--workers', type=int, default=None)
    args = parser.parse_args()
    if args.workers is None:
        args.workers = 4 if args.action == 'train' and torch.cuda.is_available() else 0
    if args.epochs < 1 or args.workers < 0 or not all(math.isfinite(v) and v >= 0 for v in (args.lam, args.alpha)):
        parser.error('检查 epochs、workers、lam 和 alpha 参数。')
    if args.action != 'eval' and args.weights is not None:
        parser.error('--weights 仅适用 eval。A2 训练从 ImageNet 预训练主干开始。')
    if args.action == 'train' and args.run.exists():
        parser.error('实验目录已存在。为保护旧实验，请用 --run logs/新的目录名。')
    seed_everything(SEED)
    cv2.setNumThreads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    val_ids = read_split(args.data, 'val')
    print('运行模式', args.action, '| 设备', device, '| 数据', args.data)
    if args.action == 'check':
        print('检查使用临时随机权重。只有 train 才会加载 ImageNet 预训练主干。')
    if args.action == 'eval':
        evaluate(build_model(device, False), val_ids, device, args)
        return
    train_ids = read_split(args.data, 'train')
    if len(train_ids) < BATCH or set(train_ids).intersection(val_ids):
        raise ValueError('请检查训练集数量及训练/验证名单中的重复切片 ID。')
    print('train=%d | val=%d | batch=%d | alpha=%g | lambda=%g' %
          (len(train_ids), len(val_ids), BATCH, args.alpha, args.lam))
    print('Init_lr=%g | 缩放基准 LR=%g | 下限=%g | seed=%d' % (INIT_LR, BASE_LR, FLOOR_LR, SEED))
    net = build_model(device, args.action == 'train')
    train_loader = make_loader(train_ids, args.data, True, args)
    if args.action == 'check':
        check(net, train_loader, device, args)
    else:
        val_loader = make_loader(val_ids, args.data, False, args)
        train(net, train_loader, val_loader, device, args)


if __name__ == '__main__':
    main()
