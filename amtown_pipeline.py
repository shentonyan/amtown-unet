import argparse, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm
import matplotlib.pyplot as plt

REPO = Path('/home/daism/Pytorch-UNet')
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from unet import UNet
from utils.dice_score import dice_loss

ROOT = Path('/home/daism/unet_dataset')
CMAP_PATH = ROOT / 'cmap.py'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = torch.cuda.is_available()
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
TRAIN_SPLITS, TEST_SPLITS = ['01', '03'], ['02']

ns = {}
exec(CMAP_PATH.read_text(), ns)
CMAP = {int(k): v for k, v in ns['cmap'].items()}
all_classes = set()
for split in TRAIN_SPLITS + TEST_SPLITS:
    mask_dir = ROOT / 'interval5_CAM_label' / f'interval5_AMtown{split}' / 'interval5_CAM_label_id'
    for p in mask_dir.glob('*.png'):
        all_classes.update(np.unique(np.array(Image.open(p), dtype=np.uint8)).tolist())
VALID_CLASS_IDS = [cid for cid, info in sorted(CMAP.items()) if info['name'] and cid in all_classes]
ID_TO_IDX = {cid: i for i, cid in enumerate(VALID_CLASS_IDS)}
IDX_TO_ID = {i: cid for cid, i in ID_TO_IDX.items()}
NUM_CLASSES = len(VALID_CLASS_IDS)
ID2RGB = np.zeros((256, 3), dtype=np.uint8)
for idx, cid in IDX_TO_ID.items():
    ID2RGB[idx] = np.array(CMAP[cid]['RGB'], dtype=np.uint8)

class AMtownDataset(Dataset):
    def __init__(self, split_ids, scale=1.0):
        self.scale = scale
        self.samples = []
        for split in split_ids:
            img_dir = ROOT / f'interval5_AMtown{split}' / 'interval5_CAM'
            mask_dir = ROOT / 'interval5_CAM_label' / f'interval5_AMtown{split}' / 'interval5_CAM_label_id'
            for img_path in sorted(img_dir.glob('*.jpg')):
                mask_path = mask_dir / f'{img_path.stem}.png'
                if mask_path.exists():
                    self.samples.append((f'AMtown{split}_{img_path.stem}', img_path, mask_path))
        if not self.samples:
            raise RuntimeError('No samples found')
    def __len__(self):
        return len(self.samples)
    def _resize(self, img, is_mask):
        if self.scale == 1.0:
            return img
        w, h = img.size
        return img.resize((int(w * self.scale), int(h * self.scale)), Image.NEAREST if is_mask else Image.BICUBIC)
    def __getitem__(self, idx):
        stem, img_path, mask_path = self.samples[idx]
        img = self._resize(Image.open(img_path).convert('RGB'), False)
        mask = self._resize(Image.open(mask_path), True)
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        raw = np.asarray(mask, dtype=np.uint8)
        y = np.zeros_like(raw, dtype=np.int64)
        for cid, mapped in ID_TO_IDX.items():
            y[raw == cid] = mapped
        return {'image': torch.from_numpy(x).float().contiguous(), 'mask': torch.from_numpy(y).long().contiguous(), 'stem': stem}

def colorize(mask_idx):
    return ID2RGB[mask_idx]

def conf_update(conf, pred, target, nc):
    label = nc * target.astype('int64') + pred.astype('int64')
    conf += np.bincount(label.reshape(-1), minlength=nc**2).reshape(nc, nc)

def metrics(conf):
    diag = np.diag(conf).astype(np.float64)
    sr = conf.sum(1).astype(np.float64)
    sc = conf.sum(0).astype(np.float64)
    total = conf.sum().astype(np.float64)
    union = sr + sc - diag
    iou = diag / (union + 1e-10)
    dice = 2 * diag / (sr + sc + 1e-10)
    acc = diag / (sr + 1e-10)
    valid = sr > 0
    freq = sr / (total + 1e-10)
    return {
        'pixel_accuracy': float(diag.sum() / (total + 1e-10)),
        'mean_iou': float(np.mean(iou[valid])),
        'mean_dice': float(np.mean(dice[valid])),
        'mean_accuracy': float(np.mean(acc[valid])),
        'fwiou': float((freq[valid] * iou[valid]).sum()),
        'per_class_iou': [float(x) for x in iou.tolist()],
        'per_class_dice': [float(x) for x in dice.tolist()],
        'valid_classes': [int(c) for c in np.arange(conf.shape[0])[valid].tolist()],
    }

def dice_no_bg(logits, target):
    probs = F.softmax(logits, dim=1)
    pred1 = F.one_hot(probs.argmax(1), NUM_CLASSES).permute(0, 3, 1, 2).float()
    tgt1 = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2).float()
    return 1.0 - float(dice_loss(pred1[:, 1:], tgt1[:, 1:], multiclass=True))

def weighted_model_score(val):
    return 0.5 * val['mean_iou'] + 0.35 * val['mean_dice'] + 0.15 * val['fwiou']

@torch.inference_mode()
def evaluate(model, loader, desc='Eval'):
    model.eval()
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    dice_scores = []
    for b in tqdm(loader, desc=desc, unit='batch', leave=False):
        x = b['image'].to(device=DEVICE, dtype=torch.float32, memory_format=torch.channels_last, non_blocking=True)
        y = b['mask'].to(device=DEVICE, dtype=torch.long, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=USE_AMP):
            logits = model(x)
        pred = logits.argmax(1).cpu().numpy()
        tgt = y.cpu().numpy()
        for p, t in zip(pred, tgt):
            conf_update(conf, p, t, NUM_CLASSES)
        dice_scores.append(dice_no_bg(logits, y))
    m = metrics(conf)
    m['val_dice_no_bg'] = float(np.mean(dice_scores)) if dice_scores else 0.0
    model.train()
    return m

def make_loaders(scale, batch, workers, seed, val_percent):
    full_train = AMtownDataset(TRAIN_SPLITS, scale)
    n_val = int(len(full_train) * val_percent)
    n_train = len(full_train) - n_val
    train_ds, val_ds = random_split(full_train, [n_train, n_val], generator=torch.Generator().manual_seed(seed))
    test_ds = AMtownDataset(TEST_SPLITS, scale)
    args = dict(batch_size=batch, num_workers=workers, pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)
    return (
        DataLoader(train_ds, shuffle=True, **args),
        DataLoader(val_ds, shuffle=False, **args),
        DataLoader(test_ds, shuffle=False, **args),
        train_ds, val_ds, test_ds,
    )

def benchmark(args):
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    train_loader, val_loader, _, train_ds, val_ds, _ = make_loaders(args.scale, args.batch_size, args.num_workers, args.seed, args.val_percent)
    model = UNet(n_channels=3, n_classes=NUM_CLASSES, bilinear=False).to(device=DEVICE, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-8)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    crit = nn.CrossEntropyLoss()
    train_steps_per_epoch = len(train_loader)
    val_steps_per_epoch = len(val_loader)
    steps = min(args.benchmark_steps, train_steps_per_epoch)
    start = time.perf_counter()
    processed = 0
    peak = 0.0
    model.train()
    iterator = iter(train_loader)
    for i in range(steps):
        b = next(iterator)
        x = b['image'].to(device=DEVICE, dtype=torch.float32, memory_format=torch.channels_last, non_blocking=True)
        y = b['mask'].to(device=DEVICE, dtype=torch.long, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=USE_AMP):
            logits = model(x)
            ce = crit(logits, y)
            y1 = F.one_hot(y, NUM_CLASSES).permute(0, 3, 1, 2).float()
            loss = ce + dice_loss(F.softmax(logits, dim=1), y1, multiclass=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        processed += x.shape[0]
        if torch.cuda.is_available():
            peak = max(peak, torch.cuda.max_memory_allocated() / 1024**3)
    elapsed = time.perf_counter() - start
    sec_per_step = elapsed / max(steps, 1)
    sec_per_epoch = sec_per_step * train_steps_per_epoch
    result = {
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'steps_measured': steps,
        'train_samples': len(train_ds),
        'val_samples': len(val_ds),
        'train_steps_per_epoch': train_steps_per_epoch,
        'val_steps_per_epoch': val_steps_per_epoch,
        'sec_per_step': sec_per_step,
        'sec_per_epoch': sec_per_epoch,
        'train_only_sec_per_epoch': sec_per_epoch,
        'hours_for_65_epochs': sec_per_epoch * args.epochs / 3600.0,
        'train_only_hours_for_epochs': sec_per_epoch * args.epochs / 3600.0,
        'samples_per_sec': processed / elapsed,
        'peak_gpu_gb': peak,
        'device': str(DEVICE),
        'timing_note': 'Benchmark measures training-loop time only; validation, checkpointing, testing, plots, and report writing are excluded.',
    }
    print(json.dumps(result, indent=2))

def train_full(args):
    out = Path(args.output_dir)
    ckpt_dir = out / 'checkpoints'
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    train_loader, val_loader, test_loader, train_ds, val_ds, test_ds = make_loaders(args.scale, args.batch_size, args.num_workers, args.seed, args.val_percent)
    print('Using device:', DEVICE)
    if torch.cuda.is_available(): print('GPU:', torch.cuda.get_device_name(0))
    print('Valid class IDs:', VALID_CLASS_IDS)
    print('Train:', len(train_ds), 'Val:', len(val_ds), 'Test:', len(test_ds), 'Classes:', NUM_CLASSES)
    print('Batch size:', args.batch_size, 'Accum steps:', args.accum_steps, 'AMP:', USE_AMP)
    model = UNet(n_channels=3, n_classes=NUM_CLASSES, bilinear=False).to(device=DEVICE, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-8)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', patience=5)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    crit = nn.CrossEntropyLoss()
    hist = {'train_loss': [], 'val_dice_no_bg': [], 'val_mdice': [], 'val_miou': [], 'val_fwiou': [], 'val_weighted_score': [], 'lr': []}
    best_weighted_score = -1.0
    start_epoch = 1
    accum_steps = max(1, args.accum_steps)

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f'Resume checkpoint not found: {resume_path}')
        resume_ckpt = torch.load(resume_path, map_location=DEVICE)
        model_state = resume_ckpt.get('model_state_dict', resume_ckpt)
        model_state.pop('valid_class_ids', None)
        model.load_state_dict(model_state)
        if 'optimizer_state_dict' in resume_ckpt:
            opt.load_state_dict(resume_ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in resume_ckpt:
            sch.load_state_dict(resume_ckpt['scheduler_state_dict'])
        if 'scaler_state_dict' in resume_ckpt:
            scaler.load_state_dict(resume_ckpt['scaler_state_dict'])
        if 'history' in resume_ckpt and isinstance(resume_ckpt['history'], dict):
            hist = resume_ckpt['history']
        if 'best_weighted_score' in resume_ckpt:
            best_weighted_score = float(resume_ckpt['best_weighted_score'])
        elif 'best_miou' in resume_ckpt:
            best_weighted_score = float(resume_ckpt['best_miou'])
        if 'epoch' in resume_ckpt:
            start_epoch = int(resume_ckpt['epoch']) + 1
        else:
            name = resume_path.stem
            if name.startswith('checkpoint_epoch'):
                try:
                    start_epoch = int(name.replace('checkpoint_epoch', '')) + 1
                except ValueError:
                    start_epoch = 1
        print(f'Resumed from: {resume_path} | start_epoch={start_epoch} | best_weighted_score={best_weighted_score:.4f}')

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        losses = []
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{args.epochs}', unit='batch')
        opt.zero_grad(set_to_none=True)
        for step, b in enumerate(pbar, 1):
            x = b['image'].to(device=DEVICE, dtype=torch.float32, memory_format=torch.channels_last, non_blocking=True)
            y = b['mask'].to(device=DEVICE, dtype=torch.long, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=USE_AMP):
                logits = model(x)
                ce = crit(logits, y)
                y1 = F.one_hot(y, NUM_CLASSES).permute(0, 3, 1, 2).float()
                loss = ce + dice_loss(F.softmax(logits, dim=1), y1, multiclass=True)
                loss = loss / accum_steps
            scaler.scale(loss).backward()
            do_step = (step % accum_steps == 0) or (step == len(train_loader))
            if do_step:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            losses.append(float(loss.item() * accum_steps))
        val = evaluate(model, val_loader, desc='Validating')
        weighted_score = weighted_model_score(val)
        sch.step(weighted_score)
        hist['train_loss'].append(float(np.mean(losses)))
        hist['val_dice_no_bg'].append(val['val_dice_no_bg'])
        hist['val_mdice'].append(val['mean_dice'])
        hist['val_miou'].append(val['mean_iou'])
        hist['val_fwiou'].append(val['fwiou'])
        hist['val_weighted_score'].append(weighted_score)
        hist['lr'].append(float(opt.param_groups[0]['lr']))
        state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': opt.state_dict(),
            'scheduler_state_dict': sch.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'history': hist,
            'best_weighted_score': best_weighted_score,
            'valid_class_ids': VALID_CLASS_IDS,
        }
        if epoch == 1 or epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            torch.save(state, ckpt_dir / f'checkpoint_epoch{epoch}.pth')
        if weighted_score > best_weighted_score:
            best_weighted_score = weighted_score
            state['best_weighted_score'] = best_weighted_score
            torch.save(state, ckpt_dir / 'best_model.pth')
        print(f"Epoch {epoch}: train_loss={hist['train_loss'][-1]:.4f} | val_dice_no_bg={val['val_dice_no_bg']:.4f} | val_mDice={val['mean_dice']:.4f} | val_mIoU={val['mean_iou']:.4f} | val_FWIoU={val['fwiou']:.4f} | weighted_score={weighted_score:.4f} | best_weighted={best_weighted_score:.4f}")
    state = torch.load(ckpt_dir / 'best_model.pth', map_location=DEVICE)
    best_state = state.get('model_state_dict', state)
    best_state.pop('valid_class_ids', None)
    model.load_state_dict(best_state)
    report = evaluate(model, test_loader, desc='Testing')
    report['history'] = hist
    report['valid_class_ids'] = VALID_CLASS_IDS
    report['model_path'] = str(ckpt_dir / 'best_model.pth')
    report['scale'] = args.scale
    report['class_names'] = [CMAP[c]['name'] for c in VALID_CLASS_IDS]
    report['leaderboard_metrics_percent'] = {'dice_score': round(report['mean_dice'] * 100, 2), 'miou': round(report['mean_iou'] * 100, 2), 'fwiou': round(report['fwiou'] * 100, 2)}
    (out / 'amtown_evaluation_report.json').write_text(json.dumps(report, indent=2))
    submission = {'group_name': 'REPLACE_WITH_TEAM_NAME', 'project_private_repo_url': 'https://github.com/REPLACE/REPO.git', 'metrics': report['leaderboard_metrics_percent']}
    (out / 'submission_template_filled.json').write_text(json.dumps(submission, indent=2))
    fig = plt.figure(figsize=(16, 4))
    ax1 = fig.add_subplot(1, 4, 1); ax1.plot(hist['train_loss']); ax1.set_title('Train Loss')
    ax2 = fig.add_subplot(1, 4, 2); ax2.plot(hist['val_dice_no_bg']); ax2.set_title('Val Dice (No BG)')
    ax3 = fig.add_subplot(1, 4, 3); ax3.plot(hist['val_miou']); ax3.set_title('Val mIoU')
    ax4 = fig.add_subplot(1, 4, 4); ax4.plot(hist['val_weighted_score']); ax4.set_title('Val Weighted Score')
    fig.tight_layout(); fig.savefig(out / 'training_curves.png', dpi=150); plt.close(fig)
    qdir = out / 'qualitative'; qdir.mkdir(parents=True, exist_ok=True)
    for rank, idx in enumerate(random.sample(range(len(test_ds)), k=min(3, len(test_ds))), 1):
        s = test_ds[idx]
        x = s['image'].unsqueeze(0).to(device=DEVICE, dtype=torch.float32, memory_format=torch.channels_last, non_blocking=True)
        pred = model(x).argmax(1)[0].cpu().numpy().astype(np.uint8)
        gt = s['mask'].numpy().astype(np.uint8)
        fig, ax = plt.subplots(1, 3, figsize=(18, 6))
        ax[0].imshow((s['image'].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)); ax[0].set_title(s['stem']); ax[0].axis('off')
        ax[1].imshow(colorize(gt)); ax[1].set_title('GT'); ax[1].axis('off')
        ax[2].imshow(colorize(pred)); ax[2].set_title('Pred'); ax[2].axis('off')
        fig.tight_layout(); fig.savefig(qdir / f'prediction_{rank}_{s["stem"]}.png', dpi=150); plt.close(fig)
    print('Test Dice%:', report['leaderboard_metrics_percent']['dice_score'])
    print('Test mIoU%:', report['leaderboard_metrics_percent']['miou'])
    print('Test FWIoU%:', report['leaderboard_metrics_percent']['fwiou'])

def eval_only(args):
    if not args.resume:
        raise ValueError('--mode eval requires --resume <ckpt>')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    _, _, test_loader, _, _, test_ds = make_loaders(args.scale, args.batch_size, args.num_workers, args.seed, args.val_percent)
    print('Using device:', DEVICE)
    if torch.cuda.is_available(): print('GPU:', torch.cuda.get_device_name(0))
    print('Valid class IDs:', VALID_CLASS_IDS)
    print('Test:', len(test_ds), 'Classes:', NUM_CLASSES)
    model = UNet(n_channels=3, n_classes=NUM_CLASSES, bilinear=False).to(device=DEVICE, memory_format=torch.channels_last)
    resume_path = Path(args.resume)
    if not resume_path.exists():
        raise FileNotFoundError(f'Resume checkpoint not found: {resume_path}')
    state = torch.load(resume_path, map_location=DEVICE)
    model_state = state.get('model_state_dict', state)
    model_state.pop('valid_class_ids', None)
    model.load_state_dict(model_state)
    report = evaluate(model, test_loader, desc='Testing')
    report['valid_class_ids'] = VALID_CLASS_IDS
    report['model_path'] = str(resume_path)
    report['scale'] = args.scale
    report['class_names'] = [CMAP[c]['name'] for c in VALID_CLASS_IDS]
    report['leaderboard_metrics_percent'] = {'dice_score': round(report['mean_dice'] * 100, 2), 'miou': round(report['mean_iou'] * 100, 2), 'fwiou': round(report['fwiou'] * 100, 2)}
    (out / 'amtown_evaluation_report.json').write_text(json.dumps(report, indent=2))
    print('Eval checkpoint:', resume_path)
    print('Test Dice%:', report['leaderboard_metrics_percent']['dice_score'])
    print('Test mIoU%:', report['leaderboard_metrics_percent']['miou'])
    print('Test FWIoU%:', report['leaderboard_metrics_percent']['fwiou'])

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['train', 'benchmark', 'eval'], default='train')
    p.add_argument('--output-dir', default='/home/daism/unet_minimal/amtown_outputs_65ep')
    p.add_argument('--epochs', type=int, default=65)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--scale', type=float, default=0.25)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--val-percent', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--checkpoint-every', type=int, default=5)
    p.add_argument('--accum-steps', type=int, default=1)
    p.add_argument('--benchmark-steps', type=int, default=80)
    p.add_argument('--resume', type=str, default=None)
    return p.parse_args()

if __name__ == '__main__':
    args = parse_args()
    print('device', DEVICE, 'gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
    print('valid_class_ids', VALID_CLASS_IDS)
    if args.mode == 'benchmark':
        benchmark(args)
    elif args.mode == 'eval':
        eval_only(args)
    else:
        train_full(args)
