import csv
import random
import time

import numpy as np
import torch
from tqdm import tqdm

from data_loader import MVTecDRAEMTrainDataset
from torch.utils.data import DataLoader
from torch import optim
from model_unet import ReconstructiveSubNetwork, DiscriminativeSubNetwork
from petrov.loss import FocalLoss
import os

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']

def save_training_checkpoint(path, epoch, model, model_seg, optimizer, scheduler):
    checkpoint = {
        "epoch": epoch,
        "model": model.state_dict(),
        "model_seg": model_seg.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all()
    }

    temp_path = path + ".tmp"
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, path)

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        m.weight.data.normal_(0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)

def train_on_device(obj_names, args):
    print(obj_names)

    if not os.path.exists(args.checkpoint_path):
        os.makedirs(args.checkpoint_path)

    if not os.path.exists(args.log_path):
        os.makedirs(args.log_path)

    for obj_name in obj_names:
        print(obj_name)
        run_name = 'DRAEM_test_'+str(args.lr)+'_'+str(args.epochs)+'_bs'+str(args.bs)+"_"+obj_name+'_'
        resume_path = os.path.join(args.checkpoint_path, run_name + "_resume.pth")

        model = ReconstructiveSubNetwork(in_channels=3, out_channels=3)
        model.cuda()
        model.apply(weights_init)

        model_seg = DiscriminativeSubNetwork(in_channels=6, out_channels=2)
        model_seg.cuda()
        model_seg.apply(weights_init)

        optimizer = torch.optim.Adam([
                                      {"params": model.parameters(), "lr": args.lr},
                                      {"params": model_seg.parameters(), "lr": args.lr}])

        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[400, 600],
            gamma=0.1
        )

        loss_l2 = torch.nn.modules.loss.MSELoss()
        loss_focal = FocalLoss()

        dataset = MVTecDRAEMTrainDataset(
            args.data_path + obj_name + "/train/good/",
            args.anomaly_source_path,
            resize_shape=[256, 256]
        )

        dataloader = DataLoader(
            dataset,
            batch_size=args.bs,
            shuffle=True,
            num_workers=0
        )

        metrics_path = os.path.join(args.log_path, run_name + "metrics.csv")
        metric_columns = [
            "epoch", "learning_rate", "total_loss", "l2_loss",
            "focal_loss", "p_on", "p_off",
            "target_area", "pred_area", "train_iou",
            "empty_mask_fraction", "epoch_seconds"
        ]
        with open(metrics_path, "w", newline="") as metrics_file:
            csv.writer(metrics_file).writerow(metric_columns)

        start_epoch = 0
        resume_found = args.resume and os.path.isfile(resume_path)

        if resume_found:
            try:
                checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
            except TypeError:
                checkpoint = torch.load(resume_path, map_location="cpu")

            model.load_state_dict(checkpoint["model"])
            model_seg.load_state_dict(checkpoint["model_seg"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])

            start_epoch = checkpoint["epoch"]

            random.setstate(checkpoint["python_rng_state"])
            np.random.set_state(checkpoint["numpy_rng_state"])
            torch.set_rng_state(checkpoint["torch_rng_state"])
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])

            print(f"\nПродолжаем обучение с эпохи {start_epoch + 1}")

        else:
            if args.resume:
                print("\nЧекпоинт не найден. Начинаем обучение с нуля.")

            with open(metrics_path, "w", newline="") as metrics_file:
                csv.writer(metrics_file).writerow(metric_columns)

            save_training_checkpoint(
                resume_path, 0, model, model_seg, optimizer, scheduler
            )

        pbar = tqdm(range(start_epoch, args.epochs), desc="Training")
        for epoch in pbar:

            epoch_lr = get_lr(optimizer)
            epoch_losses = {"l2": 0.0, "focal": 0.0}
            epoch_samples = 0
            p_on_sum = 0.0
            p_on_count = 0
            p_off_sum = 0.0
            p_off_count = 0
            target_positive = 0
            predicted_positive = 0
            intersection_total = 0
            union_total = 0
            total_pixels = 0
            empty_mask_count = 0

            time_epoch_start = time.time()
            for sample_batched in dataloader:
                gray_batch = sample_batched["image"].cuda()
                aug_gray_batch = sample_batched["augmented_image"].cuda()
                anomaly_mask = sample_batched["anomaly_mask"].cuda()

                gray_rec = model(aug_gray_batch)
                joined_in = torch.cat((gray_rec, aug_gray_batch), dim=1)

                out_mask = model_seg(joined_in)
                out_mask_sm = torch.softmax(out_mask, dim=1)

                with torch.no_grad():
                    p = out_mask_sm[:, 1:2]
                    y = anomaly_mask
                    positive = y > 0.5
                    negative = ~positive
                    pred = p >= 0.5

                    p_on_sum += p[positive].sum().item()
                    p_on_count += positive.sum().item()
                    p_off_sum += p[negative].sum().item()
                    p_off_count += negative.sum().item()

                    target_positive += positive.sum().item()
                    predicted_positive += pred.sum().item()
                    intersection_total += (pred & positive).sum().item()
                    union_total += (pred | positive).sum().item()
                    total_pixels += y.numel()

                    valid = y.flatten(1).sum(dim=1) > 0
                    empty_mask_count += (~valid).sum().item()

                l2_loss = loss_l2(gray_rec,gray_batch)
                focal_loss = loss_focal(out_mask_sm, anomaly_mask)
                loss = l2_loss + focal_loss

                batch_size = gray_batch.size(0)
                epoch_samples += batch_size
                epoch_losses["l2"] += l2_loss.item() * batch_size
                epoch_losses["focal"] += focal_loss.item() * batch_size

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            scheduler.step()
            if (epoch + 1) % args.save_every == 0:
                save_training_checkpoint(resume_path, epoch + 1, model, model_seg, optimizer, scheduler)

            epoch_seconds = time.time() - time_epoch_start
            loss_means = {
                key: value / max(epoch_samples, 1)
                for key, value in epoch_losses.items()
            }
            total_mean = loss_means["l2"] + loss_means["focal"]
            p_on = p_on_sum / p_on_count if p_on_count else ""
            p_off = p_off_sum / p_off_count if p_off_count else ""
            target_area = target_positive / total_pixels if total_pixels else ""
            pred_area = predicted_positive / total_pixels if total_pixels else ""
            train_iou = intersection_total / union_total if union_total else ""
            empty_mask_fraction = empty_mask_count / epoch_samples if epoch_samples else ""

            with open(metrics_path, "a", newline="") as metrics_file:
                csv.writer(metrics_file).writerow([
                    epoch + 1, epoch_lr, total_mean, loss_means["l2"],
                    loss_means["focal"], p_on, p_off, target_area, pred_area,
                    train_iou, empty_mask_fraction, epoch_seconds
                ])

            pbar.set_postfix({
                "epoch": f"{epoch + 1}/{args.epochs}",
                "loss": f"{total_mean:.4f}",
                "IoU": f"{train_iou:.4f}" if train_iou != "" else "N/A",
                "time": f"{epoch_seconds:.2f}s"
            })

            if (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs:
                torch.save(model.state_dict(), os.path.join(args.checkpoint_path, run_name+".pckl"))
                torch.save(model_seg.state_dict(), os.path.join(args.checkpoint_path, run_name+"_seg.pckl"))


if __name__=="__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--bs', action='store', type=int, default=8)
    parser.add_argument('--lr', action='store', type=float, default=0.0001)
    parser.add_argument('--epochs', action='store', type=int, default=700)
    parser.add_argument('--gpu_id', action='store', type=int, default=0)
    parser.add_argument('--data_path', action='store', type=str, default="./datasets/mvtec/")
    parser.add_argument('--anomaly_source_path', action='store', type=str, default="./datasets/dtd/images/")
    parser.add_argument('--checkpoint_path', action='store', type=str, default="./checkpoints/only_l2/")
    parser.add_argument('--log_path', action='store', type=str, default="./logs/only_l2/")
    parser.add_argument('--save_every', type=int, default=10)
    parser.add_argument('--resume', action='store_true', default=True)
    args = parser.parse_args()

    # ИСПОЛЬЗУЕМ:
    # TOOTBRUSH - ID=9
    # METAL NUT - ID=10
    # GRID      - ID=13
    obj_list = [
        #'toothbrush',
        'metal_nut',
        #'grid'
    ]

    try:
        with torch.cuda.device(args.gpu_id):
            train_on_device(obj_list, args)
    except KeyboardInterrupt:
        print("Обучение прервано. Последняя завершённая эпоха сохранена.")

