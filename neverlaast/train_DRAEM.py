import os
import sys

# Original DRAEM files live one level up
# Appended last
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import random
import tempfile
from collections import Counter

import imgaug.random as imgaug_random
import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from data_loader import MVTecDRAEMTrainDataset
from loss import SSIM, FocalLoss
from model_unet import DiscriminativeSubNetwork, ReconstructiveSubNetwork

CLASSES = ["toothbrush", "metal_nut", "grid"]


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    imgaug_random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    imgaug_random.seed(worker_seed)
    dataset = torch.utils.data.get_worker_info().dataset
    for augmenter in (*dataset.augmenters, dataset.rot):
        augmenter.seed_()


def weights_init(m):
    if isinstance(m, torch.nn.Conv2d) and m.weight.requires_grad:  # skip frozen ResNet
        torch.nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, torch.nn.BatchNorm2d) and m.weight.requires_grad:
        torch.nn.init.normal_(m.weight, 1.0, 0.02)
        torch.nn.init.zeros_(m.bias)


def atomic_torch_save(state, path):
    """Write to a temp file first"""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=os.path.dirname(path) or ".",
            prefix=".draem-",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            torch.save(state, tmp)
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def train_on_device(obj_names, args):
    os.makedirs(args.checkpoint_path, exist_ok=True)
    os.makedirs(args.log_path, exist_ok=True)

    use_resnet, use_pixel_diff = args.resnet, args.pixel_diff
    prefix = (
        "DRAEM_resnet18"
        if use_resnet
        else "DRAEM_pixel_diff"
        if use_pixel_diff
        else "DRAEM_baseline"
    )
    seed_tag = "" if args.seed is None else f"_seed{args.seed}"

    for obj_name in obj_names:
        run_name = f"{prefix}_{args.lr}_{args.epochs}_bs{args.bs}{seed_tag}_{obj_name}_"
        checkpoint_stem = os.path.join(args.checkpoint_path, run_name)
        latest_path = checkpoint_stem + "last.pt"

        checkpoint = None
        if args.auto_resume and os.path.exists(latest_path):
            checkpoint = torch.load(latest_path, map_location="cpu", weights_only=True)
            if checkpoint["completed_epochs"] >= args.epochs and os.path.exists(
                checkpoint_stem + "_seg.pckl"
            ):
                print(f"=== Skipping {obj_name}: already trained ===")
                continue
        elif args.continue_from:
            source = os.path.join(
                args.checkpoint_path,
                f"{prefix}_{args.lr}_{args.continue_from}_bs{args.bs}{seed_tag}_{obj_name}_last.pt",
            )
            checkpoint = torch.load(source, map_location="cpu", weights_only=True)

        if args.seed is not None:
            seed_run(args.seed)
            data_rng = torch.Generator().manual_seed(args.seed)
        else:
            data_rng = None

        visualizer = None
        if args.visualize:
            from tensorboard_visualizer import TensorboardVisualizer

            visualizer = TensorboardVisualizer(
                log_dir=os.path.join(args.log_path, run_name)
            )

        model = ReconstructiveSubNetwork(in_channels=3, out_channels=3).cuda()
        if args.seed is not None:
            model.apply(
                weights_init
            )  # Ir first, before the U-Net consumes any random numbers
        model_seg = DiscriminativeSubNetwork(
            in_channels=6,
            out_channels=2,
            use_resnet=use_resnet,
            resnet_pretrained=checkpoint is None,
            use_pixel_diff=use_pixel_diff,
        ).cuda()
        if args.seed is None:
            model.apply(weights_init)
        model_seg.apply(weights_init)

        optimizer = torch.optim.Adam(
            [
                {"params": model.parameters(), "lr": args.lr},
                {
                    "params": [p for p in model_seg.parameters() if p.requires_grad],
                    "lr": args.lr,
                },
            ]
        )
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[int(args.epochs * 0.8), int(args.epochs * 0.9)],
            gamma=0.2,
        )

        start_epoch, n_iter = 0, 0
        if checkpoint is not None:
            model.load_state_dict(checkpoint["model"])
            model_seg.load_state_dict(checkpoint["model_seg"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler_state = dict(checkpoint["scheduler"])
            scheduler_state["milestones"] = Counter(
                scheduler_state["milestones"]
            )  # stored as dict
            scheduler.load_state_dict(scheduler_state)
            start_epoch, n_iter = checkpoint["completed_epochs"], checkpoint["n_iter"]
            if data_rng is not None:
                data_rng.set_state(checkpoint["data_rng_state"])
                torch.set_rng_state(checkpoint["torch_rng_state"])
                if (
                    checkpoint["cuda_rng_state"] is not None
                    and torch.cuda.is_available()
                ):
                    torch.cuda.set_rng_state(checkpoint["cuda_rng_state"])
            print(
                f"Resuming {obj_name} from epoch {start_epoch}, LR {optimizer.param_groups[0]['lr']:g}"
            )
            del checkpoint

        model.train()
        model_seg.train()

        loss_l2 = torch.nn.modules.loss.MSELoss()
        loss_ssim = SSIM()
        loss_focal = FocalLoss()

        dataset = MVTecDRAEMTrainDataset(
            os.path.join(args.data_path, obj_name, "train", "good"),
            args.anomaly_source_path,
            resize_shape=[256, 256],
        )
        dataloader = DataLoader(
            dataset,
            batch_size=args.bs,
            shuffle=True,
            num_workers=12,
            pin_memory=True,
            persistent_workers=args.seed
            is None,  # fresh workers per epoch keep resume exact
            generator=data_rng,
            worker_init_fn=seed_worker if data_rng is not None else None,
        )

        for epoch in range(start_epoch, args.epochs):
            progress_bar = tqdm(
                dataloader,
                desc=f"{obj_name} | Epoch {epoch + 1}/{args.epochs}",
                unit="batch",
                dynamic_ncols=True,
            )
            for sample_batched in progress_bar:
                gray_batch = sample_batched["image"].cuda(non_blocking=True)
                aug_gray_batch = sample_batched["augmented_image"].cuda(
                    non_blocking=True
                )
                anomaly_mask = sample_batched["anomaly_mask"].cuda(non_blocking=True)

                gray_rec = model(aug_gray_batch)
                joined_in = torch.cat((gray_rec, aug_gray_batch), dim=1)  # Ir, Ia

                out_mask = model_seg(joined_in)
                out_mask_sm = torch.softmax(out_mask, dim=1)

                l2_loss = loss_l2(gray_rec, gray_batch)
                ssim_loss = loss_ssim(gray_rec, gray_batch)
                segment_loss = loss_focal(out_mask_sm, anomaly_mask)
                loss = l2_loss + ssim_loss + segment_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                progress_bar.set_postfix(
                    loss=f"{loss.item():.4f}",
                    l2=f"{l2_loss.item():.4f}",
                    ssim=f"{ssim_loss.item():.4f}",
                    focal=f"{segment_loss.item():.4f}",
                    refresh=False,
                )

                if visualizer is not None and n_iter % 200 == 0:
                    visualizer.plot_loss(l2_loss, n_iter, loss_name="l2_loss")
                    visualizer.plot_loss(ssim_loss, n_iter, loss_name="ssim_loss")
                    visualizer.plot_loss(segment_loss, n_iter, loss_name="segment_loss")
                if visualizer is not None and n_iter % 400 == 0:
                    visualizer.visualize_image_batch(
                        aug_gray_batch, n_iter, image_name="batch_augmented"
                    )
                    visualizer.visualize_image_batch(
                        gray_batch, n_iter, image_name="batch_recon_target"
                    )
                    visualizer.visualize_image_batch(
                        gray_rec, n_iter, image_name="batch_recon_out"
                    )
                    visualizer.visualize_image_batch(
                        anomaly_mask, n_iter, image_name="mask_target"
                    )
                    visualizer.visualize_image_batch(
                        out_mask_sm[:, 1:, :, :], n_iter, image_name="mask_out"
                    )
                n_iter += 1

            scheduler.step()
            scheduler_state = scheduler.state_dict()
            scheduler_state["milestones"] = dict(
                scheduler_state["milestones"]
            )  # Counter is rejected by weights_only
            atomic_torch_save(
                {
                    "completed_epochs": epoch + 1,
                    "n_iter": n_iter,
                    "model": model.state_dict(),
                    "model_seg": model_seg.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler_state,
                    "data_rng_state": data_rng.get_state()
                    if data_rng is not None
                    else None,
                    "torch_rng_state": torch.get_rng_state()
                    if data_rng is not None
                    else None,
                    "cuda_rng_state": torch.cuda.get_rng_state()
                    if data_rng is not None and torch.cuda.is_available()
                    else None,
                },
                latest_path,
            )

        # Same file names as the authors, so test_DRAEM.py reads them unchanged.
        atomic_torch_save(model.state_dict(), checkpoint_stem + ".pckl")
        atomic_torch_save(model_seg.state_dict(), checkpoint_stem + "_seg.pckl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--obj_id",
        type=int,
        required=True,
        help="-1 = all classes, otherwise index in CLASSES",
    )
    parser.add_argument("--bs", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--anomaly_source_path", required=True)
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--log_path", required=True)
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Write losses and images to TensorBoard",
    )
    parser.add_argument(
        "--seed", type=int, help="Fix randomness (model and DataLoader)"
    )
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help="Skip finished classes, continue interrupted ones from *_last.pt",
    )
    parser.add_argument(
        "--continue-from",
        type=int,
        metavar="EPOCHS",
        help="Keep training a finished run (e.g. 700) up to --epochs (e.g. 800)",
    )
    hints = parser.add_mutually_exclusive_group()  # no flag = the authors' baseline
    hints.add_argument(
        "--resnet", action="store_true", help="Add frozen ResNet-18 feature hints"
    )
    hints.add_argument(
        "--pixel-diff", action="store_true", help="Add pixel-difference hints"
    )
    args = parser.parse_args()

    picked = CLASSES if args.obj_id == -1 else [CLASSES[args.obj_id]]
    with torch.cuda.device(args.gpu_id):
        train_on_device(picked, args)
