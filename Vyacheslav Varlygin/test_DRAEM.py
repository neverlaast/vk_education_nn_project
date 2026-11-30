import os
import sys

# Original DRAEM files live one level up
# Appended last
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from data_loader import MVTecDRAEMTestDataset
from model_unet import DiscriminativeSubNetwork, ReconstructiveSubNetwork


def append_results_csv(model_name, category, img_auc, img_ap, pixel_auc, pixel_ap):
    os.makedirs("./outputs/", exist_ok=True)
    path = "./outputs/results.csv"
    new_file = not os.path.exists(path)
    with open(path, "a") as file:
        if new_file:
            file.write("model,category,image_auroc,image_ap,pixel_auroc,pixel_ap\n")
        file.write(
            f"{model_name},{category},{img_auc:.4f},{img_ap:.4f},{pixel_auc:.4f},{pixel_ap:.4f}\n"
        )


def load_models(checkpoint_path, base_model_name, obj_name):
    run_name = f"{base_model_name}_{obj_name}_"
    checkpoint_dir = Path(checkpoint_path)
    reconstruct_path = checkpoint_dir / (run_name + ".pckl")
    segment_path = checkpoint_dir / (run_name + "_seg.pckl")
    latest_path = checkpoint_dir / (run_name + "last.pt")

    if reconstruct_path.is_file() and segment_path.is_file():
        reconstruct_state = torch.load(
            reconstruct_path, map_location="cpu", weights_only=True
        )
        segment_state = torch.load(segment_path, map_location="cpu", weights_only=True)
    else:
        full = torch.load(latest_path, map_location="cpu", weights_only=True)
        reconstruct_state = full["model"]
        segment_state = full["model_seg"]

    model = ReconstructiveSubNetwork(in_channels=3, out_channels=3)
    model.load_state_dict(reconstruct_state)

    use_resnet = any(key.startswith("resnet_hints.") for key in segment_state)
    use_pixel_diff = any(key.startswith("pixel_diff_hints.") for key in segment_state)
    model_seg = DiscriminativeSubNetwork(
        in_channels=6,
        out_channels=2,
        use_resnet=use_resnet,
        resnet_pretrained=False,
        use_pixel_diff=use_pixel_diff,
    )
    model_seg.load_state_dict(segment_state)
    return model.cuda().eval(), model_seg.cuda().eval()


def predict_anomaly(image, models):
    reconstruct, segment = models
    reconstructed = reconstruct(image)
    return torch.softmax(segment(torch.cat((reconstructed, image), dim=1)), dim=1)


def save_anomaly_panel(output_dir, input_path, image, mask, maps):
    path = Path(input_path)
    target_dir = output_dir / path.parent.name
    target_dir.mkdir(parents=True, exist_ok=True)

    image_bgr = np.rint(image.clip(0, 1) * 255).astype(np.uint8)
    mask_bgr = cv2.cvtColor((mask >= 1).astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
    panels = [("Input", image_bgr), ("GT", mask_bgr)]

    for label, file_tag, score in maps:
        colors = cv2.applyColorMap(
            np.rint(score.clip(0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO
        )
        panels.append((label, colors))
        np.save(target_dir / f"{path.stem}_{file_tag}.npy", score)

    def titled(label, pixels):
        result = cv2.copyMakeBorder(
            pixels, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(26, 26, 26)
        )
        cv2.putText(
            result,
            label,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.51,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return result

    panel = np.hstack([titled(label, pixels) for label, pixels in panels])
    legend = np.full((33, panel.shape[1], 3), 26, dtype=np.uint8)
    bar = cv2.applyColorMap(
        np.linspace(0, 255, 160, dtype=np.uint8)[None, :], cv2.COLORMAP_TURBO
    )
    legend[10:22, 28:188] = bar
    for label, x in (("0", 12), ("1", 194), ("Anomaly score (shared scale)", 218)):
        cv2.putText(
            legend,
            label,
            (x, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    output_path = target_dir / f"{path.stem}_panel.png"
    cv2.imwrite(str(output_path), np.vstack((panel, legend)))


@torch.no_grad()
def test(obj_names, mvtec_path, checkpoint_path, base_model_name, export_maps=None):
    obj_ap_pixel_list = []
    obj_auroc_pixel_list = []
    obj_ap_image_list = []
    obj_auroc_image_list = []

    for obj_name in obj_names:
        img_dim = 256

        models = load_models(checkpoint_path, base_model_name, obj_name)
        export_dir = (
            Path(export_maps) / base_model_name / obj_name if export_maps else None
        )

        dataset = MVTecDRAEMTestDataset(
            os.path.join(mvtec_path, obj_name, "test"), resize_shape=[img_dim, img_dim]
        )
        dataloader = DataLoader(
            dataset, batch_size=1, shuffle=False, num_workers=4, pin_memory=True
        )

        total_pixel_scores = np.zeros(img_dim * img_dim * len(dataset))
        total_gt_pixel_scores = np.zeros(img_dim * img_dim * len(dataset))
        mask_cnt = 0
        anomaly_score_gt = []
        anomaly_score_prediction = []

        for i_batch, sample_batched in enumerate(dataloader):
            gray_batch = sample_batched["image"].cuda()

            is_normal = sample_batched["has_anomaly"].numpy()[0, 0]
            anomaly_score_gt.append(is_normal)
            true_mask = sample_batched["mask"]
            true_mask_cv = true_mask.numpy()[0, :, :, :].transpose((1, 2, 0))

            out_mask_sm = predict_anomaly(gray_batch, models)
            out_mask_cv = out_mask_sm[0, 1, :, :].cpu().numpy()

            if export_dir is not None:
                save_anomaly_panel(
                    export_dir,
                    dataset.images[i_batch],
                    sample_batched["image"][0].numpy().transpose(1, 2, 0),
                    true_mask_cv[..., 0],
                    [("Anomaly map", "anomaly", out_mask_cv)],
                )

            out_mask_averaged = (
                torch.nn.functional.avg_pool2d(
                    out_mask_sm[:, 1:, :, :], 21, stride=1, padding=21 // 2
                )
                .cpu()
                .numpy()
            )
            image_score = np.max(out_mask_averaged)
            anomaly_score_prediction.append(image_score)

            flat_true_mask = true_mask_cv.flatten()
            flat_out_mask = out_mask_cv.flatten()
            total_pixel_scores[
                mask_cnt * img_dim * img_dim : (mask_cnt + 1) * img_dim * img_dim
            ] = flat_out_mask
            total_gt_pixel_scores[
                mask_cnt * img_dim * img_dim : (mask_cnt + 1) * img_dim * img_dim
            ] = flat_true_mask
            mask_cnt += 1

        anomaly_score_prediction = np.array(anomaly_score_prediction)
        anomaly_score_gt = np.array(anomaly_score_gt)
        auroc = roc_auc_score(anomaly_score_gt, anomaly_score_prediction)
        ap = average_precision_score(anomaly_score_gt, anomaly_score_prediction)

        total_gt_pixel_scores = total_gt_pixel_scores.astype(np.uint8)
        total_gt_pixel_scores = total_gt_pixel_scores[: img_dim * img_dim * mask_cnt]
        total_pixel_scores = total_pixel_scores[: img_dim * img_dim * mask_cnt]
        auroc_pixel = roc_auc_score(total_gt_pixel_scores, total_pixel_scores)
        ap_pixel = average_precision_score(total_gt_pixel_scores, total_pixel_scores)
        obj_ap_pixel_list.append(ap_pixel)
        obj_auroc_pixel_list.append(auroc_pixel)
        obj_auroc_image_list.append(auroc)
        obj_ap_image_list.append(ap)
        append_results_csv(base_model_name, obj_name, auroc, ap, auroc_pixel, ap_pixel)

        print(obj_name)
        print("AUC Image:  " + str(auroc))
        print("AP Image:  " + str(ap))
        print("AUC Pixel:  " + str(auroc_pixel))
        print("AP Pixel:  " + str(ap_pixel))
        if export_dir is not None:
            print(f"Saved {mask_cnt} anomaly panels to {export_dir.resolve()}")
        print("==============================")
        del models

    print(base_model_name)
    print("AUC Image mean:  " + str(np.mean(obj_auroc_image_list)))
    print("AP Image mean:  " + str(np.mean(obj_ap_image_list)))
    print("AUC Pixel mean:  " + str(np.mean(obj_auroc_pixel_list)))
    print("AP Pixel mean:  " + str(np.mean(obj_ap_pixel_list)))

    append_results_csv(
        base_model_name,
        "mean",
        np.mean(obj_auroc_image_list),
        np.mean(obj_ap_image_list),
        np.mean(obj_auroc_pixel_list),
        np.mean(obj_ap_pixel_list),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", action="store", type=int, required=True)
    parser.add_argument("--base_model_name", action="store", type=str, required=True)
    parser.add_argument("--data_path", action="store", type=str, required=True)
    parser.add_argument("--checkpoint_path", action="store", type=str, required=True)
    parser.add_argument(
        "--obj_name", help="Evaluate one MVTec category instead of all 15"
    )
    parser.add_argument(
        "--export-maps",
        metavar="DIR",
        help="Save PNG panels and float NPY anomaly maps",
    )
    args = parser.parse_args()

    default_objects = ["toothbrush", "metal_nut", "grid"]
    obj_list = [args.obj_name] if args.obj_name else default_objects

    with torch.cuda.device(args.gpu_id):
        test(
            obj_list,
            args.data_path,
            args.checkpoint_path,
            args.base_model_name,
            export_maps=args.export_maps,
        )
