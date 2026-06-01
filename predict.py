import time
from torchvision import transforms
import numpy as np
from PIL import Image
import os
from torch import nn
import torch.utils.data
import transforms as T
from datasets1 import DriveDataset, Chasedb1Datasets, STAREDataset, HRFDataset
from model.FRD_Net import FRD_Net
from train_utils.train_and_eval import evaluate
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from train_utils.pad import InputPadder
from train_utils.disturtd_utils import ConfusionMatrix


def time_synchronized():
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    return time.time()


# class SegmentationPresetEval:
#     def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
#         self.transforms = T.Compose([
#             T.ToTensor(),
#             T.Normalize(mean=mean, std=std),
#         ])
#
#     def __call__(self, img, target):
#         return self.transforms(img, target)

class SegmentationPresetEval:
    def __init__(self, crop_size, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        self.transforms = T.Compose([
            T.RandomCrop(crop_size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])

    def __call__(self, img, target):
        return self.transforms(img, target)

def main():
    classes = 1  # exclude background
    weights_path = "/home/ydm/FRD-Net-pytorch-master/test_data/hrf-4/best_model.pth"
    # img_path = "DRIVE/test/images/05_test.tif"
    # roi_mask_path = "DRIVE/test/1st_manual/05_test_mask.gif"

    img_path = "/home/ydm/FRD-Net-pytorch-master/test_data/hrf-yuantu/05_h.jpg"
    roi_mask_path = "/home/ydm/FRD-Net-pytorch-master/test_data/hrf-yuantu/05_h.tif"

    # img_path = "/home/ydm/FRD-Net-pytorch-master/test_data/hrf-4/15_g_part_1752_0.jpg"
    # roi_mask_path = "/home/ydm/FRD-Net-pytorch-master/test_data/hrf-4/15_g_part_1752_0.tif"

    assert os.path.exists(weights_path), f"weights {weights_path} not found."
    assert os.path.exists(img_path), f"image {img_path} not found."
    assert os.path.exists(roi_mask_path), f"image {roi_mask_path} not found."

    num_classes = 1
    # mean1 = (0.215, 0.215, 0.215)
    # std1 = (0.151, 0.151, 0.151)

    # stare
    # mean = (0.795, 0.425, 0.109)
    # std = (0.172, 0.113, 0.064)
    # mean1 = (0.802, 0.45, 0.132)
    # std1 = (0.163, 0.108, 0.046)

    # # chase
    # mean = (0.442, 0.160,  0.028)
    # std = (0.334, 0.138, 0.035)
    # mean1 = (0.480, 0.172, 0.028)
    # std1 = (0.355, 0.146, 0.035)

    # fives
    # mean = (0.33796545, 0.15286063, 0.06382662)
    # std = (0.21406654, 0.10442075, 0.04361498)
    # mean1 = (0.32846952, 0.15863456, 0.07484341)
    # std1 = (0.21214407, 0.10909516, 0.05035124)

    # HRF
    mean = (0.61996539, 0.20109327, 0.10341617)
    std = (0.28709344, 0.10418927, 0.05509825)
    mean1 = (0.62482916, 0.19810763, 0.09957503)
    std1 = (0.28934686, 0.10407326, 0.05421991)

    # get devices
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))
    # create model
    model = FRD_Net(in_channels=3, num_classes=classes, base_c=32)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model, device_ids=[1])

    # load weights
    model.load_state_dict(torch.load(weights_path, map_location='cpu')['model'])
    # model.load_state_dict(torch.load(weights_path)['model'])
    model.to(device)
    # val_dataset = DriveDataset('DRIVE',
    #                                train=False,
    #                                transforms=SegmentationPresetEval(mean1, std1))

    # val_dataset = STAREDataset('STARE', train=False,
    #                            transforms=SegmentationPresetEval(mean1, std1))

    # val_dataset = Chasedb1Datasets('CHASE_DB1',  train=False,
    #                            transforms=SegmentationPresetEval(mean1, std1))

    val_dataset = HRFDataset('HRF',  train=False,
                               transforms=SegmentationPresetEval(512,mean1, std1))


    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=1,
                                             num_workers=1,
                                             pin_memory=True,)
                                             #collate_fn=val_dataset.collate_fn)
    acc, se, sp, F1, mIou, pr, AUC_ROC = evaluate(model, val_loader, device=device, num_classes=num_classes)
    print(f"AUC: {AUC_ROC:.6f}")
    print(f"acc: {acc:.6f}")
    print(f"se: {se:.6f}")
    print(f"sp: {sp:.6f}")
    print(f"mIou: {mIou:.6f}")
    print(f"F1: {F1:.6f}")

    roi_img = Image.open(roi_mask_path).convert('RGB')
    # roi_img = np.array(roi_img)

    # load image
    original_img = Image.open(img_path).convert('RGB')

    # self.transforms = T.Compose([
    #     T.RandomCrop(crop_size),
    #     T.ToTensor(),
    #     T.Normalize(mean=mean, std=std),
    # ])

    data_transform = transforms.Compose([
                                         transforms.ToTensor(),
                                         transforms.Normalize(mean=mean1, std=std1)])
    img = data_transform(original_img)
    roi_img = data_transform(roi_img)
    img = torch.unsqueeze(img, dim=0)
    roi_img = torch.unsqueeze(roi_img, dim=0)
    padder = InputPadder(img.shape)
    img, roi_img = padder.pad(img, roi_img)
    model.eval()
    with torch.no_grad():
        # init model
        img_height, img_width = img.shape[-2:]
        init_img = torch.zeros((1, 3, img_height, img_width), device=device)
        model(init_img)

        t_start = time_synchronized()
        output = model(img.to(device))
        t_end = time_synchronized()
        print("inference time: {}".format(t_end - t_start))

        output[output >= 0.5] = 1
        output[output < 0.5] = 0
        # prediction = output.argmax(1).squeeze(0)
        prediction = output.squeeze(0).squeeze(0)
        prediction = prediction.to("cpu").numpy().astype(np.uint8)
        # prediction = output.to("cpu").numpy().astype(np.uint8)
        prediction[prediction == 1] = 255
        # prediction[roi_img == 0] = 0
        mask = Image.fromarray(prediction)
        mask.save("test_result.png")

def evaluate(model, data_loader, device, num_classes):
    model.eval()
    confmat = ConfusionMatrix(num_classes + 1)
    data_loader = tqdm(data_loader)
    mask = None
    predict = None
    with torch.no_grad():
        for image, target in data_loader:
            image, target = image.to(device), target.to(device) # 传入cuda
            padder = InputPadder(image.shape)
            image, target = padder.pad(image, target)
            image, target = image.to(device), target.to(device)
            # (B,1,H,W)
            output = model(image)
            truth = output.clone()
            output[output >= 0.5] = 1
            output[output < 0.5] = 0

            confmat.update(target.flatten(), output.long().flatten())
            # dice.update(output, target)
            mask = target.flatten() if mask is None else torch.cat((mask, target.flatten()))
            predict = truth.flatten() if predict is None else torch.cat((predict, truth.flatten()))

    mask = mask.cpu().numpy()
    predict = predict.cpu().numpy()
    assert mask.shape == predict.shape, f"维度不对"
    AUC_ROC = roc_auc_score(mask, predict)

    return confmat.compute()[0], confmat.compute()[1], confmat.compute()[2], confmat.compute()[3], confmat.compute()[
        4], confmat.compute()[5], AUC_ROC

# def evaluate(model, data_loader, device, num_classes):
#     model.eval()
#     num_classes_plus_1 = num_classes + 1
#     confusion_matrix = torch.zeros((num_classes_plus_1, num_classes_plus_1), dtype=torch.int64, device=device)
#     data_loader = tqdm(data_loader)
#     mask_list = []
#     predict_list = []
#
#     with torch.no_grad():
#         for image, target in data_loader:
#             image, target = image.to(device), target.to(device)
#             padder = InputPadder(image.shape)
#             image, target = padder.pad(image, target)
#             image, target = image.to(device), target.to(device)
#             output = model(image)
#             truth = output.clone()
#
#             # 二值化输出
#             output_bin = torch.zeros_like(output)
#             output_bin[output >= 0.5] = 1
#             output_bin[output < 0.5] = 0
#
#             output_flat = output_bin.long().flatten()
#             target_flat = target.flatten()
#
#             # 更新混淆矩阵
#             indices = target_flat * num_classes_plus_1 + output_flat
#             cm_flat = torch.bincount(indices, minlength=num_classes_plus_1 * num_classes_plus_1)
#             batch_cm = cm_flat.view(num_classes_plus_1, num_classes_plus_1)
#             confusion_matrix += batch_cm
#
#             # 收集预测概率和真实标签
#             mask_list.append(target_flat.cpu())
#             predict_list.append(truth.flatten().cpu())
#
#     # 计算指标
#     confusion_matrix = confusion_matrix.cpu().numpy()
#     total = np.sum(confusion_matrix)
#     accuracy = (confusion_matrix[0,0] + confusion_matrix[1,1]) / total if total > 0 else 0
#     # accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
#
#     tp = confusion_matrix[1, 1]
#     fp = confusion_matrix[:, 1].sum() - tp
#     fn = confusion_matrix[1, :].sum() - tp
#     tn = confusion_matrix[0, 0]
#
#     recall = tp / (tp + fn) if (tp + fn) > 0 else 0
#     # sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
#     precision = tp / (tp + fp) if (tp + fp) > 0 else 0
#     specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
#     # specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
#
#     iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
#     # miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0
#
#     # f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     f1 = float(2 * tp) / float(2 * tp + fp + fn) if float(2 * tp + fp + fn) != 0 else 0
#
#
#
#
#
#     # 计算AUC-ROC
#     mask = torch.cat(mask_list).numpy()
#     predict = torch.cat(predict_list).numpy()
#
#     if len(np.unique(mask)) <= 1:
#         AUC_ROC = 0.5
#     else:
#         order = np.argsort(predict)[::-1]
#         sorted_labels = mask[order]
#         sorted_scores = predict[order]
#
#         P = np.sum(sorted_labels == 1)
#         N = np.sum(sorted_labels == 0)
#
#         if P == 0 or N == 0:
#             AUC_ROC = 0.5
#         else:
#             TP, FP, prev_tpr, prev_fpr, auc = 0, 0, 0.0, 0.0, 0.0
#             for label in sorted_labels:
#                 if label == 1:
#                     TP += 1
#                 else:
#                     FP += 1
#
#                 current_tpr = TP / P
#                 current_fpr = FP / N
#
#                 auc += (current_fpr - prev_fpr) * (prev_tpr + current_tpr) / 2.0
#                 prev_tpr, prev_fpr = current_tpr, current_fpr
#
#             AUC_ROC = auc
#
#     return accuracy, recall, precision, specificity, f1, iou, AUC_ROC

if __name__ == '__main__':
    main()
