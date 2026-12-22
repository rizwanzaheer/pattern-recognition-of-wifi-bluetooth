"""PyTorch architectures, dataset loading, augmentation, training and Grad-CAM."""
from pathlib import Path
import copy
import random
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class SpectrogramDataset(Dataset):
    def __init__(self, data, augment=False, shift=4, transfer=False):
        self.data, self.augment, self.shift, self.transfer = data, augment, shift, transfer

    def __len__(self):
        return len(self.data["classes"])

    def __getitem__(self, i):
        # Quantized images -> floats in [0,1], channel-first.
        x = torch.from_numpy(self.data["images"][i].copy()).float().unsqueeze(0)/255
        if self.augment and self.shift:
            # Small time and frequency shifts; pad with replicated edge values,
            # never wrap a high-frequency signal around to the other edge.
            dy, dx = torch.randint(-self.shift, self.shift+1, (2,)).tolist()
            k = self.shift
            padded = nn.functional.pad(x.unsqueeze(0), (k,k,k,k), mode="replicate")[0]
            x = padded[:, k-dy:k-dy+x.shape[1], k-dx:k-dx+x.shape[2]]
        if self.transfer:
            # ImageNet model expects 3 channels and its own normalization.
            # ResNet accepts 128x128; adaptive pooling handles input sizes.
            x = x.repeat(3, 1, 1)
            mean = x.new_tensor([.485,.456,.406])[:,None,None]
            std = x.new_tensor([.229,.224,.225])[:,None,None]
            x = (x-mean)/std
        return x, torch.from_numpy(self.data["labels"][i].copy()).float()


def loader(data, cfg, train=False, augment=False, transfer=False, seed=0):
    ds = SpectrogramDataset(data, train and augment, cfg["training"]["shift_pixels"], transfer)
    return DataLoader(ds, batch_size=cfg["training"]["batch_size"], shuffle=train,
                      num_workers=cfg["training"]["num_workers"], pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(seed))


class SpectrogramCNN(nn.Module):
    """Four blocks, GAP, 64 dense units, dropout, two independent logits."""
    def __init__(self):
        super().__init__()
        layers = []
        previous = 1
        for channels in [16,32,64,128]:
            layers.extend([nn.Conv2d(previous, channels, 3, padding=1, bias=False),
                           nn.BatchNorm2d(channels), nn.ReLU(), nn.MaxPool2d(2)])
            previous = channels
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                        nn.Linear(128,64), nn.ReLU(), nn.Dropout(.3), nn.Linear(64,2))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(kind, cfg):
    if kind == "cnn":
        return SpectrogramCNN()
    weights = ResNet18_Weights.DEFAULT if cfg["training"]["pretrained"] else None
    # A true transfer-learning run MUST load pretrained weights. No silent fallback.
    model = resnet18(weights=weights)
    if cfg["training"]["freeze_transfer_backbone"] and weights is not None:
        for p in model.parameters():
            p.requires_grad = False
        model.frozen_backbone = True
    else:
        model.frozen_backbone = False
    model.fc = nn.Sequential(nn.Dropout(.3), nn.Linear(model.fc.in_features,2))
    return model


def state_from_flags(y):
    return y[:,0].long() + 2*y[:,1].long()


def epoch(model, dl, device, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if training and getattr(model, "frozen_backbone", False):
        # Keep pretrained BatchNorm running statistics fixed.
        model.eval()
        model.fc.train()
    loss_sum = correct = count = 0
    with torch.set_grad_enabled(training):
        for x,y in dl:
            x,y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits,y)
            if training:
                loss.backward()
                optimizer.step()
            pred = (logits >= 0).long()
            correct += (state_from_flags(pred)==state_from_flags(y)).sum().item()
            count += len(y)
            loss_sum += loss.item()*len(y)
    return loss_sum/count, correct/count


def fit(kind, train_data, val_data, cfg, device, seed, output, augment=True):
    seed_all(seed)
    transfer = kind != "cnn"
    model = build_model(kind, cfg).to(device)
    train_dl = loader(train_data,cfg,True,augment,transfer,seed)
    val_dl = loader(val_data,cfg,False,False,transfer,seed)
    t = cfg["training"]
    lr = t["transfer_learning_rate"] if transfer else t["learning_rate"]
    optimizer = torch.optim.Adam(filter(lambda p:p.requires_grad, model.parameters()), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    history = []
    best_loss, best, bad = float("inf"), None, 0
    start = time.perf_counter()
    for e in range(1, t["epochs"]+1):
        tl,ta = epoch(model,train_dl,device,criterion,optimizer)
        vl,va = epoch(model,val_dl,device,criterion)
        history.append(dict(epoch=e,train_loss=tl,val_loss=vl,train_accuracy=ta,val_accuracy=va))
        print(f"{Path(output).name} epoch {e}: loss {tl:.4f}/{vl:.4f}, accuracy {ta:.3f}/{va:.3f}",flush=True)
        if vl < best_loss - 1e-6:
            best_loss, best, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= t["patience"]:
                break
    model.load_state_dict(best)
    if device.type == "cuda": torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    torch.save({"state_dict": model.state_dict(),"kind":kind,"seed":seed,"config":cfg},
               Path(output)/"model.pt")
    params = sum(p.numel() for p in model.parameters())
    return model, history, elapsed, params


@torch.no_grad()
def predict(model, data, cfg, device, transfer=False):
    model.eval()
    dl = loader(data,cfg,transfer=transfer)
    outputs = []
    # Include feature loading and device transfer, not generation/STFT.
    if device.type == "cuda": torch.cuda.synchronize()
    start = time.perf_counter()
    for x,_ in dl:
        outputs.append(model(x.to(device)).sigmoid().cpu().numpy())
    if device.type == "cuda": torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    return np.concatenate(outputs), elapsed*1000/len(data["classes"])


def grad_cam(model, data, index, cfg, device, target, transfer=False):
    """For one Wi-Fi or BT logit, weighted spatial feature maps by gradients."""
    model.eval()
    ds = SpectrogramDataset(data, transfer=transfer)
    x,_ = ds[index]
    x = x.unsqueeze(0).to(device).requires_grad_(True)
    layer = model.layer4[-1] if transfer else model.features[-2]
    activations = []
    def hook(module, inputs, out):
        activations.append(out)
    handle = layer.register_forward_hook(hook)
    try:
        logit = model(x)[0,target]
        a = activations[0]
        g = torch.autograd.grad(logit, a)[0]
        cam = (a*g.mean(dim=(2,3),keepdim=True)).sum(dim=1,keepdim=True).relu()
        cam = nn.functional.interpolate(cam,size=(cfg["signal"]["image_size"],)*2,
                                        mode="bilinear",align_corners=False)[0,0]
        cam = cam.detach().cpu().numpy()
        return cam/max(float(cam.max()),1e-12)
    finally:
        handle.remove()
