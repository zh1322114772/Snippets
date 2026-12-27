# minimal reproduction of the X-space method described in:
# https://arxiv.org/pdf/2511.13720

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from torch.optim import AdamW

class Block(nn.Module):

    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        self.time_proj = nn.Linear(time_dim, out_ch)

        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x, t):
        r = self.skip(x)

        h = F.silu(self.conv1(x))
        h = h + self.time_proj(t)[:, :, None, None]
        h = self.conv2(F.silu(h))

        return h + r


class SimpleVNet(nn.Module):

    def __init__(self, time_dim):
        super().__init__()

        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

        #down (3, 128, 128) -> (128, 64, 64)
        self.enc1 = Block(3, 64, time_dim)
        self.down1 = nn.Conv2d(64, 128, 4, stride=2, padding=1)

        #down (128, 64, 64) -> (256, 32, 32)
        self.enc2 = Block(128, 128, time_dim)
        self.down2 = nn.Conv2d(128, 256, 4, stride=2, padding=1)

        #down (256, 32, 32) -> (512, 16, 16)
        self.enc3 = Block(256, 256, time_dim)
        self.down3 = nn.Conv2d(256, 512, 4, stride=2, padding=1)

        #mid
        self.mid = Block(512, 512, time_dim)

        #up (512, 16, 16) -> (256, 32, 32)
        self.up3 = nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1)
        
        #residual block with skip connection from enc2
        self.dec3 = Block(256 + 256, 256, time_dim)

        #up (256, 32, 32) -> (128, 64, 64)
        self.up2 = nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1)

        #residual block with skip connection from enc2
        self.dec2 = Block(128 + 128, 128, time_dim)

        #up (128, 64, 64) -> (64, 128, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1)

        #residual block with skip connection from enc1
        self.dec1 = Block(64 + 64, 64, time_dim)

        self.out = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, x, t):
        #x shape: (B, 3, 64, 64)
        #t shape: (B, 1)

        t_emb = self.time_mlp(t)

        #down (3, 128, 128) -> (128, 64, 64)
        s1 = self.enc1(x, t_emb)
        x = self.down1(s1)

        #down (128, 64, 64) -> (256, 32, 32)
        s2 = self.enc2(x, t_emb)
        x = self.down2(s2)

        #down (256, 32, 32) -> (512, 16, 16)
        s3 = self.enc3(x, t_emb)
        x = self.down3(s3)

        #mid
        x = self.mid(x, t_emb)

        #decoder
        x = self.up3(x)
        x = torch.cat([x, s3], dim=1)  # skip connection
        x = self.dec3(x, t_emb)

        #up (256, 32, 32) -> (128, 64, 64)
        x = self.up2(x)
        x = torch.cat([x, s2], dim=1)  # skip connection
        x = self.dec2(x, t_emb)

        #up (128, 64, 64) -> (64, 128, 128)
        x = self.up1(x)
        x = torch.cat([x, s1], dim=1)  # skip connection
        x = self.dec1(x, t_emb)

        #out [3, 64, 64]
        x = self.out(x)
        return x


class NoisyDataset(Dataset):
    
    def __init__(self, root, image_size=128):
        dataset = datasets.ImageFolder(
            root=root,
            transform=transforms.Compose([
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),

                # normalize to [-1, 1]
                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5]
                )
            ])
        )

        print("Loading dataset into RAM...")

        self.dataset = torch.stack([
            dataset[i][0]
            for i in range(len(dataset))
        ])

        print("Loaded:", self.dataset.shape)
        print(
            f"RAM usage: "
            f"{self.dataset.numel() * self.dataset.element_size() / 1024**2:.1f} MB"
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        clean_x = self.dataset[idx]
        noise_x = torch.randn_like(clean_x)
        t = torch.rand(1)

        interpolated_x = t * clean_x + (1 - t) * noise_x

        return {'interpolated': interpolated_x, 't': t},  clean_x

def plot1(x):
    for i in range(x.shape[0]):
    
        img = ((x[i].permute(1, 2, 0).cpu().numpy() + 1)/2).clip(0, 1)
    
        plt.figure()
        plt.imshow(img)
    
    plt.show()

def plot(x, y, max_images=8):

    for i in range(min(y.shape[0], max_images)):

        clean_img = ((y[i].permute(1, 2, 0).numpy() + 1)/2).clip(0, 1)
        noisy_img = ((x['interpolated'][i].permute(1, 2, 0).numpy() + 1)/2).clip(0, 1)

        plt.figure()

        plt.subplot(1, 2, 1)
        plt.imshow(noisy_img)
        plt.title(f"Noisy, t={x['t'][i].item():.2f}")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(clean_img)
        plt.title("Clean")
        plt.axis("off")

    plt.show()

def xspace_xloss():
    loader = DataLoader(
            NoisyDataset(root="dataset"),
            batch_size=32,
            shuffle=True,
            num_workers=8,
            pin_memory=True,
            prefetch_factor = 1
        )

    model = SimpleVNet(time_dim=256).cuda()

    try:
        model.load_state_dict(torch.load("xspace_model.pt"))
        print("Loaded model from xspace_model.pt")
    except FileNotFoundError:
        print("No pre-trained model found, training from scratch.")

    optimizer = AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4
    )


    for e in range(1000):
        print(f"Epoch {e + 1}/200")


        #train
        model.train()

        batch_loss = torch.zeros((), device='cuda')

        for x, y in loader:

            xt = x['interpolated'].cuda()
            tt = x['t'].cuda()
            yt = y.cuda()

            x_pred = model(xt, tt)
            loss = F.mse_loss(x_pred, yt)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_loss += loss.detach()

        print(f"Train loss: {batch_loss.item() / len(loader):.4f}")


        if e % 10 == 0:
            #model.eval()
            #xspace test
            #x, y = next(iter(loader))
            #x_pred = model(x['interpolated'].cuda(), x['t'].cuda())
            #plot(x, x_pred.detach().cpu())
        
            torch.save(model.state_dict(), f"xspace_model.pt")
            print("Model saved")
        

def test_model(steps = 10):
    model = SimpleVNet(time_dim=256).cuda()
    model.load_state_dict(torch.load("xspace_model.pt"))
    model.eval()


    dt = 1.0/steps
    z = torch.randn(1, 3, 128, 128, device='cuda')

    for i in range(steps):
        current_t = i/steps

        t = torch.tensor([[current_t]], device = 'cuda')
        x_pred = model(z, t)
        v_pred = (x_pred - z) / (1 - current_t)

        z = z + (dt * v_pred)
        plot1(x_pred)

    return z


def main():
    xspace_xloss()

    #for i in range(10):
    #    with torch.no_grad():
    #        img = test_model()
    #        plot1(img)


if __name__ == "__main__":
    main()