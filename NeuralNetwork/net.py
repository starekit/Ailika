import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, latent_dim, img_shape):
        super(Generator, self).__init__()
        self.Linear1 = nn.Linear(2, 100)
        self.Linear2 = nn.Linear(100, 200)
        self.Linear3 = nn.Linear(200, 100)
        self.Linear4 = nn.Linear(100, 10)

    def forward(self, x):
        x = torch.relu(self.Linear1(x))
        x = torch.relu(self.Linear2(x))
        x = torch.relu(self.Linear3(x))
        x = torch.relu(self.Linear4(x))
        return x

    def backward(self, x):

        return x



class Generator(nn.Module):
    def __init__(self, latent_dim, img_shape):
        super(Generator, self).__init__()
        self.img_shape = img_shape

        def block(in_feat, out_feat, normalize=True):
            layers = [nn.Linear(in_feat, out_feat)]
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(latent_dim, 128, normalize=False),
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            nn.Linear(1024, int(torch.prod(torch.tensor(img_shape)))),
            nn.Tanh() # 将输出压缩到 [-1, 1] 之间，与预处理后的真实图像范围一致
        )

    def forward(self, z):
        # z: 输入噪声向量 [batch_size, latent_dim]
        img = self.model(z)
        # 将扁平化的输出重塑为图像尺寸 [batch_size, channels, height, width]
        img = img.view(img.size(0), *self.img_shape)
        return img

