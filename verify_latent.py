"""Check VAE latent shape, latent scaling, and reconstruction. Run from project root."""
import sys, glob, torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
from models import VAE

N = int(sys.argv[2]) if len(sys.argv) > 2 else 16
data_dir = sys.argv[1] if len(sys.argv) > 1 else './data/imagenet100_128x128/train'
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# load pretrained VAE
vae = VAE()
vae.init_from_ckpt('pretrained/model.ckpt')
vae.eval().to(device)

# same preprocessing as train.py: images in [-1, 1]
tf = transforms.Compose([transforms.Resize(128), transforms.CenterCrop(128),
                         transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])
paths = sorted(glob.glob(f'{data_dir}/*/*.JPEG') + glob.glob(f'{data_dir}/*/*.jpg'))[::max(1, 5000 // N)][:N]
x = torch.stack([tf(Image.open(p).convert('RGB')) for p in paths]).to(device)

z = vae.encode(x)                 # sampled latent z = mu + sigma * eps
print('latent shape:', tuple(z.shape), '(expected [N, 3, 32, 32])')
print('raw latent std:', z.std().item())
print('scaled std (z * 0.1845):', (z * 0.1845).std().item(), '(expected ~1.0)')

# decode the unscaled latent and compare against the input
rec = vae.decode(z).clamp(-1, 1)
print('reconstruction MSE ([-1,1] range):', torch.mean((rec - x) ** 2).item())

# save originals (top) vs reconstructions (bottom)
save_image(torch.cat([x, rec]) / 2 + 0.5, 'vae_recon_check.png', nrow=N)
print('saved vae_recon_check.png')
