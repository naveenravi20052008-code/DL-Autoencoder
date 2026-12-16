# DL- Convolutional Autoencoder for Image Denoising

## AIM
To develop a convolutional autoencoder for image denoising application.


## DESIGN STEPS

### STEP 1: Import Libraries and Load Dataset
Import PyTorch, Torchvision, and Matplotlib libraries. Configure the device (GPU/CPU) and load the MNIST handwritten digits dataset, converting the images into normalized tensors using `DataLoader`.

### STEP 2: Add Random Gaussian Noise
Define a helper function (`add_noise`) to corrupt the clean MNIST input images with random Gaussian noise and clamp the pixel values to remain within the valid `[0, 1]` range.

### STEP 3: Build the Convolutional Autoencoder Architecture
Create the `DenoisingAutoencoder` neural network class consisting of:
- **Encoder:** Convolutional (`Conv2d`) and `ReLU` layers to compress the noisy image into a lower-dimensional latent representation.
- **Decoder:** Transposed Convolutional (`ConvTranspose2d`) and `Sigmoid` layers to reconstruct the clean image back to its original `28x28` dimensions.

### STEP 4: Train the Autoencoder Model
Initialize the model, Mean Squared Error (`MSELoss`) function, and `Adam` optimizer. Train the network over multiple epochs by feeding noisy images into the model and minimizing the reconstruction loss against the original clean images.

### STEP 5: Evaluate and Visualize Results
Switch the model to evaluation mode (`model.eval()`), pass unseen test images with added noise through the trained network, and plot the **Original**, **Noisy**, and **Denoised** images side-by-side using Matplotlib.



## PROGRAM

# Autoencoder for Image Denoising using PyTorch

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from torchsummary import summary

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transform: Normalize and convert to tensor
transform = transforms.Compose([
    transforms.ToTensor()
])

# Load MNIST dataset
dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# Add noise to images
def add_noise(inputs, noise_factor=0.5):
    noisy = inputs + noise_factor * torch.randn_like(inputs)
    return torch.clamp(noisy, 0., 1.)

# Define Autoencoder
class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super(DenoisingAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, output_padding=1, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, output_padding=1, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

# Initialize model, loss function and optimizer
model = DenoisingAutoencoder().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Print model summary
summary(model, input_size=(1, 28, 28))

# Train the autoencoder
def train(model, loader, criterion, optimizer, epochs=5):
    model.train()
    print("Name : AHAMED JASEER SHA E")
    print("Register Number : 212224040015")
    for epoch in range(epochs):
        running_loss = 0.0
        for images, _ in loader:
            images = images.to(device)
            noisy_images = add_noise(images).to(device)

            outputs = model(noisy_images)
            loss = criterion(outputs, images)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(loader):.4f}")

# Evaluate and visualize
def visualize_denoising(model, loader, num_images=10):
    model.eval()
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            noisy_images = add_noise(images).to(device)
            outputs = model(noisy_images)
            break

    images = images.cpu().numpy()
    noisy_images = noisy_images.cpu().numpy()
    outputs = outputs.cpu().numpy()

    print("Name: AHAMED JASEER SHA E")
    print("Register Number: 212224040015 ")
    plt.figure(figsize=(18, 6))
    for i in range(num_images):
        # Original
        ax = plt.subplot(3, num_images, i + 1)
        plt.imshow(images[i].squeeze(), cmap='gray')
        ax.set_title("Original")
        plt.axis("off")

        # Noisy
        ax = plt.subplot(3, num_images, i + 1 + num_images)
        plt.imshow(noisy_images[i].squeeze(), cmap='gray')
        ax.set_title("Noisy")
        plt.axis("off")

        # Denoised
        ax = plt.subplot(3, num_images, i + 1 + 2 * num_images)
        plt.imshow(outputs[i].squeeze(), cmap='gray')
        ax.set_title("Denoised")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

# Run training and visualization
train(model, train_loader, criterion, optimizer, epochs=5)
visualize_denoising(model, test_loader)


# Run training and visualization
train(model, train_loader, criterion, optimizer, epochs=5)
visualize_denoising(model, test_loader)

### OUTPUT

<img width="1300" height="426" alt="image" src="https://github.com/user-attachments/assets/e76ddd60-30d2-41f9-95ce-429661f9b193" />

<img width="246" height="97" alt="image" src="https://github.com/user-attachments/assets/ccd57021-4030-4a8c-874b-03e687571a62" />

<img width="585" height="397" alt="image" src="https://github.com/user-attachments/assets/79e43317-760a-45fe-ba9f-5e1a2125a0ff" />

## RESULT
Therefore, To develop a convolutional autoencoder for image denoising application executed successfully.


