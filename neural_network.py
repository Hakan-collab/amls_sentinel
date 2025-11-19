import random

import torch
import torch.nn as nn
import torch.utils
import torch.utils.data
from torch.optim.lr_scheduler import StepLR

import wandb
import pandas as pd
import os
import time
import numpy as np
from torcheval.metrics import BinaryAccuracy, MeanSquaredError

import multiprocessing as mp

device = torch.device("cpu") if not torch.cuda.is_available() else torch.device(
    "cuda:0")

avg_training_loss = []
training_accuracy = []
avg_test_loss = []
test_accuracy = []
validation_accuracy = []

training_test_csv = "training_test_" + time.strftime("%Y-%m-%d-%H-%M") + ".csv"
validation_csv = "training_test_" + time.strftime("%Y-%m-%d-%H-%M") + ".csv"

LOGGING = False


def load_trained_model(model_path, model_name, net):
    model_file = os.path.join(model_path, model_name.tar)
    assert os.path.isfile(
        model_file), f"Could not find model file {model_file}. Check again"

    net.load_state_dict(torch.load(model_file))


def save_model(model, model_name, model_path):
    os.makedirs(model_path, exist_ok=True)

    model_file = os.path.join(model_path, model_name)
    torch.save(model.state_dict(), model_file)


class TransformableDataset(torch.utils.data.Dataset):
    def __init__(self, tensors, transform=None):
        self.tensors = tensors
        self.transform = transform

    def __len__(self):
        return len(self.tensors)

    def __getitem__(self, idx):
        x = self.tensors[idx][0]
        y = self.tensors[idx][1]

        if self.transform:
            seed = torch.seed()
            torch.manual_seed(seed)
            x = self.transform(x)

            torch.manual_seed(seed)
            y = self.transform(y)

        return x, y


class Buildingclassifier(nn.Module):
    def __init__(self, num_channels):
        super().__init__()

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.conv_layer_1 = nn.Conv2d(num_channels, 32, kernel_size=3,
                                      padding=1)
        self.conv_layer_2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv_layer_3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv_layer_4 = nn.Conv2d(128, 1, kernel_size=1, padding=0)

    def forward(self, X):
        X = self.conv_layer_1(X)
        X = self.relu(X)

        X = self.conv_layer_2(X)
        X = self.relu(X)

        X = self.conv_layer_3(X)
        X = self.relu(X)

        X = self.conv_layer_4(X)
        X = self.sigmoid(X)
        return X


def train_loop(epoch, dataloader, net, loss_function, optimizer):
    training_loss_per_epoch = []
    size = len(dataloader.dataset)
    training_avg_loss = 0
    correct, total = 0, 0
    mse = MeanSquaredError()
    bin_acc = BinaryAccuracy()
    mse.reset()
    bin_acc.reset()
    for batch, (X, y) in enumerate(dataloader):
        net.train()
        X = X.to(torch.float32).to(device)
        y = y.to(torch.float32).to(device)

        prediction = net(X)
        # the sigmoid below is only necessary to compute the accuracy; the sigmoid for training is already included with the loss function BCEWithLogitsLoss
        temp = torch.sigmoid(prediction)
        correct += ((temp > 0.5) == y).type(torch.float).sum().item()
        total += y.shape[0]

        loss = loss_function(prediction, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        training_loss_per_epoch.append(loss.item())
        training_avg_loss += loss.item()

        mse.update(torch.flatten(prediction), torch.flatten(y))
        bin_acc.update(torch.flatten(prediction).float(),
                       torch.flatten(y).float())

        if batch % 5 == 0:
            batch_loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {batch_loss:>7f}  [{current:>5d}/{size:>5d}]")
            if LOGGING:
                wandb.log({"batch_loss": batch_loss, "epoch": epoch})

    print(total)
    print(len(dataloader))
    acc = correct / total
    training_accuracy.append(acc)
    print(f"Epoch: {epoch} - Training: Accuracy: {(100 * acc):>0.1f}%")

    training_avg_loss /= len(dataloader)
    avg_training_loss.append(training_avg_loss)

    if LOGGING:
        train_mse = mse.compute()
        train_bin_acc = bin_acc.compute()
        wandb.log({"train_mse": train_mse,
                   "train_bin_acc": train_bin_acc,
                   "train_loss": training_avg_loss,
                   "epoch": epoch})


def test_loop(epoch, dataloader, net, loss_function):
    net.eval()

    mse = MeanSquaredError()
    bin_acc = BinaryAccuracy()

    num_batches = len(dataloader)
    test_loss_per_epoch = []
    test_loss, correct, total = 0., 0., 0.
    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(torch.float32).to(device)
            y = y.to(torch.float32).to(device)

            prediction = net(X)
            temp = torch.sigmoid(prediction)

            loss = loss_function(prediction, y)
            test_loss += loss.item()
            test_loss_per_epoch.append(loss.item())

            correct += ((temp > 0.5) == y).type(torch.float).sum().item()

            total += y.shape[0]
            mse.update(torch.flatten(prediction),
                       torch.flatten(y.flatten()))
            bin_acc.update(torch.flatten(prediction).float(),
                           torch.flatten(y.flatten()).float())

    test_loss /= num_batches
    correct /= total

    if LOGGING:
        val_mse = net.mse.compute()
        val_bin_acc = net.bin_acc.compute()

        sample_idx = random.sample(range(y.shape[0]), 2)
        for sid in sample_idx:
            pred_np = prediction.numpy()
            sample_pred = pred_np[sid].round(decimals=0)
            pred_im = wandb.Image(sample_pred, mode="L")
            val_im = wandb.Image(np.asarray(y[sid]), mode="L")
            # rgb_im = wandb.Image(X[sid], mode="RGB")

        wandb.log({"val_loss": test_loss,
                   "val_mse": val_mse,
                   "val_bin_acc": val_bin_acc,
                   "epoch": epoch,
                   "original": val_im,
                   "predicted": pred_im, })
        # "rgb": rgb_im})

    test_accuracy.append(correct)
    avg_test_loss.append(test_loss)
    print(
        f"Epoch: {epoch} - Testing: \n Accuracy: {(100 * correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")


def validation_loop(dataloader, net):
    net.eval()
    correct, total = 0., 0.
    mse = MeanSquaredError()
    bin_acc = BinaryAccuracy()
    with torch.no_grad():
        mse.reset()
        bin_acc.reset()
        for X, y in dataloader:
            X = X.to(torch.float32).to(device)
            y = y.to(torch.float32).to(device)

            prediction = net(X)
            temp = torch.sigmoid(prediction)

            correct += ((temp > 0.5) == y).type(torch.float).sum().item()
            total += y.shape[0]

    correct /= total

    validation_accuracy.append(correct)


# Train needs to be tensordataset
def start_training(train, test, val, epochs, net, learning_rate, optimizer,
                   loss,
                   batch_size, momentum, name=""):
    if LOGGING:
        wandb.init(
            project="AMLS",
            config={
                "name": f"{name}",
                "num_epochs": epochs,
                "batch_size": batch_size,
                "initial_learning_rate": learning_rate,
                "optimizer": optimizer.__name__,
                "loss": loss.__name__,
                "run_type": "final_version",
            },
            reinit=True
        )
    train_loader = torch.utils.data.DataLoader(train, batch_size=batch_size)
    test_loader = torch.utils.data.DataLoader(test, batch_size=batch_size)
    val_loader = torch.utils.data.DataLoader(val, batch_size=batch_size)

    if optimizer == torch.optim.SGD:
        optim = optimizer(net.parameters(), lr=learning_rate, momentum=momentum)
    elif optimizer == torch.optim.Adam:
        optim = optimizer(net.parameters(), lr=learning_rate)
    loss_function = loss()
    scheduler = StepLR(optim, step_size=75, gamma=0.4)

    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}\n-------------------------------")

        train_loop(epoch, train_loader, net, loss_function, optim)
        test_loop(epoch, test_loader, net, loss_function)
        scheduler.step()

        if epoch % 5 == 0:
            torch.save(net, f"models/{name}.pkl")

    validation_loop(val_loader, net)
    print("avg training loss: ", avg_training_loss)
    print("avg test loss: ", avg_test_loss)
    print("training acc: ", training_accuracy)
    print("test acc: ", test_accuracy)
    # create_csv()
    return net


def create_csv():
    folder = "res/"
    header_training_test_file = ["epoch", "avg_training_loss", "avg_test_loss",
                                 "training_accuracy", "test_accuracy"]
    csv_file_training_test = pd.DataFrame(columns=header_training_test_file)
    csv_file_training_test.assign(epoch=range(5))
    csv_file_training_test.assign(avg_training_loss=avg_training_loss)
    csv_file_training_test.assign(avg_test_loss=avg_test_loss)
    csv_file_training_test.assign(training_accuracy=training_accuracy)
    csv_file_training_test.assign(test_accuracy=test_accuracy)
    csv_file_training_test.to_csv(folder + training_test_csv, sep=',',
                                  index=False)

    header_validation_file = ["batch_number", "accuracy"]
    csv_file_validation = pd.DataFrame(columns=header_validation_file)
    csv_file_validation.assign(batch_number=range(len(validation_accuracy)))
    csv_file_validation.assign(accuracy=validation_accuracy)
    csv_file_validation.to_csv(folder + validation_csv, sep=',', index=False)
