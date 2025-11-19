import torch
from matplotlib import pyplot as plt

import neural_network_utils
import preparation
import data_aggregator
import json
import os
from torch.utils.data import random_split

import neural_network

os.environ["SM_FRAMEWORK"] = "tf.keras"

# ========================= Optional Processes ===========================
DOWNLOAD = False
USE_UNET = False
FINE_TUNING = False

# ========================= DATA SLICING =================================
SQUARE_SIZE = 128
STEP_SIZE = 64
CHANEL_FIRST = False  # Set to False when using unet ptm

# ========================= TRAINING =====================================
EPOCHS = 80
BATCH_SIZE = 128
LEARNING_RATE = 0.0006
OPTIMIZER = torch.optim.SGD
LOSS = torch.nn.BCELoss
MOMENTUM = 0.9
TRAIN_RATIO = 0.8

# TRAIN_DATA_PATH = "path/to/traindata.csv"
CUSTOM_PRETRAINED = None


def sanity_check(data, limit=3):
    samples = data.sample(n=limit, ignore_index=True)
    for i in range(limit):
        train_xs = samples.loc[i, "rgb"]
        train_ys = samples.loc[i, "label"]

        _, axes = plt.subplots(1, 2, figsize=(5, 5))
        samples = [train_xs, train_ys]
        labels = ["x", "y"]
        for j in range(2):
            imgs = samples[j]
            ax = axes[j]
            ax.axis("off")
            ax.set_title(labels[j])
            ax.imshow(imgs[j])
        plt.show()
        plt.close()


if __name__ == "__main__":
    with open("city_bboxes.json", 'r') as file:
        city_bboxes = json.load(file)
    if DOWNLOAD:
        bands = ["greyscale", "irb", "rgb"]
        data_aggregator.download_training_data(city_bboxes, bands)

    data = preparation.slice_training_data(city_bboxes, SQUARE_SIZE, STEP_SIZE)
    training, test = preparation.split_data(data, TRAIN_RATIO)
    # sanity_check(training)
    # sanity_check(test)
    columns = ["rgb", "rgb_norm", "highlighted", "irb"]
    train, test, val = preparation.create_datasets(training, test, columns, channel_first=CHANEL_FIRST)

    #similarities = preparation.compare_similarities(test["rgb"], test["irb"])

    if USE_UNET:
        model = neural_network_utils.get_ptm("unet", backbone="resnet18")
    elif CUSTOM_PRETRAINED:
        model = torch.load(CUSTOM_PRETRAINED)
    else:
        model = neural_network.Buildingclassifier(3)

    if FINE_TUNING:
        ft_train = random_split(train, [0.5, 0.5])[0]
        ft_val = random_split(val, [0.5, 0.5])[1]
        net = neural_network.Buildingclassifier(3)
        neural_network_utils.tuning(ft_train, ft_val, test, net,
                                    [70],
                                    [0.00001],
                                    [torch.optim.Adam, torch.optim.SGD],
                                    [torch.nn.BCELoss],
                                    [64, 128],
                                    0.9, save=True)
    else:
        name = f"LR_{LEARNING_RATE}_BS_{BATCH_SIZE}_OPT_{OPTIMIZER.__name__}_LOSS_{LOSS.__name__}"
        model = neural_network.start_training(train, test, val, EPOCHS, model,
                                              learning_rate=LEARNING_RATE,
                                              optimizer=OPTIMIZER,
                                              loss=LOSS,
                                              batch_size=BATCH_SIZE,
                                              momentum=MOMENTUM,
                                              name=name)
        torch.save(model, f"models/{name}.pkl")
