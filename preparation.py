import PIL.Image
import numpy as np
import pandas as pd
import torch
from PIL import Image
import torchvision.transforms as T
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset
from torchvision.transforms import v2

from neural_network import TransformableDataset


def _slice_img(image, square_size, step_size):
    width, height = image.size
    patches = []
    # get segments with overlap
    for y in range(0, height - square_size + 1, step_size):
        for x in range(0, width - square_size + 1, step_size):
            square = image.crop((x, y, x + square_size, y + square_size))
            patches.append(np.asarray(square))
    return patches


def create_labels(img_array):
    # Find white pixels
    white = np.array([255, 255, 255], dtype=np.uint8)
    # Create a mask white pixels
    white_mask = np.all(img_array == white, axis=-1)
    single_channel = np.ones((img_array.shape[0], img_array.shape[1]),
                             dtype=np.uint8)

    single_channel[white_mask] = 0

    return single_channel


def check_same_size(l1, l2, title):
    if len(l1) != len(l2):
        print(f"{title}: has different slice count")
        return True
    return False


def normalize_rgb(im, channels=3):
    if isinstance(im, PIL.Image.Image):
        im = np.array(im)
    normalized_img = np.zeros_like(im, dtype=np.float64)
    for channel in range(channels):
        min_val = im[..., channel].min()
        max_val = im[..., channel].max()
        delta = max_val - min_val

        if delta != 0:
            normalized_img[..., channel] = (
                    (im[..., channel] - min_val) / delta)

    return normalized_img


def split_data(dataset, train_ratio):
    # Find Images with many whitespots
    for i, row in dataset.iterrows():
        binary_buildings = create_labels(row["building"])
        label_count = np.sum(binary_buildings)
        size = binary_buildings.size
        ratio = label_count / size
        dataset.loc[i, "label_ratio"] = ratio
        label_im = Image.fromarray(binary_buildings)
        dataset.loc[i, "label"] = label_im.convert("L")

    dataset = dataset[dataset["label_ratio"] >= 0.1]
    testdata = dataset[dataset["id"].str.startswith("Berlin")]
    dataset = dataset[~dataset["id"].str.startswith("Berlin")]
    # TODO: WIP: Data selection (similar distributions)
    # TODO: How to select training (create big bucket with similar distribution -> split)
    return dataset, testdata


def slice_training_data(city_bboxes, square_size, step_size):
    data = pd.DataFrame()
    for city in city_bboxes.keys():
        buildings = Image.open(f"osm-data/{city}_buildings.png").convert('RGB')
        overlapping = Image.open(f"overlapping/{city}_overlapping.png").convert(
            'RGB')
        irb = Image.open(f"sentinel2-data/irb/{city}.png").convert('RGB')
        rgb = Image.open(f"sentinel2-data/rgb/{city}.png").convert('RGB')

        rgb_norm = normalize_rgb(rgb, 3)
        transform = T.ToPILImage("RGB")
        rgb_norm = transform(rgb_norm)

        segmentsB = _slice_img(buildings, square_size, step_size)
        segmentsOL = _slice_img(overlapping, square_size, step_size)
        segmentsRGB = _slice_img(rgb, square_size, step_size)
        segmentsRGBNorm = _slice_img(rgb_norm, square_size, step_size)
        segmentsIRB = _slice_img(irb, square_size, step_size)
        if check_same_size(segmentsB, segmentsOL, city):
            continue
        if check_same_size(segmentsOL, segmentsRGB, city):
            continue
        if check_same_size(segmentsRGB, segmentsIRB, city):
            continue

        ids = [f"{city}{i}" for i in range(len(segmentsB))]
        slices = {"id": ids,
                  "building": segmentsB,
                  "rgb": segmentsRGB,
                  "rgb_norm": segmentsRGBNorm,
                  "irb": segmentsIRB,
                  "highlighted": segmentsOL
                  }
        data = pd.concat([data, pd.DataFrame(slices)], ignore_index=True)
    return data


def compare_similarities(img1, img2):
    pairs = zip(img1.getdata(), img2.getdata())
    # for RGB images
    dif = sum(abs(c1 - c2) for p1, p2 in pairs for c1, c2 in zip(p1, p2))

    ncomponents = img1.size[0] * img1.size[1] * 3
    similarity = (dif / 255.0 * 100) / ncomponents

    return similarity


def create_datasets(train, test, columns, channel_first=True):
    x_train_list, x_val_list, x_test_list = [], [], []
    y_train_list, y_val_list, y_test_list = [], [], []
    for col in columns:
        if channel_first:
            train.loc[:, col] = train.loc[:, col].apply(
                lambda img: img.transpose(2, 0, 1))
            test.loc[:, col] = test.loc[:, col].apply(
                lambda img: img.transpose(2, 0, 1))

        x = np.array(train[col].tolist())
        y = np.array(train["label"].tolist())
        # Split data into train and validation sets
        x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2,
                                                          random_state=42)

        x_test = np.array(test[col].tolist())
        y_test = np.array(test["label"].tolist())

        # Add Channel Dimension to labels
        if channel_first:
            cax = 1
        else:
            cax = -1
        y_train = np.expand_dims(y_train, axis=cax)
        y_val = np.expand_dims(y_val, axis=cax)
        y_test = np.expand_dims(y_test, axis=cax)

        # Append to the lists
        x_train_list.append(x_train)
        x_val_list.append(x_val)
        x_test_list.append(x_test)
        y_train_list.append(y_train)
        y_val_list.append(y_val)
        y_test_list.append(y_test)

    x_train = np.concatenate(x_train_list, axis=0)
    x_val = np.concatenate(x_val_list, axis=0)
    x_test = np.concatenate(x_test_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    y_val = np.concatenate(y_val_list, axis=0)
    y_test = np.concatenate(y_test_list, axis=0)

    x_train = torch.Tensor(x_train)
    y_train = torch.Tensor(y_train)
    x_test = torch.Tensor(x_test)
    y_test = torch.Tensor(y_test)
    x_val = torch.Tensor(x_val)
    y_val = torch.Tensor(y_val)

    train = TensorDataset(x_train, y_train)
    test = TensorDataset(x_test, y_test)
    val = TensorDataset(x_val, y_val)

    transform = v2.Compose([
        v2.RandomHorizontalFlip(0.33),
        v2.RandomVerticalFlip(0.33),
    ])

    train = TransformableDataset(train, transform=transform)

    return train, test, val
