import os
import itertools
import tf2onnx
import torch
import torch.nn as nn
from onnx2torch import convert
import tensorflow as tf

import neural_network

tf.get_logger().setLevel('INFO')

os.environ["SM_FRAMEWORK"] = "tf.keras"
import segmentation_models as sm

MODELS = {"unet": sm.Unet}


def get_ptm(name="unet", backbone="resnet18", save=True):
    tf.keras.backend.set_image_data_format('channels_last')
    model = MODELS[name](backbone, encoder_weights='imagenet')

    # https://www.geeksforgeeks.org/how-to-convert-a-tensorflow-model-to-pytorch/
    spec = tf.TensorSpec(model.inputs[0].shape, tf.float32,
                         name="pretrained_model")
    onnx_model = tf2onnx.convert.from_keras(model, input_signature=[spec])[0]
    """
    FIX FOR CONVERSION BUG

    Add this snipped to onnx_auto_pad_to_torch_padding() 
    in onnx2torch.utils.padding.py:

        if auto_pad == 'SAME_UPPER':
        return 'same', None 
    """
    pytorch_model = convert(onnx_model)
    # model.save(f"models/keras/{name}_{backbone}.keras")
    # onnx.save(onnx_model, f"models/onnx/{name}_{backbone}.onnx")
    if save:
        torch.save(pytorch_model, f'models/{name}_{backbone}.pkl')
    return pytorch_model


def tuning(train, test, val, net, epoch_range, lrs, optimizers, losses,
           batch_sizes, momentum, save=False):
    best_model = None
    best_loss = float("inf")
    best_batch_size = None
    best_lr = None
    loss_dict = {}
    result = {}

    parameter_combinations = itertools.product(lrs, batch_sizes, epoch_range,
                                               optimizers, losses)
    for lr, batch_size, epochs, optimizer, loss in parameter_combinations:
        print(
            f"Training Model with LR: {lr}, Batch Size: {batch_size})"
            f" and Optimizer: {optimizer}, Loss: {loss}")
        name = f"LR_{lr}_BS_{batch_size}_OPT_{optimizer.__name__}_LOSS_{loss.__name__}"
        m = neural_network.start_training(train, test, val,
                                          epochs, net,
                                          learning_rate=lr,
                                          optimizer=optimizer,
                                          loss=loss,
                                          batch_size=batch_size,
                                          momentum=momentum,
                                          name=name)
        pred_val = m(val.tensors[0].float())
        crit = nn.BCELoss()
        ped_loss = crit(pred_val, val.tensors[1].float())
        loss_dict[(lr, batch_size)] = ped_loss
        if ped_loss.item() < best_loss:
            best_model = m
            best_loss = ped_loss
            best_batch_size = batch_size
            best_lr = lr
        if save:
            torch.save(m, f'models/{name}.pkl')

    result["model"] = best_model
    result["lr"] = best_lr
    result["batch_size"] = best_batch_size

    print("====================================="
          "Hyperparameter Optimization Results"
          "=====================================")
    for k, v in loss_dict.items():
        print(
            f"LR: {k[0]}, Batch Size: {k[1]}, Loss: {v}")
    print(
        f"Loss: {best_loss}, Batch Size: {best_batch_size}, Learning Rate: {best_lr}")

    return result
