import os
import tf2onnx
import onnx
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torcheval.metrics import BinaryAccuracy, MeanSquaredError
from onnx2torch import convert
import tensorflow as tf
import wandb
os.environ["SM_FRAMEWORK"] = "tf.keras"
import segmentation_models as sm
tf.get_logger().setLevel('INFO')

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
