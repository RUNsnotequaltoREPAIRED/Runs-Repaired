import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import GRU

with open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/9a596aa786ee7ef3f0311368da1c3adea09547ad.p', 'rb') as f:
    data = pickle.load(f)

GRU(**data)