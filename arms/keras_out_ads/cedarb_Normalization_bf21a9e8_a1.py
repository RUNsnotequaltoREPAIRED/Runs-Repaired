import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pickle
import numpy as np
import tensorflow as tf

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.experimental.preprocessing.Normalization/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))

Normalization = None
try:
    Normalization = tf.keras.layers.experimental.preprocessing.Normalization
except AttributeError:
    try:
        Normalization = tf.keras.layers.Normalization
    except AttributeError:
        from tensorflow.keras.layers import Normalization

Normalization(**data)