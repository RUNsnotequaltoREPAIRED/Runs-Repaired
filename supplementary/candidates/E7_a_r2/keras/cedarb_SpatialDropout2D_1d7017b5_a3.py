import pickle
import numpy as np
import tensorflow

with open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/1d7017b5641a75c0ea45c8231a570fc5400a88a3.p', 'rb') as f:
    data = pickle.load(f)

if isinstance(data, dict):
    tensorflow.keras.layers.SpatialDropout2D(**data)
elif isinstance(data, (list, tuple)):
    tensorflow.keras.layers.SpatialDropout2D(*data)
else:
    tensorflow.keras.layers.SpatialDropout2D(data)