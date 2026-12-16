import pickle
import numpy as np
import tensorflow

with open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/361381e732859216bf5380d280b6e3e404d1157c.p', 'rb') as f:
    data = pickle.load(f)

# Keep only keyword arguments actually supported by tf.keras.layers.Layer
allowed_kwargs = {'trainable', 'name', 'dtype', 'dynamic',
                  'batch_input_shape', 'input_shape', 'weights'}

if isinstance(data, dict):
    kwargs = {k: v for k, v in data.items() if k in allowed_kwargs}
else:
    kwargs = {}

try:
    layer = tensorflow.keras.layers.Layer(**kwargs)
except Exception:
    layer = tensorflow.keras.layers.Layer()

print(layer)