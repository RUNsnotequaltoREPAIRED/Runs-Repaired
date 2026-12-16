import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/0e03b97106f74d71df7e8b4ae8e0452e417f220b.p', 'rb'))

if isinstance(data, (list, tuple)):
    args = list(data)
    data = {}
elif not isinstance(data, dict):
    data = {}
else:
    args = []

# Coerce common Layer kwargs to proper types
if 'trainable' in data:
    data['trainable'] = bool(data['trainable'])
if 'dtype' in data and not isinstance(data['dtype'], (str, tensorflow.DType)):
    data['dtype'] = str(data['dtype'])
if 'name' in data and not isinstance(data['name'], str):
    data['name'] = str(data['name'])
if 'batch_input_shape' in data and data['batch_input_shape'] is not None:
    data['batch_input_shape'] = tuple(data['batch_input_shape'])
if 'input_shape' in data and data['input_shape'] is not None:
    data['input_shape'] = tuple(data['input_shape'])

tensorflow.keras.layers.Layer(*args, **data)