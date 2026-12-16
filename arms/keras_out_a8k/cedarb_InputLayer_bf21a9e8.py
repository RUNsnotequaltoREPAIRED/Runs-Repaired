import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputLayer/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))

# Normalize legacy argument names to the current Keras API
if 'input_shape' in data and 'shape' not in data:
    data['shape'] = data.pop('input_shape')
if 'batch_input_shape' in data and 'batch_shape' not in data:
    data['batch_shape'] = data.pop('batch_input_shape')
if 'input_tensor' in data and 'tensor' not in data:
    data['tensor'] = data.pop('input_tensor')
if 'input_dtype' in data and 'dtype' not in data:
    data['dtype'] = data.pop('input_dtype')

# Ensure a valid shape-like argument exists
if not any(k in data for k in ('shape', 'batch_shape', 'tensor')):
    data['shape'] = (None, 1)

tensorflow.keras.layers.InputLayer(**data)