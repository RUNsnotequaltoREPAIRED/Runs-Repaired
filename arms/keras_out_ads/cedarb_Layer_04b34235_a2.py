import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/04b34235b86790e5646d455bf36dd84bb4d23704.p', 'rb'))

if isinstance(data, dict):
    for deprecated in ('dynamic', 'input_shape', 'input_dim', 'batch_input_shape'):
        data.pop(deprecated, None)
elif isinstance(data, (tuple, list)):
    new_data = []
    for item in data:
        if isinstance(item, dict):
            for deprecated in ('dynamic', 'input_shape', 'input_dim', 'batch_input_shape'):
                item.pop(deprecated, None)
        new_data.append(item)
    data = type(data)(new_data)

tensorflow.keras.layers.Layer(**data)