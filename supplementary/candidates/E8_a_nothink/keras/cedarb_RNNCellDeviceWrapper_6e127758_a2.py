import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/6e127758b0ecf0153071429fa8efd9f4445fb9a8.p', 'rb'))

allowed_keys = {'cell', 'device'}
filtered = {k: v for k, v in data.items() if k in allowed_keys}
if 'cell' not in filtered:
    filtered['cell'] = tensorflow.keras.layers.SimpleRNNCell(10)
if 'device' not in filtered:
    filtered['device'] = '/CPU:0'

tensorflow.nn.RNNCellDeviceWrapper(**filtered)