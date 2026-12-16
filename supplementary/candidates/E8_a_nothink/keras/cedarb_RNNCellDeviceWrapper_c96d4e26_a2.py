import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/c96d4e260d10161b68e24b462190e7feb22e4ee3.p', 'rb'))
if 'device' in data:
    data['device_name'] = data.pop('device')
tensorflow.nn.RNNCellDeviceWrapper(**data)