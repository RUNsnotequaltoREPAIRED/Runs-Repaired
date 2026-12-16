import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/6573b7fac3e484498111881ac9404954ed0ad3ea.p', 'rb'))
cell = data.pop('cell')
device = data.pop('device')
tensorflow.nn.RNNCellDeviceWrapper(cell, device, **data)