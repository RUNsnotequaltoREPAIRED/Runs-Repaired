import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/6573b7fac3e484498111881ac9404954ed0ad3ea.p', 'rb'))
if isinstance(data, dict):
    kwargs = data
else:
    kwargs = data
if 'cell' in kwargs and isinstance(kwargs['cell'], np.ndarray):
    class Cell(tensorflow.keras.layers.AbstractRNNCell):
        def build(self, input_shape):
            pass
        def call(self, inputs, states=None, **kw):
            return inputs
    kwargs['cell'] = Cell()
tensorflow.nn.RNNCellDeviceWrapper(**kwargs)