import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/a607c14bc1dc1eca2920d612a52ed58ec6914a77.p', 'rb'))

if isinstance(data, dict):
    for k, v in list(data.items()):
        if isinstance(v, np.ndarray):
            data[k] = tensorflow.keras.layers.SimpleRNNCell(10)
else:
    data = {'cell': tensorflow.keras.layers.SimpleRNNCell(10)}

tensorflow.nn.RNNCellResidualWrapper(**data)