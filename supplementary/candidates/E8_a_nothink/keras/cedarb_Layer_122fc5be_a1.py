import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/122fc5bec36db4ba8fd1eb70c527097cba7c4740.p', 'rb'))
data = dict(data)
if 'dtype' in data:
    data['dtype'] = 'float32'
data = {k: v for k, v in data.items() if k in ('name', 'trainable', 'dtype', 'batch_input_shape', 'weights')}
tensorflow.keras.layers.Layer(**data)