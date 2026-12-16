import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.InputLayer/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))

if not data.get('input_shape') and not data.get('batch_shape') and not data.get('shape'):
    data['input_shape'] = (8,)

data = {k: v for k, v in data.items() if v is not None}
tensorflow.keras.layers.InputLayer(**data)