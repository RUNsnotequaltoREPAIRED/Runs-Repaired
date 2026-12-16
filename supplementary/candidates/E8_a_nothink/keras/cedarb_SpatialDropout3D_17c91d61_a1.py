import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/17c91d61cc97243d874d3e696075b16490cb904b.p', 'rb'))
if 'rate' in data:
    rate = np.asarray(data['rate'])
    if rate.size == 1:
        data['rate'] = float(rate.reshape(-1)[0])
tensorflow.keras.layers.SpatialDropout3D(**data)