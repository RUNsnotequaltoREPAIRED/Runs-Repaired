import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/17c91d61cc97243d874d3e696075b16490cb904b.p', 'rb'))
rate = data.get('rate')
if rate is not None and not np.isscalar(rate):
    arr = np.asarray(rate).ravel()
    data['rate'] = float(arr[0]) if arr.size > 0 else 0.0
tensorflow.keras.layers.SpatialDropout3D(**data)