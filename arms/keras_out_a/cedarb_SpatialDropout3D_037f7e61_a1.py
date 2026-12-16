import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/037f7e6104379241a61504dbfba7d53d7a96d52a.p', 'rb'))
if 'rate' in data:
    rate = float(data['rate'])
    rate = min(max(rate, 0.0), 0.999999)
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout3D(**data)