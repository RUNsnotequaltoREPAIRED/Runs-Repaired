import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/7eefad2c0f597353268651268509fb3ebd2202d2.p', 'rb'))
rate = data.get('rate')
if isinstance(rate, np.ndarray):
    rate = float(rate.reshape(-1)[0])
elif isinstance(rate, (list, tuple)):
    rate = float(rate[0])
elif rate is not None:
    rate = float(rate)
if rate is not None:
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout3D(**data)