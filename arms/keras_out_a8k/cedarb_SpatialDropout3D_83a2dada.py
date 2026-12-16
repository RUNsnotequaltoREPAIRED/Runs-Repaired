import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/83a2dadae4912c4421b1cc61146d8bddf14f781a.p', 'rb'))
rate = data.get('rate')
if isinstance(rate, np.ndarray):
    data['rate'] = float(rate.reshape(-1)[0])
elif isinstance(rate, (list, tuple)):
    data['rate'] = float(np.asarray(rate).reshape(-1)[0])
tensorflow.keras.layers.SpatialDropout3D(**data)