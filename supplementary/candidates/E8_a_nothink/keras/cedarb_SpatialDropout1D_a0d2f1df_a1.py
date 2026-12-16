import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a0d2f1df48fa5713bed669d1468a1218e9db97aa.p', 'rb'))
if 'rate' in data and isinstance(data['rate'], np.ndarray):
    data['rate'] = float(np.asarray(data['rate']).ravel()[0])
tensorflow.keras.layers.SpatialDropout1D(**data)